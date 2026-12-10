//! Depth Anything 3 ViT backbone — a DINOv2-style transformer (the head expects
//! `cat([local_x, vit_norm(x)])` features, 2*embed channels). Ports
//! `vendor/depth-anything.cpp` `src/dino_backbone.cpp` + `src/vit_block.cpp` +
//! `src/attention.cpp` + `src/rope2d.cpp` — plain candle, no custom kernels.

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, Module, VarBuilder};

use super::interpolate::interp_pos_embed;

const QK_NORM_EPS: f32 = 1e-5; // torch nn.LayerNorm default (not 1e-6)

/// Numeric/flag config shared by the backbone and the head.
#[derive(Debug, Clone)]
pub struct BackboneConfig {
    pub patch: usize,
    pub embed: usize,
    pub depth: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub mlp_hidden: usize,
    /// Layers >= alt_start that are "global" (odd ones) and get the nodiff rope.
    pub alt_start: i32,
    pub rope_start: i32,
    pub qknorm_start: i32,
    pub rope_freq: f32,
    pub ln_eps: f32,
    /// Bicubic interpolate_offset used by the pos-embed.
    pub interp_offset: f32,
    pub cat_token: bool,
    pub pos_embed_grid: usize,
    pub out_layers: Vec<i32>,
    pub ffn_type: String, // "mlp" | "swiglu"
}

/// A fully-loaded backbone.
pub struct Backbone {
    pub cfg: BackboneConfig,
    pub patch: Conv2d,
    pub patch_b: Tensor,
    pub cls_token: Tensor, // [embed]
    pub camera_token: Option<Tensor>, // [embed] — first row of the checkpoint token
    pub pos_embed: Tensor, // [1 + grid_rows, embed] (cls row kept verbatim)
    pub norm_w: Tensor,
    pub norm_b: Tensor,
    pub layers: Vec<Layer>,
    pub device: Device,
    pub dtype: DType,
}

pub struct Layer {
    ln1_w: Tensor,
    ln1_b: Tensor,
    ln2_w: Tensor,
    ln2_b: Tensor,
    qkv_w: Tensor, // [3*embed, embed] (torch layout: out x in)
    qkv_b: Tensor,
    proj_w: Tensor, // [embed, embed]
    proj_b: Tensor,
    qn_w: Option<Tensor>,
    qn_b: Option<Tensor>,
    kn_w: Option<Tensor>,
    kn_b: Option<Tensor>,
    ls1: Option<Tensor>,
    ls2: Option<Tensor>,
    fc1_w: Option<Tensor>,
    fc1_b: Option<Tensor>,
    fc2_w: Option<Tensor>,
    fc2_b: Option<Tensor>,
    w12_w: Option<Tensor>,
    w12_b: Option<Tensor>,
    w3_w: Option<Tensor>,
    w3_b: Option<Tensor>,
}

fn layernorm(x: &Tensor, w: &Tensor, b: &Tensor, eps: f32) -> Result<Tensor> {
    let rank = x.rank();
    let mean = x.mean_keepdim(rank - 1)?;
    let centered = x.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(rank - 1)?;
    let inv = (var + eps as f64)?.sqrt()?.recip()?;
    let y = centered.broadcast_mul(&inv)?;
    y.broadcast_mul(w)?.broadcast_add(b)
}

/// RoPE tables for a set of positions `[(y, x)]` per token: `cos`/`sin` [T, 1, D].
fn rope_tables(positions: &[(usize, usize)], head_dim: usize, freq: f32, device: &Device, dtype: DType) -> Result<(Tensor, Tensor)> {
    let t = positions.len();
    let half = head_dim / 2;
    let quart = half / 2;
    let mut cos = vec![0f32; t * head_dim];
    let mut sin = vec![0f32; t * head_dim];
    for (i, &(y, x)) in positions.iter().enumerate() {
        for j in 0..quart {
            let invf = freq.powf(-2.0 * j as f32 / half as f32);
            let ay = y as f32 * invf;
            let ax = x as f32 * invf;
            cos[i * head_dim + j] = ay.cos();
            cos[i * head_dim + j + quart] = ay.cos();
            sin[i * head_dim + j] = ay.sin();
            sin[i * head_dim + j + quart] = ay.sin();
            cos[i * head_dim + half + j] = ax.cos();
            cos[i * head_dim + half + j + quart] = ax.cos();
            sin[i * head_dim + half + j] = ax.sin();
            sin[i * head_dim + half + j + quart] = ax.sin();
        }
    }
    let cos = Tensor::from_vec(cos, (t, 1, head_dim), device)?.to_dtype(dtype)?;
    let sin = Tensor::from_vec(sin, (t, 1, head_dim), device)?.to_dtype(dtype)?;
    Ok((cos, sin))
}

/// Rotate each 32-dim half as `cat(-h[quart:], h[:quart])` (rotate_half).
fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let d = x.dim(2)?;
    let half = d / 2;
    let quart = half / 2;
    let rot_half = |h: &Tensor| -> Result<Tensor> {
        let h0 = h.narrow(2, 0, quart)?;
        let h1 = h.narrow(2, quart, quart)?;
        Tensor::cat(&[&h1.neg()?, &h0], 2)
    };
    let y = rot_half(&x.narrow(2, 0, half)?)?;
    let x_ = rot_half(&x.narrow(2, half, half)?)?;
    let rot = Tensor::cat(&[&y, &x_], 2)?;
    x.broadcast_mul(cos)?.add(&rot.broadcast_mul(sin)?)
}

fn sdpa(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    // q/k/v: [H, T, D]
    let scale = (q.dim(2)? as f64).powf(-0.5);
    let s = (q.contiguous()?.matmul(&k.transpose(1, 2)?.contiguous()?)? * scale)?;
    candle_nn::ops::softmax_last_dim(&s)?.matmul(&v.contiguous()?)
}

fn attention(
    x: &Tensor,
    w: &Layer,
    heads: usize,
    hd: usize,
    rope_cos: Option<&Tensor>,
    rope_sin: Option<&Tensor>,
) -> Result<Tensor> {
    let (t, embed) = (x.dim(0)?, x.dim(1)?);
    let qkv = x.matmul(&w.qkv_w.t()?)?.broadcast_add(&w.qkv_b)?;
    let qkv = qkv.reshape((t, 3, heads, hd))?;

    let mut q = qkv.narrow(1, 0, 1)?.squeeze(1)?; // [T, heads, hd]
    let mut k = qkv.narrow(1, 1, 1)?.squeeze(1)?;
    let v = qkv.narrow(1, 2, 1)?.squeeze(1)?;

    // Optional qk norm (per-head-dim, torch-default eps)
    if let (Some(qw), Some(qb)) = (w.qn_w.as_ref(), w.qn_b.as_ref()) {
        q = layernorm(&q, qw, qb, QK_NORM_EPS)?;
    }
    if let (Some(kw), Some(kb)) = (w.kn_w.as_ref(), w.kn_b.as_ref()) {
        k = layernorm(&k, kw, kb, QK_NORM_EPS)?;
    }

    if let (Some(c), Some(s)) = (rope_cos, rope_sin) {
        q = apply_rope(&q, c, s)?;
        k = apply_rope(&k, c, s)?;
    }

    let q = q.transpose(0, 1)?; // [heads, T, D]
    let k = k.transpose(0, 1)?;
    let v = v.transpose(0, 1)?;
    let o = sdpa(&q, &k, &v)?; // [heads, T, D]
    let o = o.transpose(0, 1)?.contiguous()?.reshape((t, embed))?;
    o.matmul(&w.proj_w.t()?)?.broadcast_add(&w.proj_b)
}

fn mlp_mlp(x: &Tensor, fc1_w: &Tensor, fc1_b: &Tensor, fc2_w: &Tensor, fc2_b: &Tensor) -> Result<Tensor> {
    let h = x.matmul(&fc1_w.t()?)?.broadcast_add(&fc1_b)?;
    let h = h.gelu_erf()?;
    h.matmul(&fc2_w.t()?)?.broadcast_add(&fc2_b)
}

fn mlp_swiglu(
    x: &Tensor,
    w12_w: &Tensor,
    w12_b: &Tensor,
    w3_w: &Tensor,
    w3_b: &Tensor,
    hidden: usize,
) -> Result<Tensor> {
    let h = x.matmul(&w12_w.t()?)?.broadcast_add(&w12_b)?; // [T, 2*hidden]
    let x1 = h.narrow(1, 0, hidden)?;
    let x2 = h.narrow(1, hidden, hidden)?;
    let s = candle_nn::ops::sigmoid(&x1)?;
    let x1 = x1.broadcast_mul(&s)?.broadcast_mul(&x2)?;
    x1.matmul(&w3_w.t()?)?.broadcast_add(&w3_b)
}

impl Backbone {
    pub fn new(vb: &VarBuilder, cfg: BackboneConfig, device: &Device, dtype: DType) -> Result<Self> {
        let embed = cfg.embed;
        let bb = vb.pp("model.backbone.pretrained");

        // Patch embed (conv2d with kernel == stride == patch, no padding).
        let patch_weight = bb.get((embed, 3, cfg.patch, cfg.patch), "patch_embed.proj.weight")?;
        let patch_bias = bb.get((embed,), "patch_embed.proj.bias")?;
        let patch = Conv2d::new(
            patch_weight,
            None,
            Conv2dConfig { stride: cfg.patch, padding: 0, ..Default::default() },
        );

        let pos_embed_rows = 1 + cfg.pos_embed_grid * cfg.pos_embed_grid;
        let pos_embed = bb.get((1, pos_embed_rows, embed), "pos_embed")?.contiguous()?;
        let pos_embed = pos_embed.reshape((pos_embed_rows, embed))?.contiguous()?;

        let cls = bb.get((1, 1, embed), "cls_token")?;
        let cls_token = cls.reshape((embed,))?.contiguous()?;

        // camera_token: checkpoint stores [1, 2, embed] (cls/cam pair). We take the first token.
        let camera_token = if bb.contains_tensor("camera_token") {
            let t = bb.get((1, 2, embed), "camera_token")?;
            Some(t.reshape((2, embed))?.get(0)?.contiguous()?)
        } else {
            None
        };

        let norm_w = bb.get((embed,), "norm.weight")?;
        let norm_b = bb.get((embed,), "norm.bias")?;

        let mut layers = Vec::new();
        for i in 0..cfg.depth {
            let l = bb.pp(format!("blocks.{i}"));
            let swiglu = cfg.ffn_type == "swiglu";
            let (fc1_w, fc1_b, fc2_w, fc2_b) = if !swiglu {
                (
                    Some(l.get((cfg.mlp_hidden, embed), "mlp.fc1.weight")?),
                    Some(l.get((cfg.mlp_hidden,), "mlp.fc1.bias")?),
                    Some(l.get((embed, cfg.mlp_hidden), "mlp.fc2.weight")?),
                    Some(l.get((embed,), "mlp.fc2.bias")?),
                )
            } else {
                (None, None, None, None)
            };
            let (w12_w, w12_b, w3_w, w3_b) = if swiglu {
                (
                    Some(l.get((2 * cfg.mlp_hidden, embed), "mlp.w12.weight")?),
                    Some(l.get((2 * cfg.mlp_hidden,), "mlp.w12.bias")?),
                    Some(l.get((embed, cfg.mlp_hidden), "mlp.w3.weight")?),
                    Some(l.get((embed,), "mlp.w3.bias")?),
                )
            } else {
                (None, None, None, None)
            };
            let has_ls1 = l.contains_tensor("ls1.gamma");
            let has_ls2 = l.contains_tensor("ls2.gamma");
            let has_qn = l.contains_tensor("attn.q_norm.weight");
            let has_kn = l.contains_tensor("attn.k_norm.weight");
            let ls1 = if has_ls1 { Some(l.get((embed,), "ls1.gamma")?) } else { None };
            let ls2 = if has_ls2 { Some(l.get((embed,), "ls2.gamma")?) } else { None };
            let qn_w = if has_qn { Some(l.get((cfg.head_dim,), "attn.q_norm.weight")?) } else { None };
            let qn_b = if has_qn { Some(l.get((cfg.head_dim,), "attn.q_norm.bias")?) } else { None };
            let kn_w = if has_kn { Some(l.get((cfg.head_dim,), "attn.k_norm.weight")?) } else { None };
            let kn_b = if has_kn { Some(l.get((cfg.head_dim,), "attn.k_norm.bias")?) } else { None };

            layers.push(Layer {
                ln1_w: l.get((embed,), "norm1.weight")?,
                ln1_b: l.get((embed,), "norm1.bias")?,
                ln2_w: l.get((embed,), "norm2.weight")?,
                ln2_b: l.get((embed,), "norm2.bias")?,
                qkv_w: l.get((3 * embed, embed), "attn.qkv.weight")?,
                qkv_b: l.get((3 * embed,), "attn.qkv.bias")?,
                proj_w: l.get((embed, embed), "attn.proj.weight")?,
                proj_b: l.get((embed,), "attn.proj.bias")?,
                qn_w,
                qn_b,
                kn_w,
                kn_b,
                ls1,
                ls2,
                fc1_w,
                fc1_b,
                fc2_w,
                fc2_b,
                w12_w,
                w12_b,
                w3_w,
                w3_b,
            });
        }

        Ok(Self {
            cfg,
            patch,
            patch_b: patch_bias,
            cls_token,
            camera_token,
            pos_embed,
            norm_w,
            norm_b,
            layers,
            device: device.clone(),
            dtype,
        })
    }

    /// Interpolated position embedding `[1 + gh*gw, embed]` (cls row verbatim).
    pub fn interp_pos(&self, gh: usize, gw: usize) -> Result<Tensor> {
        let pos = self.pos_embed.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let out = interp_pos_embed(&pos, self.cfg.pos_embed_grid, gh, gw, self.cfg.interp_offset, self.cfg.embed);
        Tensor::from_vec(out, (1 + gh * gw, self.cfg.embed), &self.device)?.to_dtype(self.dtype)
    }

    /// `[1, 3, H, W]` -> `[1 + gh*gw, embed]`.
    pub fn tokens(&self, img: &Tensor, gh: usize, gw: usize) -> Result<Tensor> {
        let x = self.patch.forward(img)?; // [1, embed, gh, gw]
        let x = x.flatten_from(2)?; // [1, embed, gh*gw]
        let x = x.transpose(1, 2)?; // [1, gh*gw, embed]
        let x = x.squeeze(0)?.contiguous()?; // [gh*gw, embed]
        let patch_b = self.patch_b.reshape((1, self.cfg.embed))?;
        let x = x.broadcast_add(&patch_b)?;

        let cls = self.cls_token.reshape((1, self.cfg.embed))?;
        let x = Tensor::cat(&[&cls, &x], 0)?; // [1 + npatch, embed]
        let pos = self.interp_pos(gh, gw)?;
        x.broadcast_add(&pos)
    }

    /// RoPE position tables for the local and global (nodiff) sets.
    fn rope_sets(&self, gh: usize, gw: usize) -> Result<((Tensor, Tensor), (Tensor, Tensor))> {
        let mut local = Vec::with_capacity(1 + gh * gw);
        local.push((0, 0)); // cls token
        for t in 0..gh * gw {
            local.push((t / gw + 1, t % gw + 1));
        }
        let nodiff: Vec<(usize, usize)> = std::iter::once((0, 0)).chain(std::iter::repeat((1, 1)).take(gh * gw)).collect();
        let local = rope_tables(&local, self.cfg.head_dim, self.cfg.rope_freq, &self.device, self.dtype)?;
        let nodiff = rope_tables(&nodiff, self.cfg.head_dim, self.cfg.rope_freq, &self.device, self.dtype)?;
        Ok((local, nodiff))
    }

    /// Runs the backbone. Returns, per out-layer: `(i, local_x, x)`.
    pub fn forward(&self, img: &Tensor) -> Result<Vec<(usize, Tensor, Tensor)>> {
        let cfg = &self.cfg;
        let patch = cfg.patch;
        let (h, w) = (img.dim(2)?, img.dim(3)?);
        let gh = h / patch;
        let gw = w / patch;
        let npatch = gh * gw;
        let embed = cfg.embed;

        let mut x = self.tokens(img, gh, gw)?; // [1 + npatch, embed]

        let ((local_cos, local_sin), (nodiff_cos, nodiff_sin)) = self.rope_sets(gh, gw)?;

        let mut local_x = x.clone();
        let mut out: Vec<(usize, Tensor, Tensor)> = Vec::new();

        for (i, layer) in self.layers.iter().enumerate() {
            // Camera-token overwrite BEFORE the block at layer alt_start.
            if cfg.alt_start >= 0 && i == cfg.alt_start as usize {
                if let Some(cam) = &self.camera_token {
                    let rest = x.narrow(0, 1, 1 + npatch - 1)?;
                    let cam_row = cam.reshape((1, embed))?;
                    x = Tensor::cat(&[&cam_row, &rest], 0)?;
                }
            }

            let global = i >= cfg.alt_start as usize && i % 2 == 1;
            let use_rope = i >= cfg.rope_start as usize;
            let rope = if use_rope {
                if global {
                    Some((&nodiff_cos, &nodiff_sin))
                } else {
                    Some((&local_cos, &local_sin))
                }
            } else {
                None
            };

            let normed = layernorm(&x, &layer.ln1_w, &layer.ln1_b, cfg.ln_eps)?;
            let attn = attention(&normed, layer, cfg.heads, cfg.head_dim, rope.map(|(c, _)| c), rope.map(|(_, s)| s))?;
            let attn = if let Some(ls1) = &layer.ls1 { attn.broadcast_mul(ls1)? } else { attn };
            x = (&x + attn)?;

            let xn = layernorm(&x, &layer.ln2_w, &layer.ln2_b, cfg.ln_eps)?;
            let m = if cfg.ffn_type == "swiglu" {
                mlp_swiglu(
                    &xn,
                    layer.w12_w.as_ref().unwrap(),
                    layer.w12_b.as_ref().unwrap(),
                    layer.w3_w.as_ref().unwrap(),
                    layer.w3_b.as_ref().unwrap(),
                    cfg.mlp_hidden,
                )?
            } else {
                mlp_mlp(
                    &xn,
                    layer.fc1_w.as_ref().unwrap(),
                    layer.fc1_b.as_ref().unwrap(),
                    layer.fc2_w.as_ref().unwrap(),
                    layer.fc2_b.as_ref().unwrap(),
                )?
            };
            let m = if let Some(ls2) = &layer.ls2 { m.broadcast_mul(ls2)? } else { m };
            x = (&x + m)?;

            if !global {
                local_x = x.clone();
            }

            if cfg.out_layers.contains(&(i as i32)) {
                out.push((i, local_x.clone(), x.clone()));
            }
        }

        Ok(out)
    }

    /// Fuses per out-layer captures into `[Npatch, 2*embed]` features
    /// (`cat([local_x, vit_norm(x)])`), token order = patches 1..Npatch.
    pub fn features(&self, outs: &[(usize, Tensor, Tensor)]) -> Result<Vec<Tensor>> {
        let n_all = outs[0].1.dim(0)? - 1; // Npatch
        let mut feats = Vec::new();
        for (_, local, x) in outs {
            let no = layernorm(&x.narrow(0, 1, n_all)?, &self.norm_w, &self.norm_b, self.cfg.ln_eps)?;
            let loc = local.narrow(0, 1, n_all)?.contiguous()?;
            let feat = Tensor::cat(&[&loc, &no], 1)?;
            feats.push(feat);
        }
        Ok(feats)
    }
}
