//! DualDPT decoder head for Depth Anything 3 (depth + confidence).
//! Ports `vendor/depth-anything.cpp` `src/dpt_head.cpp` + `src/dpt_blocks.cpp` —
//! plain candle, no custom kernels.

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, VarBuilder};

use super::interpolate::uv_pos_embed;

fn layernorm(x: &Tensor, w: &Tensor, b: &Tensor, eps: f32) -> Result<Tensor> {
    let rank = x.rank();
    let mean = x.mean_keepdim(rank - 1)?;
    let centered = x.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(rank - 1)?;
    let inv = (var + eps as f64)?.sqrt()?.recip()?;
    let y = centered.broadcast_mul(&inv)?;
    y.broadcast_mul(w)?.broadcast_add(b)
}

fn conv2d(x: &Tensor, w: &Tensor, b: Option<&Tensor>, stride: usize, pad: usize) -> Result<Tensor> {
    let cfg = Conv2dConfig { stride, padding: pad, ..Default::default() };
    Conv2d::new(w.clone(), b.cloned(), cfg).forward(x)
}

fn conv_transpose(x: &Tensor, w: &Tensor, b: Option<&Tensor>, stride: usize) -> Result<Tensor> {
    let cfg = candle_nn::ConvTranspose2dConfig { stride, padding: 0, ..Default::default() };
    candle_nn::ConvTranspose2d::new(w.clone(), b.cloned(), cfg).forward(x)
}

fn residual_conv_unit(x: &Tensor, c1w: &Tensor, c1b: &Tensor, c2w: &Tensor, c2b: &Tensor) -> Result<Tensor> {
    let relu = x.relu()?;
    let y = conv2d(&relu, c1w, Some(c1b), 1, 1)?;
    let y = y.relu()?;
    let y = conv2d(&y, c2w, Some(c2b), 1, 1)?;
    x.broadcast_add(&y)
}

pub struct ResidualUnit {
    c1w: Tensor,
    c1b: Tensor,
    c2w: Tensor,
    c2b: Tensor,
}

pub struct RefineBlock {
    rc1: Option<ResidualUnit>,
    rc2: ResidualUnit,
    out_w: Tensor,
    out_b: Tensor,
}

fn feature_fusion(
    top: &Tensor,
    lateral: Option<&Tensor>,
    rc1: Option<&ResidualUnit>,
    rc2: &ResidualUnit,
    outw: &Tensor,
    outb: &Tensor,
    out_w: usize,
    out_h: usize,
) -> Result<Tensor> {
    let mut y = top.clone();
    // Fuse lateral skip connection through resConfUnit1 (only when present).
    if let Some(l) = lateral.zip(rc1) {
        let (l, rc1u) = l;
        let res = residual_conv_unit(l, &rc1u.c1w, &rc1u.c1b, &rc1u.c2w, &rc1u.c2b)?;
        y = y.broadcast_add(&res)?;
    }
    // resConfUnit2
    y = residual_conv_unit(&y, &rc2.c1w, &rc2.c1b, &rc2.c2w, &rc2.c2b)?;
    // interpolate: explicit target size, else scale_factor 2
    let (_n, _c, y_h, y_w) = y.dims4()?;
    let (ow, oh) = if out_w > 0 && out_h > 0 { (out_w, out_h) } else { (y_w * 2, y_h * 2) };
    let y = y.upsample_bilinear2d(oh, ow, true)?;
    conv2d(&y, outw, Some(outb), 1, 0)
}

pub struct Projections {
    w: Vec<Tensor>,
    b: Vec<Tensor>,
}

pub struct Head {
    pub norm_w: Option<Tensor>,
    pub norm_b: Option<Tensor>,
    pub projects: Projections,
    pub resize0: (Tensor, Tensor), // convT stride 4
    pub resize1: (Tensor, Tensor), // convT stride 2
    pub resize3: (Tensor, Tensor), // conv stride 2
    pub layer_rn_w: Vec<Tensor>,
    pub out1: (Tensor, Tensor),
    pub out2a: (Tensor, Tensor),
    pub out2b: (Tensor, Tensor),
    pub rn4: RefineBlock,
    pub rn3: RefineBlock,
    pub rn2: RefineBlock,
    pub rn1: RefineBlock,
    pub features: usize, // common fusion width (128 for BASE)
    pub head_pos_embed: bool,
    pub cat_token: bool,
    pub embed: usize,
}

fn load_res_unit(vb: &VarBuilder, name: &str, features: usize) -> Result<ResidualUnit> {
    let rc = vb.pp(name);
    Ok(ResidualUnit {
        c1w: rc.pp("conv1").get((features, features, 3, 3), "weight")?,
        c1b: rc.pp("conv1").get((features,), "bias")?,
        c2w: rc.pp("conv2").get((features, features, 3, 3), "weight")?,
        c2b: rc.pp("conv2").get((features,), "bias")?,
    })
}

fn load_rn(vb: &VarBuilder, index: i32, has_rc1: bool, features: usize) -> Result<RefineBlock> {
    let rn = vb.pp(format!("scratch.refinenet{index}"));
    let rc1 = if has_rc1 {
        Some(load_res_unit(&rn, "resConfUnit1", features)?)
    } else {
        None
    };
    let rc2 = load_res_unit(&rn, "resConfUnit2", features)?;
    let out_w = rn.pp("out_conv").get((features, features, 1, 1), "weight")?;
    let out_b = rn.pp("out_conv").get((features,), "bias")?;
    Ok(RefineBlock { rc1, rc2, out_w, out_b })
}

impl Head {
    /// Derived head dimensions are read from the checkpoint `shapes`:
    /// `features` = scratch.layer1_rn out-channels, each project's out-channels
    /// and the out1/out2a/out2b conv out-channels.
    pub fn new(vb: &VarBuilder, shapes: &std::collections::HashMap<String, Vec<usize>>, cat_token: bool, head_pos_embed: bool, embed: usize) -> Result<Self> {
        let h = vb.pp("model.head");
        let c_in = if cat_token { 2 * embed } else { embed };

        let head_dim = |k: &str| -> usize {
            shapes.get(&format!("model.head.{k}")).map(|s| s[0]).unwrap_or(0)
        };
        let features = head_dim("scratch.layer1_rn.weight");
        if features == 0 { return Err(candle_core::Error::msg("head.scratch.layer1_rn.weight not found")); }
        let out_channels: Vec<usize> = (0..4).map(|i| head_dim(&format!("projects.{i}.weight"))).collect();
        if out_channels.iter().any(|&c| c == 0) { return Err(candle_core::Error::msg("head.projects.*.weight not found")); }

        // head.norm (present for the DualDPT path)
        let (norm_w, norm_b) = if h.contains_tensor("norm.weight") {
            (Some(h.get((c_in,), "norm.weight")?), Some(h.get((c_in,), "norm.bias")?))
        } else {
            (None, None)
        };

        let mut projects = Projections { w: Vec::new(), b: Vec::new() };
        for i in 0..4 {
            let oc = out_channels[i];
            let w = h.get((oc, c_in, 1, 1), &format!("projects.{i}.weight"))?;
            let b = h.get((oc,), &format!("projects.{i}.bias"))?;
            projects.w.push(w);
            projects.b.push(b);
        }

        let oc = |i: usize| projects.w[i].dim(0).unwrap();

        let resize0 = {
            let w = h.get((oc(0), oc(0), 4, 4), "resize_layers.0.weight")?;
            let b = h.get((oc(0),), "resize_layers.0.bias")?;
            (w, b)
        };
        let resize1 = {
            let w = h.get((oc(1), oc(1), 2, 2), "resize_layers.1.weight")?;
            let b = h.get((oc(1),), "resize_layers.1.bias")?;
            (w, b)
        };
        let resize3 = {
            let w = h.get((oc(3), oc(3), 3, 3), "resize_layers.3.weight")?;
            let b = h.get((oc(3),), "resize_layers.3.bias")?;
            (w, b)
        };

        let mut layer_rn_w = Vec::new();
        for (i, &oc) in out_channels.iter().enumerate() {
            layer_rn_w.push(h.get((features, oc, 3, 3), &format!("scratch.layer{}_rn.weight", i + 1))?);
        }

        let shape = |k: &str| -> [usize; 4] {
            let v = shapes.get(&format!("model.head.{k}")).map(|s| s.as_slice()).unwrap_or(&[]);
            [v.get(0).copied().unwrap_or(0), v.get(1).copied().unwrap_or(0), v.get(2).copied().unwrap_or(0), v.get(3).copied().unwrap_or(0)]
        };
        let out1_shape = shape("scratch.output_conv1.weight");
        let out1 = (h.get((out1_shape[0], out1_shape[1], out1_shape[2], out1_shape[3]), "scratch.output_conv1.weight")?, h.get((out1_shape[0],), "scratch.output_conv1.bias")?);
        let out2a_shape = shape("scratch.output_conv2.0.weight");
        let out2a = (h.get((out2a_shape[0], out2a_shape[1], out2a_shape[2], out2a_shape[3]), "scratch.output_conv2.0.weight")?, h.get((out2a_shape[0],), "scratch.output_conv2.0.bias")?);
        let out2b_shape = shape("scratch.output_conv2.2.weight");
        let out2b = (h.get((out2b_shape[0], out2b_shape[1], out2b_shape[2], out2b_shape[3]), "scratch.output_conv2.2.weight")?, h.get((out2b_shape[0],), "scratch.output_conv2.2.bias")?);

        let rn4 = load_rn(&h, 4, false, features)?;
        let rn3 = load_rn(&h, 3, true, features)?;
        let rn2 = load_rn(&h, 2, true, features)?;
        let rn1 = load_rn(&h, 1, true, features)?;

        Ok(Self {
            norm_w,
            norm_b,
            projects,
            resize0,
            resize1,
            resize3,
            layer_rn_w,
            out1,
            out2a,
            out2b,
            rn4,
            rn3,
            rn2,
            rn1,
            features,
            head_pos_embed,
            cat_token,
            embed,
        })
    }

    /// `feats`: 4x `[Npatch, C]`. Returns `[output_dim, H, W]` logits.
    pub fn forward(&self, feats: &[Tensor], h: usize, w: usize, device: &Device, dtype: DType) -> Result<Tensor> {
        let patch = 14;
        let pw = w / patch;
        let ph = h / patch;
        let c_in = if self.cat_token { 2 * self.embed } else { self.embed };
        let aspect = w as f32 / h as f32;
        let ratio = 0.1f32;
        let eps = 1e-5f32;

        // Stage 1-4: norm -> 1x1 proj (+ 0.1 * UV at patch grid) -> resize.
        let mut stages = Vec::with_capacity(4);
        for (i, feat) in feats.iter().enumerate() {
            let mut x = feat.clone();
            if let (Some(nw), Some(nb)) = (&self.norm_w, &self.norm_b) {
                x = layernorm(&x, nw, nb, eps)?;
            }
            // [Npatch, C] -> [1, C, ph, pw]
            let mut x = x.reshape((1, ph, pw, c_in))?.permute((0, 3, 1, 2))?.contiguous()?;
            let oc = self.projects.w[i].dim(0).unwrap();
            x = conv2d(&x, &self.projects.w[i], Some(&self.projects.b[i]), 1, 0)?;
            if self.head_pos_embed {
                let uv = uv_pos_embed(pw, ph, oc, aspect, 100.0);
                let mut buf = vec![0f32; oc * ph * pw];
                for yy in 0..ph {
                    for xx in 0..pw {
                        for ch in 0..oc {
                            buf[(ch * ph + yy) * pw + xx] = ratio * uv[(yy * pw + xx) * oc + ch];
                        }
                    }
                }
                let uv_t = Tensor::from_vec(buf, (1, oc, ph, pw), device)?.to_dtype(dtype)?;
                x = x.broadcast_add(&uv_t)?;
            }
            let x = match i {
                0 => conv_transpose(&x, &self.resize0.0, Some(&self.resize0.1), 4)?,
                1 => conv_transpose(&x, &self.resize1.0, Some(&self.resize1.1), 2)?,
                3 => conv2d(&x, &self.resize3.0, Some(&self.resize3.1), 2, 1)?,
                _ => x,
            };
            stages.push(x);
        }

        // Refinement layers (no bias)
        let l1_rn = conv2d(&stages[0], &self.layer_rn_w[0], None, 1, 1)?;
        let l2_rn = conv2d(&stages[1], &self.layer_rn_w[1], None, 1, 1)?;
        let l3_rn = conv2d(&stages[2], &self.layer_rn_w[2], None, 1, 1)?;
        let l4_rn = conv2d(&stages[3], &self.layer_rn_w[3], None, 1, 1)?;

        // Pyramid fusion (refinenet4 → 3 → 2 → 1)
        let mut out = feature_fusion(
            &l4_rn,
            None,
            None,
            &self.rn4.rc2,
            &self.rn4.out_w,
            &self.rn4.out_b,
            pw,
            ph,
        )?;
        out = feature_fusion(
            &out,
            Some(&l3_rn),
            self.rn3.rc1.as_ref(),
            &self.rn3.rc2,
            &self.rn3.out_w,
            &self.rn3.out_b,
            2 * pw,
            2 * ph,
        )?;
        out = feature_fusion(
            &out,
            Some(&l2_rn),
            self.rn2.rc1.as_ref(),
            &self.rn2.rc2,
            &self.rn2.out_w,
            &self.rn2.out_b,
            4 * pw,
            4 * ph,
        )?;
        out = feature_fusion(
            &out,
            Some(&l1_rn),
            self.rn1.rc1.as_ref(),
            &self.rn1.rc2,
            &self.rn1.out_w,
            &self.rn1.out_b,
            0,
            0,
        )?;

        // output_conv1 + upsample to full res (+ UV pos-embed)
        out = conv2d(&out, &self.out1.0, Some(&self.out1.1), 1, 1)?;
        out = out.upsample_bilinear2d(h, w, true)?;
        if self.head_pos_embed {
            let ch = self.features / 2;
            let uv = uv_pos_embed(w, h, ch, aspect, 100.0);
            let mut buf = vec![0f32; ch * h * w];
            for yy in 0..h {
                for xx in 0..w {
                    for cc in 0..ch {
                        buf[(cc * h + yy) * w + xx] = ratio * uv[(yy * w + xx) * ch + cc];
                    }
                }
            }
            let uv_t = Tensor::from_vec(buf, (1, ch, h, w), device)?.to_dtype(dtype)?;
            out = out.broadcast_add(&uv_t)?;
        }

        // output_conv2: conv 3x3 -> relu -> conv 1x1
        out = conv2d(&out, &self.out2a.0, Some(&self.out2a.1), 1, 1)?;
        out = out.relu()?;
        out = conv2d(&out, &self.out2b.0, Some(&self.out2b.1), 1, 0)?;

        // [1, output_dim, H, W] -> [output_dim, H*W]
        let out = out.squeeze(0)?.contiguous()?;
        let (c, hh, ww) = out.dims3()?;
        let flat = out.reshape((c, hh * ww))?;
        Ok(flat)
    }
}
