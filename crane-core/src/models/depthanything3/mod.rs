//! Depth Anything 3 — monocular metric depth + confidence (image path).
//!
//! Ported from `vendor/depth-anything.cpp` (the reference is a full ggml engine):
//! the core monocular depth path — upper-bound resize preprocessing, DINOv2-style
//! ViT backbone (28² windows, RoPE, qk-norm, layer-scale) and the DualDPT head —
//! implemented in plain candle, same operator chain as the reference.
//!
//! The output is computed at the processed resolution; the returned `orig_w`/`orig_h`
//! + `scale_w`/`scale_h` let callers interpolate the depth back to the source image.
//!
//! Loading is from the standard HuggingFace checkpoint (config.json + model.safetensors),
//! so `from_pretrained` downloads via hf-hub as usual. The DualDPT "depth + confidence"
//! head is supported; the CAM/pose, 3D-Gaussian and sky heads are intentionally not implemented.

pub mod backbone;
pub mod head;
pub mod interpolate;
pub mod preprocess;

use anyhow::{Context, Result};
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use image::RgbImage;

pub use backbone::{Backbone, BackboneConfig};
pub use head::Head;

/// The patch size for this family (fixed by the architectures; 14 for BASE/LARGE/SMALL).
const PATCH: usize = 14;
/// Longest-side processing resolution (CV2-faithful "upper_bound" policy).
const RESIZE_TARGET: usize = 504;
const IMG_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMG_STD: [f32; 3] = [0.229, 0.224, 0.225];
const ROPE_FREQ: f32 = 100.0;
const LN_EPS: f32 = 1e-6;
const INTERP_OFFSET: f32 = 0.1;

/// Fully-loaded Depth Anything 3 model.
pub struct DepthAnything3 {
    pub backbone: Backbone,
    pub head: Head,
    pub device: Device,
    pub dtype: DType,
}

/// Output of one forward pass at the processed resolution.
pub struct DepthOutput {
    /// depth at processed resolution (row-major, `out_w * out_h`)
    pub depth: Vec<f32>,
    /// confidence at processed resolution (row-major, `out_w * out_h`); empty for single-channel heads
    pub conf: Vec<f32>,
    pub out_w: usize,
    pub out_h: usize,
    pub orig_w: usize,
    pub orig_h: usize,
    pub scale_w: f32,
    pub scale_h: f32,
}

/// Reading checkpoint metadata from the safetensors header (shape-by-key).
fn safetensors_shapes(path: &std::path::Path) -> Result<std::collections::HashMap<String, Vec<usize>>> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    let mut header_buf = vec![0u8; header_len];
    file.read_exact(&mut header_buf)?;
    let text = String::from_utf8(header_buf)?;
    let mut map = std::collections::HashMap::new();
    // the JSON header is token-by-token newline-separated; cheap manual parse via serde_json.
    let json: serde_json::Value = serde_json::from_str(&text)?;
    if let Some(obj) = json.as_object() {
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            if let Some(shape) = v.get("shape").and_then(|s| s.as_array()) {
                map.insert(k.clone(), shape.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect());
            }
        }
    }
    Ok(map)
}

fn parse_config(text: &str) -> Option<(Vec<i32>, i32, i32, i32, bool, Vec<usize>, bool)> {
    let v: serde_json::Value = serde_json::from_str(text).ok()?;
    let net = v.get("config")?.get("net")?;
    let head = v.get("config")?.get("head")?;
    let mut out_layers = vec![5, 7, 9, 11];
    if let Some(o) = net.get("out_layers").and_then(|x| x.as_array()) {
        out_layers = o.iter().filter_map(|x| x.as_i64().map(|i| i as i32)).collect();
    }
    let alt_start = net.get("alt_start").and_then(|x| x.as_i64()).map(|i| i as i32).unwrap_or(4);
    let rope_start = net.get("rope_start").and_then(|x| x.as_i64()).map(|i| i as i32).unwrap_or(4);
    let qknorm_start = net.get("qknorm_start").and_then(|x| x.as_i64()).map(|i| i as i32).unwrap_or(4);
    let cat_token = net.get("cat_token").and_then(|x| x.as_bool()).unwrap_or(true);
    let head_out_channels = head
        .get("out_channels")
        .and_then(|x| x.as_array())
        .map(|o| o.iter().filter_map(|x| x.as_u64().map(|i| i as usize)).collect::<Vec<_>>())
        .filter(|v| !v.is_empty())
        .unwrap_or(vec![96, 192, 384, 768]);
    let head_pos_embed = head.get("pos_embed").and_then(|x| x.as_bool()).unwrap_or(true);
    Some((out_layers, alt_start, rope_start, qknorm_start, cat_token, head_out_channels, head_pos_embed))
}

impl DepthAnything3 {
    /// Load from a local safetensors checkpoint (+ optional sibling `config.json`).
    pub fn from_file(weights: &std::path::Path, config_json: Option<&std::path::Path>, device: &Device, dtype: DType) -> Result<Self> {
        let shapes = safetensors_shapes(weights)?;

        // Infer dims from the checkpoint.
        let norm_w = shapes.get("model.backbone.pretrained.norm.weight").context("missing norm.weight")?;
        let embed = norm_w[0];
        let pos_embed_shape = shapes.get("model.backbone.pretrained.pos_embed").context("missing pos_embed")?;
        // [1, rows, embed] — rows include the cls row
        let grid_rows = pos_embed_shape[1] - 1;
        let pos_embed_grid = (grid_rows as f64).sqrt().round() as usize;
        if pos_embed_grid * pos_embed_grid != grid_rows {
            anyhow::bail!("pos_embed rows {} do not form a square grid (cls row + grid)", grid_rows);
        }

        let mut depth = 0usize;
        for k in shapes.keys() {
            if let Some(rest) = k.strip_prefix("model.backbone.pretrained.blocks.") {
                if let Some((n, _)) = rest.split_once('.') {
                    if let Ok(i) = n.parse::<usize>() {
                        depth = depth.max(i + 1);
                    }
                }
            }
        }
        if depth == 0 {
            anyhow::bail!("no backbone blocks found");
        }

        let mlp = shapes.get("model.backbone.pretrained.blocks.0.mlp.fc1.weight");
        let w12 = shapes.get("model.backbone.pretrained.blocks.0.mlp.w12.weight");
        let (mlp_hidden, ffn_type) = match (mlp, w12) {
            (Some(fc1), _) => (fc1[0], "mlp"),
            (None, Some(w12)) => (w12[0] / 2, "swiglu"),
            (None, None) => anyhow::bail!("no mlp.fc1 or mlp.w12 found in blocks.0"),
        };

        // head_dim comes from any qk_norm weight (only blocks >= qknorm_start have it)
        let head_dim = shapes
            .iter()
            .find(|(k, _)| k.ends_with(".attn.q_norm.weight"))
            .map(|(_, s)| s[0])
            .unwrap_or(64);

        let (out_layers, alt_start, rope_start, qknorm_start, cat_token, _head_out_channels, head_pos_embed) = {
            let mut out_layers = vec![5, 7, 9, 11];
            let mut alt_start = 4i32;
            let mut rope_start = 4i32;
            let mut qknorm_start = 4i32;
            let mut cat_token = true;
            let mut head_out_channels = vec![96, 192, 384, 768];
            let mut head_pos_embed = true;
            if let Some(cj) = config_json {
                if let Ok(text) = std::fs::read_to_string(cj) {
                    if let Some((o, a, r, q, cat, oc, hp)) = parse_config(&text) {
                        out_layers = o;
                        alt_start = a;
                        rope_start = r;
                        qknorm_start = q;
                        cat_token = cat;
                        head_out_channels = oc;
                        head_pos_embed = hp;
                    }
                }
            }
            (out_layers, alt_start, rope_start, qknorm_start, cat_token, head_out_channels, head_pos_embed)
        };

        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights], dtype, device)? };

        let backbone_cfg = BackboneConfig {
            patch: PATCH,
            embed,
            depth,
            heads: embed / head_dim,
            head_dim,
            mlp_hidden,
            alt_start,
            rope_start,
            qknorm_start,
            rope_freq: ROPE_FREQ,
            ln_eps: LN_EPS,
            interp_offset: INTERP_OFFSET,
            cat_token,
            pos_embed_grid: pos_embed_grid,
            out_layers: out_layers.clone(),
            ffn_type: ffn_type.to_string(),
        };
        let backbone = Backbone::new(&vb, backbone_cfg, device, dtype)?;
        let head = Head::new(&vb, &shapes, cat_token, head_pos_embed, embed)?;

        Ok(Self { backbone, head, device: device.clone(), dtype })
    }

    /// Load from a directory containing `model.safetensors` (+ optional `config.json`).
    pub fn from_dir(dir: &std::path::Path, device: &Device, dtype: DType) -> Result<Self> {
        let weights = dir.join("model.safetensors");
        let config = dir.join("config.json");
        Self::from_file(&weights, config.is_file().then_some(config.as_path()), device, dtype)
    }

    /// Downloads the checkpoint via hf-hub (public repo `depth-anything/DA3-BASE`).
    pub fn from_pretrained(device: &Device, dtype: DType) -> Result<Self> {
        Self::from_pretrained_at("depth-anything/DA3-BASE", device, dtype)
    }

    pub fn from_pretrained_at(repo: &str, device: &Device, dtype: DType) -> Result<Self> {
        use hf_hub::{HFClientSync, split_id};
        let client = HFClientSync::new()?;
        let (owner, name) = split_id(repo);
        let repo = client.model(owner, name);
        let weights = repo.download_file().filename("model.safetensors").revision("main").send()?;
        let config = repo.download_file().filename("config.json").revision("main").send().ok();
        Self::from_file(&weights, config.as_deref(), device, dtype)
    }

    /// One forward pass at the raw image size. Returns depth/confidence at the
    /// processed resolution (see [`DepthOutput`]).
    pub fn encode(&self, img: &RgbImage) -> Result<DepthOutput> {
        let pre = preprocess::resize_normalize(img, PATCH, RESIZE_TARGET, IMG_MEAN, IMG_STD, &self.device, self.dtype)?;
        let (h, w) = (pre.out_h, pre.out_w);

        let outs = self.backbone.forward(&pre.tensor)?;
        let feats = self.backbone.features(&outs)?;
        let logits = self.head.forward(&feats, h, w, &self.device, self.dtype)?;

        let hw = h * w;
        let (depth, conf) = {
            let logits = logits.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let depth: Vec<f32> = logits[..hw].iter().map(|&l| l.exp()).collect();
            let conf = if logits.len() >= 2 * hw {
                logits[hw..2 * hw].iter().map(|&l| l.exp() + 1.0).collect()
            } else {
                Vec::new()
            };
            (depth, conf)
        };

        Ok(DepthOutput {
            depth,
            conf,
            out_w: w,
            out_h: h,
            orig_w: pre.orig_w,
            orig_h: pre.orig_h,
            scale_w: pre.scale_w,
            scale_h: pre.scale_h,
        })
    }
}
