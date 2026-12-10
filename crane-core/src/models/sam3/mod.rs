//! SAM 3 (Segment Anything with Concepts): text-prompted instance segmentation.
//!
//! Ports the image path of `facebook/sam3` (ViT + FPN backbone, CLIP text encoder, fusion encoder,
//! DETR decoder and mask head) from `vendor/sam-rs` — plain candle, no external kernels, no video/tracking
//! path. Weights are `facebook/sam3` (`model.safetensors` + `tokenizer.json`), downloaded via ModelScope.

pub mod detr;
pub mod geometry;
pub mod image_proc;
pub mod nn;
pub mod text;
pub mod vision;

mod download;

pub use download::{ensure_pretrained, REPO};

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use image::RgbImage;

const SIZE: usize = 1008;
const SIDE: usize = 72;

/// A binary segmentation mask at the original image size.
pub struct Mask {
    pub width: usize,
    pub height: usize,
    /// row-major `height * width`, 0 = background, 1 = foreground
    pub data: Vec<u8>,
    pub iou: f32,
}

/// One detected instance, in original-image pixels.
pub struct Instance {
    pub score: f32,
    /// `[x0, y0, x1, y1]`
    pub bbox: [f32; 4],
    pub mask: Mask,
}

/// Image features reused across text prompts.
pub struct ImageFeatures {
    /// FPN levels 288², 144², 72²
    pub fpn: Vec<Tensor>,
    /// `(height, width)` of the source image
    pub orig: (usize, usize),
}

/// Raw head outputs for one prompt.
pub struct Outputs {
    pub logits: Tensor,
    pub boxes: Tensor,
    pub presence: Tensor,
    pub masks: Tensor,
}

pub struct Sam3 {
    vision: vision::VisionEncoder,
    text: text::TextEncoder,
    enc: detr::Encoder,
    dec: detr::Decoder,
    scoring: detr::Scoring,
    mask: detr::MaskDecoder,
    geometry: geometry::GeometryEncoder,
    pos72: Tensor,
    tokenizer: tokenizers::Tokenizer,
    pub device: Device,
    pub dtype: DType,
}

impl Sam3 {
    /// Load from a local safetensors checkpoint + the sibling `tokenizer.json`.
    pub fn from_file(weights: &std::path::Path, tokenizer: &std::path::Path, device: &Device, dtype: DType) -> Result<Self> {
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights], dtype, device)? };
        let d = vb.pp("detector_model");
        let mut tk = tokenizers::Tokenizer::from_file(tokenizer).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
        tk.with_truncation(None).map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(Self {
            vision: vision::VisionEncoder::new(d.pp("vision_encoder"), device)?,
            text: text::TextEncoder::new(d.clone(), device, dtype)?,
            enc: detr::Encoder::new(d.pp("detr_encoder"))?,
            dec: detr::Decoder::new(d.pp("detr_decoder"))?,
            scoring: detr::Scoring::new(d.pp("dot_product_scoring"))?,
            mask: detr::MaskDecoder::new(d.pp("mask_decoder"))?,
            geometry: geometry::GeometryEncoder::new(d.pp("geometry_encoder"))?,
            pos72: vision::sine_pos(SIDE, SIDE, device, dtype)?.flatten_from(2)?.transpose(1, 2)?.contiguous()?,
            tokenizer: tk,
            device: device.clone(),
            dtype,
        })
    }

    /// Load from a local directory containing `model.safetensors` + `tokenizer.json`.
    pub fn from_dir(dir: &std::path::Path, device: &Device, dtype: DType) -> Result<Self> {
        let weights = dir.join("model.safetensors");
        let tokenizer = dir.join("tokenizer.json");
        Self::from_file(&weights, &tokenizer, device, dtype)
    }

    /// Downloads `facebook/sam3` through ModelScope on first use (only the
    /// `.safetensors` checkpoint and the tokenizer are fetched).
    pub fn from_pretrained(device: &Device, dtype: DType) -> Result<Self> {
        let dir = ensure_pretrained(REPO)?;
        Self::from_dir(&dir, device, dtype)
    }

    /// `[BOS, tokens..., EOS]` padded with EOS to 32, plus the 0/1 validity of each position.
    pub fn tokenize(&self, prompt: &str) -> Result<(Vec<u32>, Vec<u8>)> {
        let enc = self.tokenizer.encode(prompt, true).map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
        let mut ids: Vec<u32> = enc.get_ids().to_vec();
        ids.truncate(text::MAX_LEN);
        let mut valid = vec![1u8; ids.len()];
        ids.resize(text::MAX_LEN, 49407);
        valid.resize(text::MAX_LEN, 0);
        Ok((ids, valid))
    }

    /// Blocks until queued device work is done (for timing).
    pub fn sync(&self) -> Result<()> {
        Ok(self.device.synchronize()?)
    }

    /// Position tokens of the 72x72 level `[1, 5184, 256]`.
    pub fn pos72(&self) -> &Tensor {
        &self.pos72
    }

    /// Geometry encoder output for normalized `(cx, cy, w, h)` boxes (exposed for tests).
    pub fn geometry_features(&self, boxes: &[[f32; 4]], labels: &[u32], fpn72: &Tensor, pos: &Tensor) -> Result<Tensor> {
        Ok(self.geometry.forward(boxes, labels, fpn72, pos)?)
    }

    /// ViT tokens and FPN levels for a `[1, 3, 1008, 1008]` image tensor.
    pub fn encode_pixels_full(&self, pixel_values: &Tensor) -> Result<(Tensor, Vec<Tensor>)> {
        let (tokens, levels) = self.vision.forward(&pixel_values.to_dtype(self.dtype)?)?;
        Ok((tokens, levels.into_iter().take(3).collect()))
    }

    /// Run the vision encoder on an image.
    pub fn encode_image(&self, img: &RgbImage) -> Result<ImageFeatures> {
        let px = image_proc::prepare_square(img, SIZE, [127.5; 3], [127.5; 3], &self.device, self.dtype)?;
        let (_tokens, fpn) = self.encode_pixels_full(&px)?;
        Ok(ImageFeatures { fpn, orig: (img.height() as usize, img.width() as usize) })
    }

    pub fn text_features(&self, ids: &[u32]) -> Result<Tensor> {
        Ok(self.text.forward(ids)?)
    }

    /// Everything after the vision encoder, for one prompt.
    fn head(&self, fpn: &[Tensor], text: &Tensor, valid: &[u8]) -> Result<Outputs> {
        let mask = nn::key_padding_mask(valid, self.dtype, &self.device)?;
        let vis = fpn[2].flatten_from(2)?.transpose(1, 2)?.contiguous()?;
        let enc = self.enc.forward(&vis, &self.pos72, text, &mask)?;
        let dec = self.dec.forward(&enc, &self.pos72, text, &mask, SIDE, SIDE)?;
        let logits = self.scoring.forward(&dec.queries, text, valid)?;
        let masks = self.mask.forward(&dec.queries, &fpn[..2], &enc, text, &mask, SIDE)?;
        Ok(Outputs { logits, boxes: detr::boxes_xyxy(&dec.boxes)?, presence: dec.presence, masks })
    }

    /// Prompt features and validity for a text prompt plus optional exemplar boxes. `boxes`: pixel
    /// `([x0, y0, x1, y1], positive)` in the original image.
    pub fn prompt_features(&self, f: &ImageFeatures, prompt: &str, boxes: &[([f32; 4], bool)]) -> Result<(Tensor, Vec<u8>)> {
        let (ids, mut valid) = self.tokenize(prompt)?;
        let mut feats = self.text_features(&ids)?;
        if !boxes.is_empty() {
            let (oh, ow) = (f.orig.0 as f32, f.orig.1 as f32);
            let norm: Vec<[f32; 4]> = boxes.iter().map(|(b, _)| [(b[0] + b[2]) / 2.0 / ow, (b[1] + b[3]) / 2.0 / oh, (b[2] - b[0]) / ow, (b[3] - b[1]) / oh]).collect();
            let labels: Vec<u32> = boxes.iter().map(|(_, p)| *p as u32).collect();
            let geo = self.geometry.forward(&norm, &labels, &f.fpn[2], &self.pos72)?;
            valid.extend(std::iter::repeat_n(1u8, geo.dim(1)?));
            feats = Tensor::cat(&[&feats, &geo], 1)?;
        }
        Ok((feats, valid))
    }

    /// Instances matching `prompt` whose score (`sigmoid(logit) * sigmoid(presence)`) exceeds `threshold`.
    pub fn segment(&self, f: &ImageFeatures, prompt: &str, threshold: f32) -> Result<Vec<Instance>> {
        self.segment_with(f, prompt, &[], threshold)
    }

    /// Like [`segment`](Self::segment) with exemplar boxes ("find more things like this"; positive or negative).
    /// Use the prompt `"visual"` for a purely visual query.
    pub fn segment_with(&self, f: &ImageFeatures, prompt: &str, boxes: &[([f32; 4], bool)], threshold: f32) -> Result<Vec<Instance>> {
        let (text, valid) = self.prompt_features(f, prompt, boxes)?;
        let o = self.head(&f.fpn, &text, &valid)?;
        let sig = |t: &Tensor| -> Result<Vec<f32>> { Ok(candle_nn::ops::sigmoid(&t.to_dtype(DType::F32)?)?.flatten_all()?.to_vec1::<f32>()?) };
        let presence = sig(&o.presence)?[0];
        let scores: Vec<f32> = sig(&o.logits)?.into_iter().map(|s| s * presence).collect();
        let boxes = o.boxes.to_dtype(DType::F32)?.squeeze(0)?.to_vec2::<f32>()?;
        let (oh, ow) = f.orig;
        let mut out = vec![];
        for (q, &s) in scores.iter().enumerate() {
            if s <= threshold {
                continue;
            }
            let m = candle_nn::ops::sigmoid(&o.masks.narrow(1, q, 1)?.to_dtype(DType::F32)?)?.upsample_bilinear2d(oh, ow, false)?;
            let data: Vec<u8> = m.gt(0.5f32)?.to_dtype(DType::U8)?.flatten_all()?.to_vec1::<u8>()?;
            let b = &boxes[q];
            out.push(Instance { score: s, bbox: [b[0] * ow as f32, b[1] * oh as f32, b[2] * ow as f32, b[3] * oh as f32], mask: Mask { width: ow, height: oh, data, iou: s } });
        }
        out.sort_by(|a, b| b.score.total_cmp(&a.score));
        Ok(out)
    }
}
