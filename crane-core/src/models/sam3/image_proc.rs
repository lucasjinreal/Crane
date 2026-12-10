//! SAM image preprocessing: squash the image to a square, normalize.

use candle_core::{DType, Device, Result, Tensor};
use image::{imageops, RgbImage};

/// Squashes the image to `size x size` (no aspect preservation, no padding), as SAM 3 does.
pub fn prepare_square(img: &RgbImage, size: usize, mean: [f32; 3], std: [f32; 3], device: &Device, dtype: DType) -> Result<Tensor> {
    let resized = imageops::resize(img, size as u32, size as u32, imageops::FilterType::Triangle);
    let mut out = vec![0f32; 3 * size * size];
    for (i, px) in resized.pixels().enumerate() {
        for c in 0..3 {
            out[c * size * size + i] = (px[c] as f32 - mean[c]) / std[c];
        }
    }
    Tensor::from_vec(out, (1, 3, size, size), device)?.to_dtype(dtype)
}

/// Load an image file as RGB.
pub fn load_rgb(path: &std::path::Path) -> anyhow::Result<RgbImage> {
    let img = image::open(path)?;
    Ok(img.to_rgb8())
}
