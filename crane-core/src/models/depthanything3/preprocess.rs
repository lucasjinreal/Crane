//! cv2-faithful preprocessing for Depth Anything 3: resize the longest side to
//! the target processing resolution ("upper_bound_resize"), then round each
//! dimension to a multiple of the patch size, then normalize. Ports the reference
//! resizer from `vendor/depth-anything.cpp/src/preprocess.cpp` (INTER_CUBIC /
//! INTER_AREA, uint8-quantized between stages).

use candle_core::{DType, Device, Result, Tensor};
use image::{Rgb, RgbImage};

/// Processed image plus the geometry needed to map depths back.
pub struct Preprocessed {
    /// `[1, 3, H, W]` normalized
    pub tensor: Tensor,
    pub out_w: usize,
    pub out_h: usize,
    pub orig_w: usize,
    pub orig_h: usize,
    pub scale_w: f32,
    pub scale_h: f32,
}

/// Catmull-Rom (a = -0.75, PyTorch/cv2 bicubic).
fn cubic_w(x: f32) -> f32 {
    const A: f32 = -0.75;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// cv::round (round half to even) + clamp — keep the image uint8.
fn sat_u8(v: f32) -> u8 {
    v.round_ties_even().clamp(0.0, 255.0) as u8
}

/// Separable Catmull-Rom resize, float intermediate, single saturate at the end.
fn resize_cubic(src: &RgbImage, dw: usize, dh: usize) -> RgbImage {
    let sw = src.width() as usize;
    let sh = src.height() as usize;
    let mut dst = RgbImage::new(dw as u32, dh as u32);
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return dst;
    }
    let sx = sw as f32 / dw as f32;
    let sy = sh as f32 / dh as f32;

    // Precompute x taps.
    let mut xidx = vec![0i32; dw * 4];
    let mut xwt = vec![0f32; dw * 4];
    for x in 0..dw {
        let fx = (x as f32 + 0.5) * sx - 0.5;
        let ix = fx.floor() as i32;
        let t = fx - ix as f32;
        let w = [cubic_w(t + 1.0), cubic_w(t), cubic_w(t - 1.0), cubic_w(t - 2.0)];
        for k in 0..4 {
            xidx[x * 4 + k] = (ix - 1 + k as i32).clamp(0, sw as i32 - 1);
            xwt[x * 4 + k] = w[k];
        }
    }

    // Horizontal pass: sh x dw x 3 float.
    let mut tmp = vec![0f32; sh * dw * 3];
    for y in 0..sh {
        for x in 0..dw {
            for c in 0..3 {
                let mut acc = 0f32;
                for k in 0..4 {
                    acc += xwt[x * 4 + k] * src[(xidx[x * 4 + k] as usize as u32, y as u32)][c] as f32;
                }
                tmp[(y * dw + x) * 3 + c] = acc;
            }
        }
    }

    // Vertical pass + saturate.
    for y in 0..dh {
        let fy = (y as f32 + 0.5) * sy - 0.5;
        let iy = fy.floor() as i32;
        let t = fy - iy as f32;
        let w = [cubic_w(t + 1.0), cubic_w(t), cubic_w(t - 1.0), cubic_w(t - 2.0)];
        let yi = [0usize, 1, 2, 3].map(|k| (iy - 1 + k as i32).clamp(0, sh as i32 - 1) as usize);
        for x in 0..dw {
            let mut out = [0u8; 3];
            for c in 0..3 {
                let mut acc = 0f32;
                for k in 0..4 {
                    acc += w[k] * tmp[(yi[k] * dw + x) * 3 + c];
                }
                out[c] = sat_u8(acc);
            }
            dst[(x as u32, y as u32)] = Rgb(out);
        }
    }
    dst
}

/// cv2 INTER_AREA decimation table: one (di, si, alpha) per tap.
fn area_tab(ssize: usize, dsize: usize) -> Vec<(usize, usize, f32)> {
    let mut tab = Vec::new();
    let scale = ssize as f32 / dsize as f32;
    for dx in 0..dsize {
        let fsx1 = dx as f32 * scale;
        let fsx2 = fsx1 + scale;
        let cell_width = scale.min(ssize as f32 - fsx1);
        let mut sx1 = fsx1.ceil() as i32;
        let mut sx2 = fsx2.floor() as i32;
        sx2 = sx2.min(ssize as i32 - 1);
        sx1 = sx1.min(sx2);
        if sx1 as f32 - fsx1 > 1e-3 {
            tab.push((dx, (sx1 - 1).max(0) as usize, (sx1 as f32 - fsx1) / cell_width));
        }
        for sx in sx1..sx2 {
            tab.push((dx, sx as usize, 1.0 / cell_width));
        }
        if fsx2 - sx2 as f32 > 1e-3 {
            tab.push((dx, sx2 as usize, (fsx2 - sx2 as f32).min(1.0).min(cell_width) / cell_width));
        }
    }
    tab
}

/// cv2 INTER_AREA (downscale). Falls back to bilinear when upscaling.
fn resize_area(src: &RgbImage, dw: usize, dh: usize) -> RgbImage {
    let sw = src.width() as usize;
    let sh = src.height() as usize;
    if dw >= sw && dh >= sh {
        return resize_bilinear(src, dw, dh);
    }
    let xtab = area_tab(sw, dw);
    let ytab = area_tab(sh, dh);

    // Horizontal pass.
    let mut tmp = vec![0f32; sh * dw * 3];
    for y in 0..sh {
        for &(di, si, alpha) in &xtab {
            for c in 0..3 {
                tmp[(y * dw + di) * 3 + c] += alpha * src[(si as u32, y as u32)][c] as f32;
            }
        }
    }

    // Vertical pass + saturate.
    let mut acc = vec![0f32; dh * dw * 3];
    for &(di, si, alpha) in &ytab {
        for x in 0..dw {
            for c in 0..3 {
                acc[(di * dw + x) * 3 + c] += alpha * tmp[(si * dw + x) * 3 + c];
            }
        }
    }
    let mut dst = RgbImage::new(dw as u32, dh as u32);
    for i in 0..dw * dh {
        let (x, y) = (i % dw, i / dw);
        dst[(x as u32, y as u32)] = Rgb([sat_u8(acc[i * 3]), sat_u8(acc[i * 3 + 1]), sat_u8(acc[i * 3 + 2])]);
    }
    dst
}

/// Plain bilinear resize (fallback for the rare upscale-via-AREA case).
fn resize_bilinear(src: &RgbImage, dw: usize, dh: usize) -> RgbImage {
    let sw = src.width() as usize;
    let sh = src.height() as usize;
    let mut dst = RgbImage::new(dw as u32, dh as u32);
    let sx = sw as f32 / dw as f32;
    let sy = sh as f32 / dh as f32;
    for y in 0..dh {
        let fy = (y as f32 + 0.5) * sy - 0.5;
        let y0 = fy.floor() as i32;
        let wy = fy - y0 as f32;
        let y0c = y0.clamp(0, sh as i32 - 1) as usize;
        let y1c = (y0 + 1).clamp(0, sh as i32 - 1) as usize;
        for x in 0..dw {
            let fx = (x as f32 + 0.5) * sx - 0.5;
            let x0 = fx.floor() as i32;
            let wx = fx - x0 as f32;
            let x0c = x0.clamp(0, sw as i32 - 1) as usize;
            let x1c = (x0 + 1).clamp(0, sw as i32 - 1) as usize;
            let mut out = [0u8; 3];
            for c in 0..3 {
                let top = src[(x0c as u32, y0c as u32)][c] as f32 * (1.0 - wx) + src[(x1c as u32, y0c as u32)][c] as f32 * wx;
                let bot = src[(x0c as u32, y1c as u32)][c] as f32 * (1.0 - wx) + src[(x1c as u32, y1c as u32)][c] as f32 * wx;
                out[c] = sat_u8(top * (1.0 - wy) + bot * wy);
            }
            dst[(x as u32, y as u32)] = Rgb(out);
        }
    }
    dst
}

/// Python `round` (ties to even).
fn py_round(x: f32) -> usize {
    x.round_ties_even() as usize
}

fn nearest_multiple(x: i32, p: i32) -> i32 {
    let down = (x / p) * p;
    let up = down + p;
    if (up - x).abs() <= (x - down).abs() { up } else { down }
}

/// Real DA3 "upper_bound_resize" policy: resize the longest side to `target`,
/// then round each dimension to a multiple of `patch`, then normalize.
pub fn resize_normalize(
    img: &RgbImage,
    patch: usize,
    target: usize,
    img_mean: [f32; 3],
    img_std: [f32; 3],
    device: &Device,
    dtype: DType,
) -> Result<Preprocessed> {
    let ow = img.width() as usize;
    let oh = img.height() as usize;

    // Step 1: boundary resize (longest side -> target).
    let mut cur = img.clone();
    {
        let bound = cur.width().max(cur.height()) as usize;
        if bound != target {
            let scale = target as f32 / bound as f32;
            let nw = py_round(cur.width() as f32 * scale).max(1);
            let nh = py_round(cur.height() as f32 * scale).max(1);
            cur = if scale > 1.0 { resize_cubic(&cur, nw, nh) } else { resize_area(&cur, nw, nh) };
        }
    }

    // Step 2: make each dimension divisible by `patch`.
    let nw = nearest_multiple(cur.width() as i32, patch as i32).max(1) as usize;
    let nh = nearest_multiple(cur.height() as i32, patch as i32).max(1) as usize;
    if nw != cur.width() as usize || nh != cur.height() as usize {
        let upscale = (nw as i32 > cur.width() as i32) || (nh as i32 > cur.height() as i32);
        cur = if upscale { resize_cubic(&cur, nw, nh) } else { resize_area(&cur, nw, nh) };
    }

    let (h, w) = (cur.height() as usize, cur.width() as usize);
    let mut chw = vec![0f32; 3 * h * w];
    for c in 0..3 {
        for y in 0..h {
            for x in 0..w {
                let v = cur[(x as u32, y as u32)][c] as f32 / 255.0;
                chw[(c * h + y) * w + x] = (v - img_mean[c]) / img_std[c];
            }
        }
    }

    let tensor = Tensor::from_vec(chw, (1, 3, h, w), device)?.to_dtype(dtype)?;
    Ok(Preprocessed {
        tensor,
        out_w: w,
        out_h: h,
        orig_w: ow,
        orig_h: oh,
        scale_w: w as f32 / ow as f32,
        scale_h: h as f32 / oh as f32,
    })
}
