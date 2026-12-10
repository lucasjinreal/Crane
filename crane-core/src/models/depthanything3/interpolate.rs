//! Bicubic interpolation of the backbone position embedding, and the UV
//! positional embedding used by the DPT head. Ports the reference arithmetic
//! (`vendor/depth-anything.cpp/src/dino_backbone.cpp` and `src/uv_posembed.cpp`).

/// Catmull-Rom kernel, a = -0.75 (PyTorch bicubic, matches cv2/INTER_CUBIC).
fn cubic(x: f32) -> f32 {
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

/// Bicubic-interpolate the square `M x M` position embedding (rows 1..=M*M of
/// `pos_embed`) to `(gh, gw)`, with `pos_embed[0]` (cls) kept verbatim.
/// Returns `[(1 + gh*gw) * embed]`, token-major / channel-minor.
pub fn interp_pos_embed(
    pos_embed: &[f32],
    M: usize,
    gh: usize,
    gw: usize,
    offset: f32,
    embed: usize,
) -> Vec<f32> {
    if gh == 0 || gw == 0 {
        return vec![0f32; (1 + gh * gw) * embed];
    }
    let mut out = vec![0f32; (1 + gh * gw) * embed];
    // cls row (verbatim)
    for ch in 0..embed {
        out[ch] = pos_embed[ch];
    }
    let sx = (gw as f32 + offset) / M as f32;
    let sy = (gh as f32 + offset) / M as f32;
    let src = |r: i32, c: i32, ch: usize| -> f32 {
        let row = 1 + r as usize * M + c as usize;
        pos_embed[row * embed + ch]
    };
    for oy in 0..gh {
        let iy = (oy as f32 + 0.5) / sy - 0.5;
        let y0 = iy.floor() as i32;
        let fy = iy - y0 as f32;
        for ox in 0..gw {
            let ix = (ox as f32 + 0.5) / sx - 0.5;
            let x0 = ix.floor() as i32;
            let fx = ix - x0 as f32;
            let orow = 1 + oy * gw + ox;
            for ch in 0..embed {
                let mut acc = 0f32;
                for m in -1i32..=2 {
                    let wyv = cubic(fy - m as f32);
                    let yy = (y0 + m).clamp(0, M as i32 - 1) as i32;
                    for n in -1i32..=2 {
                        let wxv = cubic(fx - n as f32);
                        let xx = (x0 + n).clamp(0, M as i32 - 1) as i32;
                        acc += wyv * wxv * src(yy, xx, ch);
                    }
                }
                out[orow * embed + ch] = acc;
            }
        }
    }
    out
}

/// UV positional embedding for the DPT head — RAW (not ratio-scaled), flattened
/// `(H, W, C)` row-major: element (y,x,c) at `((y*pw + x)*C + c)`.
/// `pw`/`ph` are the grid dims of the map this feeds; `aspect = W/H` of the
/// *pixel* geometry.
pub fn uv_pos_embed(pw: usize, ph: usize, C: usize, aspect: f32, omega0: f32) -> Vec<f32> {
    let mut out = vec![0f32; ph * pw * C];
    if pw == 0 || ph == 0 || C == 0 {
        return out;
    }

    let diag = (aspect as f64 * aspect as f64 + 1.0).sqrt();
    let span_x = aspect as f64 / diag;
    let span_y = 1.0 / diag;
    let left_x = -span_x * (pw as f64 - 1.0) / pw as f64;
    let right_x = span_x * (pw as f64 - 1.0) / pw as f64;
    let top_y = -span_y * (ph as f64 - 1.0) / ph as f64;
    let bottom_y = span_y * (ph as f64 - 1.0) / ph as f64;

    let mut x_coords = vec![0.0f64; pw];
    if pw == 1 {
        x_coords[0] = left_x;
    } else {
        let step = (right_x - left_x) / (pw - 1) as f64;
        for (i, v) in x_coords.iter_mut().enumerate() {
            *v = left_x + i as f64 * step;
        }
    }
    let mut y_coords = vec![0.0f64; ph];
    if ph == 1 {
        y_coords[0] = top_y;
    } else {
        let step = (bottom_y - top_y) / (ph - 1) as f64;
        for (i, v) in y_coords.iter_mut().enumerate() {
            *v = top_y + i as f64 * step;
        }
    }

    let d = C / 2; // channels per axis
    let f = d / 2; // frequencies per axis
    let mut omega = vec![0.0f64; f];
    for (j, v) in omega.iter_mut().enumerate() {
        let e = j as f64 / (d as f64 / 2.0);
        *v = 1.0 / (omega0 as f64).powf(e);
    }

    for y in 0..ph {
        for x in 0..pw {
            let xc = x_coords[x];
            let yc = y_coords[y];
            let base = (y * pw + x) * C;
            // emb_x on [0, D), emb_y on [D, 2D)
            for j in 0..f {
                let o = xc * omega[j];
                out[base + j] = o.sin() as f32;
                out[base + f + j] = o.cos() as f32;
            }
            for j in 0..f {
                let o = yc * omega[j];
                out[base + d + j] = o.sin() as f32;
                out[base + d + f + j] = o.cos() as f32;
            }
        }
    }
    out
}
