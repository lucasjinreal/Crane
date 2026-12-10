//! Depth Anything 3 monocular depth estimation with a side-by-side visualization
//! (original | depth).
//!
//! Downloads the public `depth-anything/DA3-BASE` checkpoint via hf-hub
//! (or uses a local checkpoint with `--model-path`), runs one forward pass,
//! prints depth stats and writes a side-by-side PNG.
//!
//! Usage:
//!   depth_cli <IMAGE> [--model-path <model.safetensors|dir>] [--device cpu|cuda|metal|rocm|sycl]
//!                     [--dtype f32|f16|bf16] [--output out.png]

use clap::Parser;
use crane::common::config::{CommonConfig, DataType, DeviceConfig};
use crane::llm::LlmModelType;
use crane::vision::PerceptionClient;
use image::{ImageBuffer, Rgb, RgbImage};

#[derive(Parser, Debug)]
#[command(name = "depth_cli", about = "Depth Anything 3 monocular depth + confidence")]
struct Args {
    /// Input image path
    image: String,
    /// Local model.safetensors or a model dir (`model.safetensors` + `config.json`).
    /// Defaults to downloading depth-anything/DA3-BASE via hf-hub.
    #[arg(long)]
    model_path: Option<String>,
    /// cpu | cuda | metal | rocm | sycl (default: cpu)
    #[arg(long, default_value = "cpu")]
    device: String,
    /// f32 | f16 | bf16 (default: f32 on CPU, f16 elsewhere)
    #[arg(long)]
    dtype: Option<String>,
    /// Where to write the visualization (default: <img-stem>_depth.png)
    #[arg(long)]
    output: Option<String>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    // Keep the same convention as sam_cli: a local `checkpoints/depth-anything3` wins.
    let model_path = args.model_path.clone().unwrap_or_else(|| {
        if std::path::Path::new("checkpoints/depth-anything3").is_dir() {
            "checkpoints/depth-anything3".to_string()
        } else {
            String::new()
        }
    });

    let device = match args.device.to_lowercase().as_str() {
        "cpu" => DeviceConfig::Cpu,
        "cuda" => DeviceConfig::Cuda(0),
        "metal" => DeviceConfig::Metal,
        "rocm" => DeviceConfig::Rocm(0),
        "sycl" => DeviceConfig::Sycl(0),
        other => return Err(format!("unknown device '{other}' (cpu|cuda|metal|rocm|sycl)").into()),
    };
    let dtype = match args.dtype.as_deref().map(|s| s.to_lowercase()) {
        Some(d) => match d.as_str() {
            "f32" => DataType::F32,
            "f16" | "fp16" => DataType::F16,
            "bf16" | "bfloat16" => DataType::BF16,
            other => return Err(format!("unknown dtype '{other}' (f32|f16|bf16)").into()),
        },
        None => match device {
            DeviceConfig::Cpu => DataType::F32,
            _ => DataType::F16,
        },
    };

    let downloading = model_path.is_empty();
    let config = CommonConfig {
        model_path,
        model_type: LlmModelType::Vision,
        device,
        dtype,
        max_memory: None,
    };
    if downloading {
        println!("Downloading depth-anything/DA3-BASE via hf-hub (cached afterward)...");
    }

    let client = PerceptionClient::depth_anything3(config)?;

    let img = image::open(&args.image)
        .map_err(|e| format!("failed to open {}: {e}", args.image))?
        .to_rgb8();

    let started = std::time::Instant::now();
    let out = client.depth(&img)?;
    let elapsed = started.elapsed();

    let (dmin, dmax) = depth_stats(&out.depth);
    // coarse 1/12-grid average of the depth field — a quick sanity table
    {
        let rows = 6usize;
        let cols = 8usize;
        let cell_w = out.out_w / cols;
        let cell_h = out.out_h / rows;
        println!("  depth grid (rows top->bottom, cols left->right, mean m):");
        for ry in 0..rows {
            let mut line = String::new();
            for rx in 0..cols {
                let mut acc = 0f32;
                let mut n = 0usize;
                for y in (ry * cell_h)..(ry + 1) * cell_h.min(out.out_h) {
                    for x in (rx * cell_w)..(rx + 1) * cell_w.min(out.out_w) {
                        acc += out.depth[y * out.out_w + x];
                        n += 1;
                    }
                }
                let v = if n > 0 { acc / n as f32 } else { 0.0 };
                line.push_str(&format!("{v:6.2} "));
            }
            println!("    {line}");
        }
    }
    let cmean = if out.conf.is_empty() {
        0.0
    } else {
        out.conf.iter().sum::<f32>() / out.conf.len() as f32
    };

    println!(
        "Depth of {} ({}x{} -> {}x{}): {:.2}s",
        args.image,
        out.orig_w,
        out.orig_h,
        out.out_w,
        out.out_h,
        elapsed.as_secs_f32()
    );
    println!(
        "  depth: min={dmin:.3}  max={dmax:.3}  (m)"
    );
    if !out.conf.is_empty() {
        println!("  confidence: mean={cmean:.3}");
    }

    let output = args.output.unwrap_or_else(|| {
        let stem = std::path::Path::new(&args.image)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "depth".to_string());
        format!("{stem}_depth.png")
    });

    // Side-by-side: original (left) | turbo-colorized depth (right), upscaled
    // to the original size so the two halves align pixel for pixel.
    let colorized = colorize(&out.depth, out.out_w, out.out_h);
    let depth_up = upscale(&colorized, img.width(), img.height());
    let sep = 2u32;
    let mut side = RgbImage::new(img.width() + sep + depth_up.width(), img.height());
    for (x, y, px) in img.enumerate_pixels() {
        side.put_pixel(x, y, *px);
    }
    for (x, y, px) in depth_up.enumerate_pixels() {
        side.put_pixel(img.width() + sep + x, y, *px);
    }
    side.save(&output).map_err(|e| format!("failed to write {output}: {e}"))?;
    println!("side-by-side (original | depth) saved to {output}");

    Ok(())
}

/// Bilinear-upsample an RGBA/RGB image to `(nw, nh)` (same math as image::resize, but
/// implemented directly so we can avoid an extra dependency for the common case).
fn upscale(img: &RgbImage, nw: u32, nh: u32) -> RgbImage {
    let (w, h) = (img.width(), img.height());
    let (sw, sh) = (w as f32 / nw as f32, h as f32 / nh as f32);
    let mut out = RgbImage::new(nw, nh);
    for y in 0..nh {
        let fy = (y as f32 + 0.5) * sh - 0.5;
        let y0 = fy.floor().max(0.0) as u32;
        let y1 = (y0 + 1).min(h - 1);
        let wy = fy - y0 as f32;
        for x in 0..nw {
            let fx = (x as f32 + 0.5) * sw - 0.5;
            let x0 = fx.floor().max(0.0) as u32;
            let x1 = (x0 + 1).min(w - 1);
            let wx = fx - x0 as f32;
            let (a, b) = (img[(x0, y0)].0, img[(x1, y0)].0);
            let (c, d) = (img[(x0, y1)].0, img[(x1, y1)].0);
            let mut out_px = [0u8; 3];
            for k in 0..3 {
                let top = a[k] as f32 * (1.0 - wx) + b[k] as f32 * wx;
                let bot = c[k] as f32 * (1.0 - wx) + d[k] as f32 * wx;
                out_px[k] = (top * (1.0 - wy) + bot * wy) as u8;
            }
            out[(x, y)] = Rgb(out_px);
        }
    }
    out
}

fn depth_stats(depth: &[f32]) -> (f32, f32) {
    let mut min = f32::MAX;
    let mut max = f32::MIN;
    for &d in depth {
        if d < min {
            min = d;
        }
        if d > max {
            max = d;
        }
    }
    (min, max)
}

/// Turbo colormap (approximation) — vivid blue→cyan→green→yellow→red gradient.
fn turbo(t: f32) -> Rgb<u8> {
    let t = t.clamp(0.0, 1.0);
    let r = (34.61f32 + t * 293.66f32 * (1.0 - t).min(1.0)).clamp(0.0, 255.0);
    let _ = (r,);
    // Simpler piecewise approximation
    let r = if t < 0.25 { 34.0 + t * 4.0 * (0.5) } else if t < 0.5 { 230.0 - (t - 0.25) * 4.0 * 0.9 } else if t < 0.75 { 230.0 } else { 255.0 - (t - 0.75) * 4.0 * 18.0 };
    let g = if t < 0.25 { 25.0 + t * 4.0 * 190.0 } else if t < 0.5 { 234.0 - (t - 0.25) * 4.0 * 40.0 } else if t < 0.75 { 234.0 } else { 180.0 - (t - 0.75) * 4.0 * 190.0 };
    let b = if t < 0.5 { 120.0 + t * 4.0 * 160.0 } else if t < 0.75 { 210.0 - (t - 0.5) * 4.0 * 160.0 } else { 100.0 };
    let p = |v: f32| v.clamp(0.0, 255.0) as u8;
    Rgb([p(r), p(g), p(b)])
}

fn colorize(depth: &[f32], w: usize, h: usize) -> RgbImage {
    let (dmin, dmax) = depth_stats(depth);
    let range = (dmax - dmin).max(1e-6);
    let mut out = ImageBuffer::new(w as u32, h as u32);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let t = (depth[i] - dmin) / range;
            out[(x as u32, y as u32)] = turbo(t);
        }
    }
    out
}
