//! SAM 3 text-prompted instance segmentation with immediate visualization.
//!
//! Downloads `facebook/sam3` through ModelScope on first run, or uses a local
//! checkpoint with `--model-path`.
//!
//! Usage:
//!   sam_cli <IMAGE> --prompt "a red car" [--threshold 0.3] [--output out.png]
//!                  [--model-path <model.safetensors|dir>] [--device cpu|cuda|metal|rocm|sycl]
//!                  [--dtype f32|f16|bf16]

use clap::Parser;
use crane::common::config::{CommonConfig, DataType, DeviceConfig};
use crane::llm::LlmModelType;
use crane::vision::PerceptionClient;
use image::{ImageBuffer, Rgb, RgbImage};

#[derive(Parser, Debug)]
#[command(name = "sam_cli", about = "SAM 3 text-prompted instance segmentation")]
struct Args {
    /// Input image path
    image: String,
    /// Text prompt, e.g. "a red car"
    #[arg(short, long)]
    prompt: String,
    /// Minimum instance score (sigmoid(logit) * sigmoid(presence))
    #[arg(long, default_value = "0.3")]
    threshold: f32,
    /// Where to write the visualization (default: <img-stem>_sam.png)
    #[arg(long)]
    output: Option<String>,
    /// Local model.safetensors or model dir (`model.safetensors` + `tokenizer.json`).
    /// Defaults to `checkpoints/sam3` if present, else downloading facebook/sam3 via modelscope.
    #[arg(long)]
    model_path: Option<String>,
    /// cpu | cuda | metal | rocm | sycl (default: cpu)
    #[arg(long, default_value = "cpu")]
    device: String,
    /// f32 | f16 | bf16 (default: f32 on CPU, f16 elsewhere)
    #[arg(long)]
    dtype: Option<String>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    // The crane convention is to keep checkpoints under `checkpoints/`; when a local
    // checkpoint is already there, prefer it over a fresh download.
    let model_path = args.model_path.clone().unwrap_or_else(|| {
        if std::path::Path::new("checkpoints/sam3").is_dir() {
            "checkpoints/sam3".to_string()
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
        println!("Downloading facebook/sam3 via modelscope (this can take a while; cached afterward)...");
    }

    let client = PerceptionClient::sam3(config)?;

    let img = image::open(&args.image)
        .map_err(|e| format!("failed to open {}: {e}", args.image))?
        .to_rgb8();

    let started = std::time::Instant::now();
    let instances = client.segment(&img, &args.prompt, args.threshold)?;
    let elapsed = started.elapsed();

    println!(
        "SAM 3 segmentation of {} for {:?} on image {}x{} ({:.1}s)",
        args.image,
        args.prompt,
        img.width(),
        img.height(),
        elapsed.as_secs_f32()
    );
    if instances.is_empty() {
        println!("  no instances above threshold {}", args.threshold);
    }
    for (i, inst) in instances.iter().enumerate() {
        let [x0, y0, x1, y1] = inst.bbox;
        println!(
            "  [{i}] score={:.3}  bbox=({x0:.0},{y0:.0})-({x1:.0},{y1:.0})",
            inst.score
        );
    }

    let output = args.output.unwrap_or_else(|| {
        let stem = std::path::Path::new(&args.image)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "sam".to_string());
        format!("{stem}_sam.png")
    });

    let vis = render(&img, &instances);
    vis.save(&output).map_err(|e| format!("failed to write {output}: {e}"))?;
    println!("visualization saved to {output}");

    Ok(())
}

/// Colors for the per-instance masks (vivid, distinct-enough hues).
const PALETTE: [(u8, u8, u8); 8] = [
    (255, 82, 82),   // red
    (76, 175, 80),   // green
    (33, 150, 243),  // blue
    (255, 152, 0),   // orange
    (156, 39, 176),  // purple
    (0, 188, 212),   // teal
    (255, 193, 7),   // amber
    (233, 30, 99),   // pink
];

const ALPHA: f32 = 0.45;

fn render(img: &RgbImage, instances: &[crane_core::models::sam3::Instance]) -> RgbImage {
    let mut out: RgbImage = ImageBuffer::from_vec(img.width(), img.height(), img.clone().into_raw()).unwrap();

    for (i, inst) in instances.iter().enumerate() {
        let color = PALETTE[i % PALETTE.len()];
        let color_rgb = [color.0, color.1, color.2];
        let (w, h) = (inst.mask.width, inst.mask.height);
        if w != img.width() as usize || h != img.height() as usize {
            eprintln!("skipping instance {i}: mask {}x{} does not match image {}x{}", w, h, img.width(), img.height());
            continue;
        }

        // Mask fill with alpha blend, linear pass over the image.
        for (idx, px) in out.pixels_mut().enumerate() {
            if inst.mask.data[idx] == 0 {
                continue;
            }
            let mut c = px.0;
            for (k, ch) in c.iter_mut().enumerate() {
                *ch = (*ch as f32 * (1.0 - ALPHA) + color_rgb[k] as f32 * ALPHA) as u8;
            }
            *px = Rgb(c);
        }

        // Stroke the bounding box.
        let [x0, y0, x1, y1] = inst.bbox;
        let (x0, x1, y0, y1) = (
            x0.round().max(0.0).min(img.width().saturating_sub(1) as f32) as u32,
            x1.round().max(0.0).min(img.width().saturating_sub(1) as f32) as u32,
            y0.round().max(0.0).min(img.height().saturating_sub(1) as f32) as u32,
            y1.round().max(0.0).min(img.height().saturating_sub(1) as f32) as u32,
        );
        for x in x0..=x1 {
            for y in y0..=y0.saturating_add(2).min(y1) {
                *out.get_pixel_mut(x, y) = Rgb([color.0, color.1, color.2]);
            }
            for y in y1.saturating_sub(2)..=y1 {
                *out.get_pixel_mut(x, y) = Rgb([color.0, color.1, color.2]);
            }
        }
        for y in y0..=y1 {
            for x in x0..=x0.saturating_add(2).min(x1) {
                *out.get_pixel_mut(x, y) = Rgb([color.0, color.1, color.2]);
            }
            for x in x1.saturating_sub(2)..=x1 {
                *out.get_pixel_mut(x, y) = Rgb([color.0, color.1, color.2]);
            }
        }
    }

    out
}
