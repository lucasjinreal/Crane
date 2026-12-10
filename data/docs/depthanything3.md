# Depth Anything 3 — monocular depth + confidence (quick start)

Depth Anything 3 (`depth-anything/DA3-*`, ViT-L / ViT-B) predicts a dense **metric
depth map** and per-pixel **confidence** from a single image — the monocular depth
path of [`depth-anything/DA3-Base`](https://huggingface.co/depth-anything/DA3-BASE).
Crane runs the image path of the model on CPU, NVIDIA CUDA and Apple Metal —
plain candle, same operator chain as the `depth-anything.cpp` reference:
upper-bound (cv2-faithful) preprocessing, DINOv2-style ViT backbone (RoPE, qk-norm,
layer-scale, 24²/8² window grouping) and the DualDPT head.

The CAM/pose, 3D-Gaussian and sky heads are intentionally not implemented.

## Weights

Two fine-tuned variants are mirrored on ModelScope (both public):

```bash
# DA3-LARGE-1.1 (this repo's default demo)
modelscope download depth-anything/DA3-LARGE-1.1 --local_dir checkpoints/depth-anything3
# or the BASE checkpoint via hugging face / hf-hub (used by from_pretrained)
```

Only `model.safetensors` + `config.json` are needed — the model is loaded directly
from the checkpoint with no conversion step. If `--model-path` is not given and
`checkpoints/depth-anything3/` does not exist, the CLI downloads
`depth-anything/DA3-BASE` via hf-hub into the HuggingFace cache (first run, then cached).

## CLI

```bash
cargo run --release --features cuda -p crane-examples --bin depth_cli -- \
  <IMAGE> --device cuda
```

The debug build is very slow on CPU (the full 1008×1008 ViT) — build with `--features cuda`
and `--device cuda` to use the GPU (`f32` on CPU is the default, `f16` on CUDA).

Examples:

```bash
# GPU (the depth demo uses DA3-LARGE-1.1 mirrored on ModelScope)
./target/release/depth_cli data/images/000000000308.jpg --device cuda \
  --model-path checkpoints/depth-anything3

# CPU
./target/release/depth_cli photo.jpg

# Local checkpoint dir or a single .safetensors
./target/release/depth_cli photo.jpg --model-path checkpoints/depth-anything3 --output out.png
```

Output (mountain road sample, 1024×680):

```
Depth of data/images/mountains.jpg (1024x680 -> 504x336): 1.04s
  depth: min=0.765  max=10.080  (m)
  confidence: mean=1.028
side-by-side (original | depth) saved to data/docs/assets/depth-mountain.png
```

![Side-by-side: original | DA3-LARGE-1.1 depth map](assets/depth-mountain.png)

Output (coffee shop sample, 1024×680):

```
Depth of data/images/street.jpg (1024x680 -> 504x336): 1.03s
  depth: min=0.914  max=1.416  (m)
  confidence: mean=8.856
side-by-side (original | depth) saved to data/docs/assets/depth-street.png
```

![Side-by-side: street coffee scene | DA3-LARGE-1.1 depth map](assets/depth-street.png)

The visualization is a side-by-side image (original left, turbo-gradient depth right,
both at the original size) written to `<img-stem>_depth.png` (`--output` to override),
computed at the processed resolution (`geometry` is recorded: `out_w`/`out_h` and
`orig_w`/`orig_h` + `scale_w`/`scale_h`). The output map is visited at the processed
size — interpolate the dimensions back if you need the source size.

## Crane SDK

`cargo run -p crane-examples` builds `depth_cli`; the same logic is available via
the Crane SDK. Both SAM 3 and DA3 live in **one perception client**:

```rust
use crane::common::config::{CommonConfig, DataType, DeviceConfig};
use crane::llm::LlmModelType;
use crane::vision::PerceptionClient;

fn main() -> crane::common::CraneResult<()> {
    // CPU default; on a GPU set DeviceConfig::Cuda(0) and DataType::F16.
    let config = CommonConfig {
        model_path: "checkpoints/depth-anything3".to_string(), // dir or .safetensors file
        model_type: LlmModelType::Vision,
        device: DeviceConfig::Cpu,
        dtype: DataType::F32,
        max_memory: None,
    };
    let client = PerceptionClient::depth_anything3(config)?;

    // depth_file(): loads the image, encodes it once and returns depth + confidence
    let out = client.depth_file("photo.jpg")?;
    println!("{}x{} (orig {}x{})", out.out_w, out.out_h, out.orig_w, out.orig_h);
    println!("depth min/max over {}x{} px", out.out_w, out.out_h);
    let (dmin, dmax) = (out.depth.iter().cloned().fold(f32::MAX, f32::min),
                        out.depth.iter().cloned().fold(f32::MIN, f32::max));
    println!("  depth {:.3} .. {:.3} m", dmin, dmax);
    let mean_conf = out.conf.iter().sum::<f32>() / out.conf.len().max(1) as f32;
    println!("  confidence mean {:.3}", mean_conf);
    Ok(())
}
```

Or encode once, score many:

```rust
let client = PerceptionClient::depth_anything3(config)?;
let img = image::open("photo.jpg")?.to_rgb8();
let out = client.depth(&img)?;   // ViT + DualDPT head, one pass
```

The client also understands a missing `model_path`: it downloads through hf-hub
into the cache and loads from there.

## Notes & limitations

- Only the monocular image path is implemented: no video, no multi-view, no
  confidence-map > 2 channels. The DualDPT depth + confidence head is supported
  (the CAM/pose and Gaussian-splatting heads are not).
- Output resolution is the processed size (longest side = 504 for the BASE
  family, rounded to a multiple of 14); the returned `scale_w`/`scale_h` and
  `orig_w`/`orig_h` let callers interpolate to the source size.
- Weights are plain f32 in the checkpoint and load as F32 on CPU / F16 on GPU
  (F32 on CUDA is also fine, ~2× memory).
