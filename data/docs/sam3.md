# SAM 3 — text-prompted instance segmentation (quick start)

SAM 3 (`facebook/sam3`) finds and segments **every instance of a concept** in an
image — e.g. *"a person"*, *"a red car"* — and returns per-instance bounding boxes
and binary masks. Crane runs the **image path** of the model (ViT + FPN backbone,
CLIP text encoder, fusion encoder, DETR decoder, mask head) on CPU, NVIDIA CUDA,
and Apple Metal — plain candle, no custom kernels. The video/tracking path is
not implemented.

## Weights

Weights download through **ModelScope** (not Hugging Face):

```bash
# only the safetensors checkpoint + tokenizer are fetched (the .pt weights are skipped)
modelscope download facebook/sam3 --local_dir checkpoints/sam3 model.safetensors tokenizer.json
```

- Model scope CLI needs to be installed: `pip install modelscope`.
- Only `model.safetensors` (≈3.4 GB) and `tokenizer.json` are downloaded — the
  `.pt` weights in the reference repo are never fetched.
- If `--model-path` is not given and `checkpoints/sam3/` does not exist, the CLI
  downloads into `~/.cache/crane/sam3/` automatically (first run, then cached).

## CLI

```bash
cargo run --release --features cuda -p crane-examples --bin sam_cli -- \
  <IMAGE> --prompt "a red car"                    # threshold defaults to 0.3
```

For the debug build, use `--features cuda` if you have an NVIDIA GPU (default
build is CPU; CPU works but is slow at 1008×1008 with the full ViT).

Examples:

```bash
# GPU, f16 (the default on CUDA)
./target/release/sam_cli photo.jpg --prompt "a person" --device cuda

# Local checkpoint dir or a single .safetensors (tokenizer is taken from the sibling tokenizer.json)
./target/release/sam_cli photo.jpg --prompt "a red car" \
  --model-path checkpoints/sam3 --output masks.png

# Anything below --threshold is dropped from the output
./target/release/sam_cli photo.jpg --prompt "a coffee cup" --threshold 0.5
```

Output:

```
SAM 3 segmentation of photo.jpg for "a person" on image 862x608 (0.9s)
  [0] score=0.955  bbox=(64,384)-(165,498)
  [1] score=0.930  bbox=(63,89)-(180,209)
visualization saved to photo_sam.png
```

The visualization overlays the masks (alpha-blended, per-instance color) and
strokes the bounding boxes, saving to `<img-stem>_sam.png` by default
(`--output` to override). Prompts are free-text — any concept works. A pure-visual
query ("find more things like this") is supported in the SDK via
`segment_with_features(...)`.

## Crane SDK

`cargo run -p crane-examples` builds `sam_cli` (binary); the same logic is
available to your own code through the Crane SDK:

```rust
use crane::common::config::{CommonConfig, DataType, DeviceConfig};
use crane::llm::LlmModelType;
use crane::vision::PerceptionClient;

fn main() -> crane::common::CraneResult<()> {
    // CPU default; on a GPU set DeviceConfig::Cuda(0) and DataType::F16.
    let config = CommonConfig {
        model_path: "checkpoints/sam3".to_string(), // dir or .safetensors file
        model_type: LlmModelType::Vision,
        device: DeviceConfig::Cpu,
        dtype: DataType::F32,
        max_memory: None,
    };
    let client = PerceptionClient::sam3(config)?;

    // segment_file(): loads the image, encodes it once and segments with the prompt
    let instances = client.segment_file("photo.jpg", "a person", 0.3)?;
    for inst in &instances {
        let [x0, y0, x1, y1] = inst.bbox;
        println!("score={:.3} bbox=({x0:.0},{y0:.0})-({x1:.0},{y1:.0})", inst.score);
        // inst.mask.width x inst.mask.height, row-major, 0/1 (u8)
    }
    Ok(())
}
```

For reuse across prompts, encode once and score many:

```rust
// requires the `image` crate (already a dependency of crane) for direct access;
// `client.segment_file()` avoids it entirely:
let img = image::open("photo.jpg")?.to_rgb8();
let features = client.encode_image(&img)?;        // ViT + FPN, one pass
let people = client.segment_features(&features, "a person", 0.3)?;
let cars   = client.segment_features(&features, "a red car", 0.3)?;
```

The client also understands a missing `model_path`: it downloads through
ModelScope into the cache and loads from there
(`PerceptionClient::from_pretrained(&device, dtype)?` does the same with
explicit `Device`/`DType`).

## Exemplar boxes ("find more things like this")

Pure text prompts are the default; for a purely visual query, pass positive/
negative exemplar boxes to `segment_with_features` and use `"visual"` as the prompt:

```rust
let features = client.encode_image(&img)?;
let instances = client.segment_with_features(
    &features,
    "visual",
    &[([x0, y0, x1, y1], true)],  // pixel coords, positive exemplar
    0.3,
)?;
```

## Notes & limitations

- Only the image path is implemented: no video/tracking, no SAM-2-style point
  prompts. (Text prompts and exemplar boxes both work.)
- Default threshold is 0.3; scores are `sigmoid(logit) * sigmoid(presence)`.
- One prompt = one pass over the 72×72 encoder output; the whole thing is
  single-shot, no iterative refinement loop.
- Weights are plain f32 in the checkpoint and load as F32 on CPU / F16 on GPU
  (F32 on CUDA is also fine, ~2× memory).
