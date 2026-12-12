


<div align="center">

![Crane Banner](data/assets/banner.webp)

</div>

<div align="center">
<h1>Crane 🦩</h1>
</div>

> Crane focusing on accelerate LLM inference speed with the power of kernels in candle framework, while reducing development overhead, make it portable and fast run model on both CPU and GPU.



**Crane (🦩)** - **C**andle-based **R**ust **A**ccelerated **N**eural **E**ngine
A high-performance inference framework leveraging Rust's Candle for maximum speed on CPU/GPU.

> **🚀 Heavyweight release: Bonsai 2 Ternary 27B is now natively supported!**
> Crane loads the original Prism GGUF directly, automatically detects
> **PTQ1_0 / PQ2_0**, and runs it on **CPU or NVIDIA CUDA** through the modular
> `TernaryLinear` backend—without patching or forking Candle. Both `chat_cli`
> and the OpenAI-compatible `crane-serve` work with the same `.gguf` file.

**Supported Models**:

- [ ] more to come....
- [ ] Qwen3.5-VLA, Qwen3.5-GR00T, Pi0.5;
- [ ] Audio8-TTS;
- [x] PaddleOCR-v6;
- [x] **[Bonsai 2 Ternary 27B](https://modelscope.cn/models/prism-ml/Ternary-Bonsai-2-27B-gguf)** (native Prism PTQ1_0 + PQ2_0 GGUF, automatic detection, CPU/CUDA, `chat_cli` + `crane-serve`)
- [x] **Qwen3.8-Flash-Next** (`qwen4_exp`: 177B MoE with hyper-connections, n-gram PLE and QSA sparse attention; [GSQ-RCO Coder GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF) on a single 32 GB Intel Arc Pro B70 via SYCL)
- [x] **Qwen4-35B-A3B** (`qwen4_moe`, same architecture as Flash-Next; [unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), ~21 tok/s decode on an Arc Pro B70 via SYCL)
- [x] Qwen 3.6 / Qwen 3.8 (27B dense, text + vision, thinking control) — same architecture as Qwen 3.5, scaled up
- [x] Qwen 3.5 (0.8B; hybrid Gated Delta Net + softmax attention, CPU/CUDA/Metal) + Ornith-1.0-9B (agentic, tool calling)
- [x] Hunyuan Dense
- [x] Gemma 4 (text and vision; no audio)
- [x] Qwen3 VL (2B, 4B)
- [x] PaddleOCR VL 0.9B / 1.5
- [x] Qwen3 (0.6B ~ 30B+)
- [x] Qwen 2.5 (0.5B ~ 72B)
- [x] Moonshine ASR
- [x] Silero VAD
- [x] 🎙️ Qwen3-TTS (12Hz, 24kHz, 16-codebook RVQGAN + native Candle decoder, voice cloning)
- [x] 🎙️ [Voxtral-4B-TTS](https://arxiv.org/abs/2603.25551) (12.5Hz, 24kHz, autoregressive + flow-matching, 20 preset voices across 10 languages)
- [x] 🎙️ KugelAudio (Qwen2-7B backbone + diffusion head, VibeVoice fine-tune, voice cloning; CPU/CUDA/Metal, `--quant q4_0` in-situ quantization for low-VRAM/low-RAM)
- [x] 🎼 [MuScriptor](https://huggingface.co/MuScriptor) (small / medium / large — automatic music transcription, audio → multi-track MIDI)
- [x] 👁️ **SAM 3** (text-prompted instance segmentation, image path — `sam_cli` + `crane::vision::PerceptionClient`, plain candle, CPU/CUDA/Metal)
- [x] 👁️ **Depth Anything 3** (monocular depth + confidence, `DA3-BASE` / `DA3-LARGE` — `depth_cli` + `crane::vision::PerceptionClient::depth_anything3`, plain candle, CPU/CUDA/Metal)
- [ ] ~~🎙️ TTS: [Spark-TTS](https://github.com/SparkAudio/Spark-TTS) | [Orpheus-TTS](https://github.com/canopyai/Orpheus-TTS) (WIP)~~


submit your models make other users use it easier!


**You can run Qwen3-VL 2B with fast speed in local, 50x faster than native PyTorch on M1/M2/M3.**

**Key Advantages**:

- 🚀 **Blazing-Fast Inference**: Outperforms native PyTorch with Candle's optimized kernels
- 🦀 **Rust-Powered**: Eliminate C++ complexity while maintaining native performance
- 🍎 **Apple Silicon Optimized**: Achieve GPU acceleration via Metal on macOS devices
- 🤖 **Hardware Agnostic**: Unified codebase for CPU/CUDA/Metal execution
- 🌐 **OpenAI compatible API**: Supports OpenAI and SGLang interfaces


**Crane maybe the fastest (both speed and develop speed) framework you can use to build your AI applications!**

Crane using candle as the only dependencies, inference with **fastest** speed cross CPUs and GPUs, while your code can be compiled into binary same as llama.cpp does but much more clean and simpler.

**Most important!!!**
*Crane is not a low-level SDK, you can call AI abilities out-of-box with ease*.

We include:
- Basic LLM chat;
- VLM chat;
- OCR with VLM;
- VLA (on the way);
- TTS;
- ASR;
- VAD;
- .... (Any AI ability you want power with AI.)

![Qwen3.8 27B support runing local with 16GB mem!](data/assets/qwen3.8-27b.png)

![](data/aa.gif)

![GGUF support out-of-box](data/assets/crane-qwen3-5-2b.gif)


## 🔥 Updates

- **`2026.12.10`**: 👁️ **SAM 3 support** — text-prompted instance segmentation, out of the box. Crane now runs the image path of [`facebook/sam3`](https://modelscope.cn/models/facebook/sam3) (ViT + FPN, CLIP text encoder, fusion encoder, DETR decoder, mask head) on CPU, CUDA and Metal — plain candle, no custom kernels. Weights download through ModelScope (`model.safetensors` + `tokenizer.json` only, `.pt` weights are never fetched). `sam_cli` takes an image + prompt and writes a mask overlay PNG immediately; `crane::vision::PerceptionClient` is the SDK entry point. On an RTX 5070 Ti: 862×608 image, `"a person"` → 6 instances (score 0.92–0.955) in ~1 s. See [the SAM 3 section](#sam-3-text-prompted-instance-segmentation) below.
- **`2026.12.10`**: 👁️ **Depth Anything 3 support** — monocular depth + confidence, out of the box. Crane now runs the image path of [`depth-anything/DA3-BASE`](https://huggingface.co/depth-anything/DA3-BASE) and the [`DA3-LARGE-1.1`](https://modelscope.cn/models/depth-anything/DA3-LARGE-1.1) mirror (ViT + DualDPT head, cv2-faithful upper-bound preprocessing) on CPU, CUDA and Metal — plain candle, same operator chain as the `depth-anything.cpp` reference. `depth_cli` colorizes the depth map; `crane::vision::PerceptionClient::depth_anything3` is the SDK entry point, sharing one unified `PerceptionClient` with SAM 3. See [the Depth Anything 3 section](#depth-anything-3-monocular-depth--confidence) below.
- **`2026.10.17`**: 👁️ **MiniCPM-V 4.7 (1B) support** (plus opt-in **DSpark speculative decoding**, `--dspark`: 2.2x on BF16, up to 5x on code/math, see below) — safetensors *and* llama.cpp GGUF (`MiniCPM-V-4_7-1B-*.gguf` + `mmproj-model-f16.gguf`, no `config.json`/`tokenizer.json` needed). Reuses the 4.6 vision tower and the Qwen 3.5 hybrid decoder; new is **canvas M-RoPE** (images are laid on a 2D canvas, thumbnail stretched over the slice grid — position ids match HF `get_rope_index` exactly) and the **`4x`** visual-token mode (skips the mid-ViT window merger). On `test_chart.png`, greedy output matches HF-f32 token-for-token in f32 (16x), and HF-bf16 in 4x/bf16; GGUF Q8_0 + mmproj tracks HF for the full 64 tokens in 4x. Text decode on an RTX 3090 (pp512, tg64, 1B): **~120 t/s BF16**, **~200 t/s Q8_0 / Q4_K_M** at 2–3 GiB VRAM. 🍎 **Also on Metal:** fused kernels for every Gated Delta Net pass (decode, verification, prefill) plus the drafter's top-k and Markov chain take plain decode on an M3 Pro from ~28 to **~90 tok/s** (1B Q8_0), and `--dspark` reaches **1.6x on code and 3.1x on math** on F16 weights, with output identical to plain greedy decoding. See [the MiniCPM-V section](#minicpm-v-46--47-vision-language) below.
- **`2026.09.21`**: 🌳 **Heavyweight support for Bonsai 2 Ternary 27B!** Crane now loads Prism's PTQ1_0 (GGUF type 143) and PQ2_0 (type 142) files directly, auto-detects the ternary format, and routes only the affected weights through a modular `TernaryLinear` backend. Native CPU and CUDA kernels cover ternary matvec, normalized blockwise Hadamard transforms, and Qwen 3.5 GDN value-head regrouping; ordinary GGUF models continue through the existing Candle path. No Candle fork or dependency patch is required. The same GGUF works in `chat_cli` and the OpenAI/SGLang-compatible `crane-serve`.
- **`2026.09.15`**: 🍎 **KugelAudio Metal support verified + Q4_0 in-situ quantization for low-VRAM/low-RAM.** Metal was already wired up at the device-selection level; added Metal-specific regression tests (conv tokenizer encoder/decoder, decoder backbone, diffusion head, DPM-Solver++ scheduler) confirming no CUDA-only code paths anywhere in the port. New `--quant q4_0` (any `GgmlDType`, or `CRANE_ISQ`) in-situ-quantizes the ~7B-parameter Qwen2 decoder's Q/K/V/O and MLP projections as they load — `quantize_linear_onto` reads each tensor from a CPU-scoped `VarBuilder` and quantizes it directly onto the target device, so the transient bf16/f16 weight never occupies target-device (GPU/unified) memory, only the much smaller quantized buffer does. `embed_tokens`/`lm_head` (untied, ~1 GB each in F16) stay dense — candle's `QTensor::quantize` on their 152064-row shape was observed to spike memory disproportionately. Covered by 32 unit tests (CPU + Metal, synthetic weights) including a numeric quantized-vs-unquantized sanity check; **loading the real ~18.7GB checkpoint end-to-end has not been verified on a memory-constrained machine** — see `example/kugelaudio_simple.rs`'s doc comment.
- **`2026.08.16`**: 🧠 **Qwen 3.8 / Qwen 3.6 (27B) support + flexible thinking control.** Both declare `model_type: "qwen3_5"` and convert to GGUF as `qwen35`, so they are the Qwen 3.5 architecture scaled up (64 layers, 24 q / 4 KV heads, 48 GDN value heads, untied `lm_head`) and need **no new modeling code** — every difference is a config value. Thinking is now controllable per request via `chat_template_kwargs: {"enable_thinking": …, "reasoning_effort": "low|medium|xhigh"}` (or OpenAI's top-level `reasoning_effort`), and the `<think>` scratchpad is separated out of `content` into **`reasoning_content`**, streaming included. 🗜️ GGUF embedding tables now stay quantized and dequantize only the rows a forward pass gathers, instead of expanding all 248320 of them at load: **1772 MiB saved** on Qwen 3.8-27B Q4_K_M (peak 22007 → 20235 MiB), bit-exact on untied checkpoints (prefill logits cosine `1.000000000`). Qwen 3.8-27B Q4_K_M runs text-only on a single 24 GB RTX 3090.
- **`2026.08.15`**: 🎼 **MuScriptor support** — automatic music transcription, audio → multi-track Standard MIDI File. Decoder-only transformer with a mel-spectrogram prefix conditioner (small/medium/large, [MuScriptor org on HuggingFace](https://huggingface.co/MuScriptor)); transcribes audio of any length by chunking into 5 s windows with tie-prologue forcing across chunk boundaries so notes sustained across a boundary keep the right instrument. Greedy or sampled (temperature/top-k/top-p) decoding, plus `--dtype f16|bf16` and `--quant q4k|q8_0|…` in-situ quantization (conditioners always stay F32) — `large` goes **7.1 GB → 2.2 GB** peak VRAM at f16+q4k on an RTX 3090 (trades wall-clock for it; `--dtype f16` alone is smaller *and* a bit faster with none of that tradeoff). See [the MuScriptor section](#muscriptor-automatic-music-transcription) below.
- **`2026.08.06`**: 🗣️ **Kokoro-82M TTS support** — from-scratch Rust G2P + `candle-onnx` synthesis pipeline, currently English only, wired into `/v1/audio/speech` in crane-serve. Benchmarked against Moonshine-TTS's reference C++ implementation on the same Kokoro-82M ONNX model: **1.6-4.3x faster synthesis** across short/medium/long text.
- **`2026.08.02`**: ⏱️ Decode is dispatch-bound, not kernel-bound — and now isn't. New `CRANE_PROF=1` forward-pass profiler measures *submission* time against wall-clock time after a device sync, which `rocm-smi`'s busy counter cannot distinguish. It showed the CPU spending **21.8 ms of a 26.9 ms token** merely enqueueing ~2000 kernel launches. Collapsing `Qwen35RmsNorm` and the GDN gated norm into single fused `rms_norm` launches, rewriting the Q/K L2 norm as one (`x/√(Σx²+ε) ≡ rms_norm(x, 1/√K, ε/K)` — an identity, not an approximation), and hoisting `-exp(A_log)`/`dt_bias` to load time cut submission to **6.9 ms**; decode is now GPU-bound. On an RX 7800 XT with Qwen3.5-2B-Q8_0: decode **35.7 → 63.0 t/s** @ depth 0, **31.7 → 55.6** @ 2048, **28.8 → 49.2** @ 4096; prefill **2257 → 2726 t/s**. Gap to llama.cpp: 3.0× → ~1.7×.
- **`2026.08.01`**: 🔴 AMD ROCm kernels — Crane's own `kernels/cuda/*.cu` now run on AMD too (the ROCm build compiles them with `hipcc` on first use and caches the code object), so the fused GDN recurrence, GPU top-k sampling and `fused_silu_mul` are no longer CUDA-only. The causal Conv1D also became `kernel` shifted multiply-accumulates instead of one windowed reduction per timestep, which helps every backend. Qwen 3.5's GGUF loader also stops forcing F32 side tensors (embeddings, norms, attention scores) on ROCm — F16 like Metal. On an RX 7800 XT with Qwen3.5-2B-Q8_0: prefill **183 → ~1600 t/s**, decode @ depth 2048 **15.4 → 30.6 t/s**, and peak VRAM on a 3800-token prompt drops from 99% to 69% of 16 GB.
- **`2026.07.03`**: 🗜️ Qwen 3.5 quantization & memory — load community **GGUF** files directly (`--model-path model.gguf`, llama.cpp `qwen35` layout incl. the hybrid GDN blocks, arch auto-detected from the header, tokenizer + chat-template read from GGUF metadata so **no sibling files required**), or quantize a safetensors checkpoint at load time with **`--quant q4k|q8_0|…`** / `CRANE_ISQ` (in-situ quantization via candle `QMatMul`, no conversion step). New **`--dtype f16|bf16|f32`** flag; Qwen 3.5 now defaults to **F16 on Apple Metal**. 🖼️ **Qwen 3.5 vision** — multimodal checkpoints (`Qwen3_5ForConditionalGeneration`) work end-to-end via `--model-type qwen3_5_vl`: smart-resize + ViT + 2×2-spatial-merge + 3D MRoPE on the hybrid decoder, `/v1/chat/completions` accepts OpenAI-style `image_url` content parts (remote URL or `data:image/...;base64,...`). End-to-end example: `cargo run --release --features cuda --example qwen3_5_vl_chat`. Qwen3.5-0.8B on Apple Silicon: ~1.2 GB (Q4_0 GGUF) / ~2.0 GB (F16, new default) / ~3.7 GB (old F32 default).
- **`2026.06.30`**: 🚀 Qwen 3.5 / Ornith follow-up — K=128 register-resident CUDA recurrence kernel (~5× prefill, ~7.8× recurrence-only on RTX 3090), per-token int8 / int4 K/V cache backends (~2× / ~4× smaller via `CRANE_KV_QUANT`), and Ornith tool-calling support (HF-byte-identical chat template via `AutoTokenizer::apply_chat_template_with_tools`, end-to-end `ornith_tools` example).
- **`2026.06.29`**: 🌀 Qwen 3.5 support — hybrid Mamba/Transformer (Gated Delta Net + softmax attention), runs on CPU, NVIDIA CUDA, and Apple Metal. New `crane-core/src/ops/gdn/` module with a fused CUDA recurrence kernel for the linear-attention path.
- **`2026.05.04`**: Gemma 4 support added for text and vision models (audio is not supported);
- **`2026.02.23`**: 🎙️ Qwen3-TTS support added — full Talker + Code Predictor transformer in Candle, native speech-tokenizer decoder (ONNX fallback), voice cloning (Base model ICL), OpenAI `/v1/audio/speech` endpoint in crane-serve;
- **`2026.02.18`**: ⚡ Qwen3 & Hunyuan Dense inference optimization: pre-allocated KV cache, GQA 4D matmul, fused RoPE with cache pre-growth, GGUF quantization, batched decode, smart sampling fallback for large vocabularies;
- **`2026.01.30`**: PaddleOCR-VL-1.5 supported now! model: https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5/;
- **`2025.03.21`**: 🔥 Qwen2.5 a more transformers liked Rust interface were supported, you now use Crane just like in your python;
- **`2025.03.19`**: 🔥 project initialized;


## Quickly Start

Just a single command:

```
# clone this repo
git clone https://github.com/lucasjinreal/Crane

./install.sh

# start the server and into UI
./target/release/crane-serve --model-path checkpoints/Ternary-Bonsai-2-27B-gguf/Ternary-Bonsai-2-27B-PTQ1_0.gguf --ui
```

You will get a **extremly** clever AI portable!


## AI Abilities Use out-of-box

**1. OCR**

![](data/images/image.webp)


**2. ASR with Qwen3-ASR**

Multi-language support, extremly fast speed compare with pytorch and other framework:

![](data/assets/image.png)

Runs almost real-time on my old mac, just try it! serve any app.


**3. Qwen3.8 27B with 16GB mem only**

By simply run: 

```
./target/release/crane-serve --model-path checkpoints/Ternary-Bonsai-2-27B-gguf/Ternary-Bonsai-2-27B-PTQ1_0.gguf --ui
```

![Qwen3.8 27B support runing local with 16GB mem!](data/assets/qwen3.8-27b.png)



**4. SAM 3 text-prompted instance segmentation**

Pass an image + a concept and get boxes + masks (and a visualization PNG):

```bash
./target/release/sam_cli <IMAGE> --prompt "a person" --device cuda
```

<details><summary>full usage — CLI flag list and crane::vision::PerceptionClient SDK snippet</summary>

See [the SAM 3 section](#sam-3-text-prompted-instance-segmentation) below and
[data/docs/sam3.md](data/docs/sam3.md).
</details>


![](data/docs/assets/sam3-seg.png)


**5. Depth Anything 3 monocular depth**

Pass an image and get a dense metric depth map (+ confidence), with turbo colorized output:

```bash
./target/release/depth_cli <IMAGE> --device cuda
```

![Example depth result on the mountains scene](data/docs/assets/depth-mountain.png)
![Example depth result on the mountains scene](data/docs/assets/depth-street.png)

<details><summary>full usage — CLI flag list and crane::vision::PerceptionClient::depth_anything3 SDK snippet</summary>

See [the Depth Anything 3 section](#depth-anything-3-monocular-depth--confidence) below and
[data/docs/depthanything3.md](data/docs/depthanything3.md).
</details>


**2. more to come**




## 🧐 Why Choose Crane?

While traditional approaches face limitations:

- PyTorch's suboptimal inference performance
- llama.cpp's complex C++ codebase and model integration

Crane bridges the gap through:

1. **Candle Framework**: Combines Rust's efficiency with PyTorch-like ergonomics
2. **Cross-Platform Acceleration**: Metal GPU support achieves 3-5x speedup over CPU-only
3. **Simplified Deployment**: Add new models with <100 LOC in most cases

💡 **Pro Tip**: For macOS developers, Crane delivers comparable performance to llama.cpp with significantly lower maintenance overhead. You can use it out of box directly without any GGUF conversion or something like install llama.cpp etc.

Speed up your LLM inference speed on M series Apple Silicon devices to 6x with almost simillar code in your python (No quantization needed!):

```rust

use clap::Parser;
use crane_core::{
    Msg,
    autotokenizer::AutoTokenizer,
    chat::Role,
    generation::{GenerationConfig, based::ModelForCausalLM, streamer::TextStreamer},
    models::{DType, Device, qwen25::Model as Qwen25Model},
};

#[derive(Parser, Debug)]
#[clap(about, version, author)]
struct Args {
    #[clap(short('m'), long, default_value = "checkpoints/Qwen2.5-0.5B-Instruct")]
    model_path: String,
}

fn main() {
    crane_core::utils::utils::print_candle_build_info();

    let args = Args::parse();
    let dtype = DType::F16;
    let device = Device::Cpu;

    let tokenizer = AutoTokenizer::from_pretrained(&args.model_path, None).unwrap();
    let mut model = Qwen25Model::new(&args.model_path, &device, &dtype).unwrap();

    let gen_config = GenerationConfig {
        max_new_tokens: 235,
        temperature: Some(0.67),
        top_p: Some(1.0),
        repetition_penalty: 1.1,
        repeat_last_n: 1,
        do_sample: false,
        pad_token_id: tokenizer.get_token("<|end_of_text|>"),
        eos_token_id: tokenizer.get_token("<|im_end|>"),
        report_speed: true,
    };

    let chats = [
        Msg!(Role::User, "hello"),
        Msg!(Role::Assistant, "Hi, how are you?"),
        Msg!(Role::User, "I am OK, tell me some truth about Yoga."),
    ];
    let prompt = tokenizer.apply_chat_template(&chats, true).unwrap();
    println!("prompt templated: {:?}\n", prompt);

    let input_ids = model.prepare_inputs(&prompt).unwrap();
    let _ = model.warmup();

    let mut streamer = TextStreamer {
        tokenizer: tokenizer.clone(),
        buffer: String::new(),
    };
    let output_ids = model
        .generate(&input_ids, &gen_config, Some(&mut streamer))
        .map_err(|e| format!("Generation failed: {}", e))
        .unwrap();

    let res = tokenizer.decode(&output_ids, false).unwrap();
    println!("Output: {}", res);
}

```

Above is all the codes you need to run end2end chat in Qwen2.5 in pure Rust, nothing overhead compare with llama.cpp.

Then, your LLM inference is 6X faster on mac without Quantization! Enabling Quantization could be even faster!

For cli chat, run:

```
# download models of Qwen2.5
mkdir -p checkpoints/
huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct --local-dir checkpoints/Qwen2.5-0.5B-Instruct
cargo run --bin qwenchat --release
```



## 📖 Usage

To use `crane`, here are some notes:

- `crane-core`: All models comes into core, this is a lib;
- `crane`: All Apps (runnable AI pipelines, such as Qwen2-Chat, Spark-TTS, Qwen2.5-VL etc), you can build your apps inside it, each app is a binary for demonstration purpose;
- `crane-serve`: OpenAI & SGLang compatible API server with continuous batching, see [crane-serve/README.md](crane-serve/README.md) for full documentation;

1. Make sure latest Rust were installed;
2. Build (choose based on your hardware):

   ```bash
   # CPU
   cargo build --release

   # Metal GPU + Accelerate CPU math (macOS)
   cargo build --release --features "metal,accelerate"

   # CUDA (GPU)
   cargo build --release --features cuda
   ```

That's it!

#### AMD / ROCm (experimental)

ROCm/HIP support targets AMD Radeon GPUs (developed on an RX 7800 XT, gfx1101). It
depends on a **local candle fork** with a ROCm backend, wired in via `[patch.crates.io]`
in the root `Cargo.toml` — adjust those paths if your fork lives elsewhere.

```bash
export ROCM_PATH=/opt/rocm
export HIP_PATH=/opt/rocm
export LD_LIBRARY_PATH=$ROCM_PATH/lib:$LD_LIBRARY_PATH
cargo build --release --features rocm
```

Crane's own kernels (`crane-core/kernels/cuda/*.cu`) run on ROCm too: the CUDA build compiles
them to PTX at `cargo build` time, while the ROCm build hands the same sources to `hipcc`
on first use and caches the code object on disk. So the fused GDN recurrence, the GPU
top-k sampler and `fused_silu_mul` are all live on AMD. Cross-check the kernels against
the portable reference on your own device with:

```bash
cargo test -p crane-core --release --features rocm --test rocm_kernels
```

Current limitations:

- **Dense models are what has been exercised.** candle's ROCm backend has since gained
  the quantized MoE forward paths, but no MoE model has been run through Crane on ROCm,
  so treat it as untested rather than known-good.
- Decode is ~1.7× behind llama.cpp on the same weights, down from ~3×. The earlier
  reading of that gap — "the GPU stays ~93% busy, so what is left is kernel efficiency,
  not launch overhead in Crane" — was wrong: `rocm-smi`'s busy counter samples whether a
  kernel is *resident*, not whether the queue starves between thousands of
  microsecond-scale launches, so it reads high either way. Measuring submission time
  directly (`CRANE_PROF=1`) showed the CPU spent 21.8 ms of a 26.9 ms token just
  enqueueing work. Collapsing the norm op-chains into fused `rms_norm` launches and
  hoisting per-token-invariant gate constants to load time cut that to 6.9 ms, and decode
  is now GPU-bound (~45% of the token is submission). What remains really is
  quantized-matmul efficiency in candle's ROCm backend.
- Attention still materialises a `[batch, heads, chunk, context]` score matrix. Chunked
  prefill bounds the query dimension, so peak VRAM now grows *linearly* with context
  instead of quadratically, but a fused (flash-style) attention kernel is what would
  remove the score matrix altogether. Single-sequence only: the qwen3_5 backend runs
  `max_concurrent=1`, so nothing amortises across requests.
- When VRAM does run out, the failure often surfaces as `rocrand ... status 107` — that is
  a *launch* failure caused by the exhaustion, not an RNG problem. Serving a wide range of
  prompt lengths from one process makes exhaustion likelier, because the caching allocator
  retains a bucket set per shape it has seen.

#### AMD ROCm in Docker (Strix Halo / gfx1151)

`docker/rocm/Dockerfile` builds `crane-serve --features rocm` against AMD's ROCm 10
packages (builder: `kyuz0/amd-strix-halo-toolboxes:rocm-10.0`) and ships it on
`fedora-minimal:44`. The root `compose.yaml` has one service per GPU backend, each
behind a [profile](https://docs.docker.com/compose/how-tos/profiles/);
`crane-serve-rocm` (profile `rocm`) maps `/dev/kfd` and `/dev/dri`:

```bash
# MODEL is a model directory or single .gguf file under MODEL_DIR;
# CRANE_PORT sets the host port (default 8080).
COMPOSE_PROFILES=rocm MODEL_DIR=~/models MODEL=Qwen3-4B/Qwen3-4B-Q6_K.gguf \
    docker compose up -d --build
curl localhost:8080/v1/models
```

Put those variables in a `.env` file next to `compose.yaml` (git-ignored) and a plain
`docker compose up -d` does the same. `.env` values can reference your environment,
so no home directory is hard-coded:

```bash
# .env
COMPOSE_PROFILES=rocm
MODEL_DIR=${HOME}/.cache/huggingface/hub
MODEL=models--unsloth--Qwen3-4B-128K-GGUF/snapshots/<rev>/Qwen3-4B-128K-UD-Q6_K_XL.gguf
CRANE_PORT=8080
```

With no profile selected, nothing starts. To build only the image:
`docker build -f docker/rocm/Dockerfile -t localhost/crane-serve:rocm10 .` (the
context is the repo root).

**ROCm micro-benchmarks in Docker.** The Dockerfile's optional `bench` target builds
`gdn_bench` and `topk_bench` (see *Other toggles* below); compose runs them as
`crane-bench-rocm` under their own `rocm-bench` profile, so `docker compose up` with
`rocm` never starts them:

```bash
docker compose run --rm crane-bench-rocm                    # both, default args
docker compose run --rm crane-bench-rocm gdn_bench 16 512 128 128 100  # BH S K V iters
docker compose run --rm crane-bench-rocm topk_bench 248320 40 200      # N K iters
CRANE_TOPK_HOST=1 docker compose run --rm crane-bench-rocm topk_bench  # A/B: both arms host sort
```

`CRANE_PROF`, `CRANE_TOPK_HOST` and `CRANE_GDN_PORTABLE` are passed through to
`crane-serve-rocm` when set in the shell or `.env`. `gdn_bench` calls the fused kernel
directly, so `CRANE_GDN_PORTABLE` and `CRANE_PROF` do not change its numbers.

Notes:

- `group_add` uses numeric host GIDs (render=105, video=39 here); check yours with
  `getent group render video`. Do not set `HSA_OVERRIDE_GFX_VERSION` on gfx1151.
- The runtime image (~2.9 GB) carries `hipcc` and the ROCm LLVM toolchain, because
  kernels are compiled on first use. They are cached in `/var/cache/candle-rocm`
  (a named volume in the compose file), so only the first start pays that cost.
- `ROCBLAS_LAYER=4` in the compose file is rocBLAS profile logging. Drop it for
  quieter logs.
- Do not build with `-Z build-std=core`: it collides with the prebuilt `std` (E0152).
  `RUSTC_BOOTSTRAP=1` and `rust-src` are enough for `rocm-rs`'s nested amdgcn build.
- Works with podman too (`podman build …`, `podman compose …`). On SELinux hosts,
  keep `label=disable`.
- The compose file passes `--host [::]` so the server also listens on IPv6. With the
  default `0.0.0.0`, `http://localhost:…` fails under rootless podman (pasta forwards
  `::1` as IPv6) while `127.0.0.1` works.
- A Hugging Face cache works as `MODEL_DIR` (`MODEL_DIR=~/.cache/huggingface/hub
  MODEL=models--<org>--<repo>/snapshots/<rev>/<file>.gguf`). Mount the whole `hub/`
  directory: snapshot files are symlinks into `../../blobs`.
- More detail: [crane-serve/docs/gpu.md](crane-serve/docs/gpu.md).

#### Intel GPU / SYCL (proof-of-concept)

SYCL/oneAPI support targets Intel GPUs. candle 0.11 on crates.io has no `sycl`
feature, so `--features sycl` swaps `crane-core`'s candle dependency (see
`crane-core/src/candle_backend.rs`) for `candle-core-sycl`/`candle-nn-sycl`/
`candle-transformers-sycl` — workspace deps in the root `Cargo.toml` pointing at
the `sycle-support` branch of
[`Hahihula/candle`](https://github.com/Hahihula/candle): candle 0.11.0 plus an
**off-by-default** `sycl` feature (native rms_norm / softmax / rope / sigmoid
kernels, a quantized mat-vec, and a small `pub` launch surface). With `sycl` off
this build stays on stock candle, so CPU/CUDA/Metal/ROCm builds are unaffected.

Needs the Intel oneAPI toolchain (`icpx`, oneMKL) and the Level-Zero GPU runtime;
the `intel/oneapi-basekit` image bundles both, and `--device /dev/dri` exposes an
Intel GPU (`sycl-ls` should list a `level_zero:gpu` entry). `--features sycl`
selects `DeviceConfig::Sycl(0)` in the examples / `crane-serve` device ladder
(`Device::new_sycl`) and builds `crane-core/kernels/sycl/` into
`libcrane_gdn_sycl.so` — a **fused Gated Delta Net recurrence** kernel (the SYCL
counterpart of `kernels/cuda/gdn.cu`) plus a fused `SiLU(gate) * up`.

```bash
source /opt/intel/oneapi/setvars.sh          # skip inside the oneAPI container
cargo build --release --features sycl
cargo run  --release --features sycl -p crane-examples --bin chat_cli -- \
    -m /path/to/Qwen3.5-0.8B
```

Setup details, a containerised build/run/test recipe and the driver gotchas
(Level-Zero V2, Resizable BAR) are in [`docker/sycl/`](docker/sycl/).

Verified on an Intel Arc iGPU (Meteor Lake) and a discrete Arc Pro B70
(Battlemage): `Qwen3-0.6B`, `Qwen3.5-0.8B` and `Qwen3.8-27B` (GGUF Q4_K_M, ~11.5
tok/s decode) generate coherent text. The fused GDN kernel matches the portable
reference (`cos = 1.0`, `--test sycl_kernels`) and is ~15% faster at decode;
`CRANE_GDN_PORTABLE=1` forces the op-by-op path. It's a naive v0 (no
shared-memory staging), so there is headroom.

### OpenAI API Server

Start a server compatible with OpenAI SDK and SGLang client:

```bash
# Build
# CPU
cargo build -p crane-serve --release
# Metal GPU + Accelerate CPU math (macOS)
cargo build -p crane-serve --release --features "metal,accelerate"
# CUDA
cargo build -p crane-serve --release --features cuda
# AMD ROCm (experimental — see "AMD / ROCm" above for required env)
cargo build -p crane-serve --release --features rocm

# Start (auto-detect model type and device)
./target/release/crane --model-path /path/to/Qwen2.5-7B-Instruct

# Or run directly
cargo run -p crane-serve --release -- --model-path /path/to/model --port 8000
```

Then use it with any OpenAI-compatible client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
response = client.chat.completions.create(
    model="Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

Supported endpoints:

| Family | Endpoint | Description |
|--------|----------|-------------|
| OpenAI | `POST /v1/chat/completions` | Chat completions (streaming & non-streaming) |
| OpenAI | `POST /v1/completions` | Text completions |
| OpenAI | `POST /v1/audio/speech` | Text-to-speech (Qwen3-TTS) |
| OpenAI | `GET /v1/models` | List models |
| OpenAI | `POST /v1/tokenize` | Tokenize text |
| OpenAI | `POST /v1/detokenize` | Detokenize tokens |
| SGLang | `POST /generate` | Native text generation |
| SGLang | `GET /model_info` | Model metadata |
| SGLang | `GET /server_info` | Server stats |
| SGLang | `GET /health_generate` | Deep health check |
| Mgmt   | `GET /health` | Health check |
| Mgmt   | `GET /v1/stats` | Engine statistics |

✨ **Text-to-Speech (Qwen3-TTS)**: For TTS models, the server adds a `/v1/audio/speech` endpoint (OpenAI-compatible). Both **CustomVoice** (predefined speakers) and **Base** (voice cloning via reference audio) models are supported. `response_format` currently supports `wav` and `pcm` (other formats return `400`). See [crane-serve/README.md](crane-serve/README.md) for full TTS API documentation.

## Using with opencode

[opencode](https://opencode.ai/) can talk to crane-serve as a custom
OpenAI-compatible provider. See
[crane-serve/README.md#using-with-opencode](crane-serve/README.md#using-with-opencode)
for the config, including a ready-to-use Qwen3-Coder setup.

### TTS Examples

```bash
# CustomVoice — predefined speakers
cargo run --bin tts_custom_voice --release -- vendor/Qwen3-TTS-12Hz-0.6B-CustomVoice

# Voice Clone — clone speech from reference audio (Base model)
cargo run --bin tts_voice_clone --release -- vendor/Qwen3-TTS-12Hz-0.6B-Base

# Auto-detect model type
cargo run --bin tts_simple --release -- vendor/Qwen3-TTS-12Hz-0.6B-Base
```

All TTS examples save generated audio files to `data/audio/output`.

### TTS Audio Samples

- Base (voice clone): [vc1_base.wav](data/audio/output/vc1_base.wav), [vc2_base.wav](data/audio/output/vc2_base.wav)
- CustomVoice: [custom_voice_zh.wav](data/audio/output/custom_voice_zh.wav), [custom_voice_en.wav](data/audio/output/custom_voice_en.wav), [custom_voice_ja.wav](data/audio/output/custom_voice_ja.wav)

### Qwen 3.5 / Ornith (hybrid Gated Delta Net + softmax attention)

Qwen 3.5 is a hybrid architecture: most layers are Gated Delta Net linear
attention (recurrent, constant-size state per layer), every 4th layer is
softmax attention (cumulative K/V cache). On RTX 3090 with `Qwen3.5-0.8B`,
prefill argmax matches HuggingFace Transformers bit-exactly in f32/f16/bf16
(`token 283 " ="` on a 512-token prefill); decoding is coherent on CPU,
CUDA, and Metal.

**Run:**

```bash
cargo run --bin chat_simple --release   # auto-targets Qwen 3.5
# Point chat_simple.rs at your local Qwen3.5-0.8B or Ornith-1.0-9B path
```

**Tool calling (Ornith-1.0-9B):** Ornith is an agentic variant of the
Qwen3.5 architecture with a `# Tools` system block and a `<tool_call>…/tool`
turn protocol. `AutoTokenizer::apply_chat_template_with_tools` renders this
with byte-identical output to HuggingFace's tokenizer (Python-style
`tojson`, `raise_exception`, `serde_json` with `preserve_order`).
See `example/src/ornith_tools.rs` for an end-to-end agentic loop
(reason → tool_call → run tool → tool turn → answer):

```bash
cargo run -p crane-examples --bin ornith_tools --release --features cuda \
  -- --model-path /path/to/Ornith-1.0-9B
# or:  MODEL_PATH=/path/to/Ornith-1.0-9B cargo run --bin ornith_tools ...
```

### Qwen 3.6 / Qwen 3.8 (27B dense)

Both 27B checkpoints declare `model_type: "qwen3_5"` /
`architectures: ["Qwen3_5ForConditionalGeneration"]`, and their GGUF
conversions carry `general.architecture = "qwen35"` — they are the Qwen 3.5
architecture scaled up (64 layers, `hidden_size` 5120, 24 query / 4 KV heads,
48 GDN value heads, untied `lm_head`, ViT depth 27), so they run on the same
code path and are auto-detected. Qwen 3.6-27B and Qwen 3.8-27B have identical
text configs.

```bash
# GGUF (recommended): ~16 GB for Q4_K_M, fits a 24 GB card text-only
./target/release/crane-serve --text-only -m /path/to/Qwen3.8-27B-Q4_K_M.gguf

# or fetch one
./data/crane-model-download --model qwen3.8-27b-gguf --path ~/models --quant Q4_K_M
```

**Flexible thinking control.** These models reason by default, and their chat
template ends the prompt with an open `<think>` block. Crane splits the
scratchpad out of the answer into `reasoning_content` (streaming too), so
`content` holds only the reply:

```bash
# default: thinking on at 'xhigh' — the longest reasoning budget
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen3.8", "messages": [{"role": "user", "content": "What is 2+2?"}]}'
# → {"message": {"content": "4", "reasoning_content": "Two plus two is four."}}

# short thinking (much lower latency)
  -d '{..., "reasoning_effort": "low"}'

# thinking off entirely
  -d '{..., "chat_template_kwargs": {"enable_thinking": false}}'
```

`reasoning_effort` accepts `low`, `medium` and `xhigh` (default). Note that
`medium` is the neutral baseline and injects no instruction — only `low` and
`xhigh` add one.

**Memory.** GGUF is the better choice at this size, not just the convenient
one: Q4_K_M is 15.40 GiB and spends 4.14 GiB of that putting Q6_K on the
quantization-sensitive tensors (`ffn_down`, `output`), whereas `--quant q4k`
in-situ quantization lands at ~15.8 GiB with one dtype for everything and a
dense embedding table. The 248320-row embedding stays quantized on the GGUF
path and is gathered row-by-row (`CRANE_EMBED_DENSE=1` reverts to the old
dequantize-everything behaviour).

**K/V cache compression (CUDA):** the full-attention K/V cache dominates
memory at long context (the GDN layers carry a constant recurrent state).
Pick the representation per-model-load via `CRANE_KV_QUANT`:

| `CRANE_KV_QUANT` | Storage              | vs fp16 | Notes                                    |
|------------------|----------------------|--------:|------------------------------------------|
| unset (default)  | fp16 / bf16          |    1.0× | lossless                                 |
| `int8`           | per-token symmetric  |  ~0.56× | ~2× smaller, dequantized on read         |
| `int4`           | nibble-packed        |  ~0.31× | ~4× smaller; requires even `head_dim`    |

Measured at 4 K tokens, full-attention K+V across all layers of the
Qwen3.5-0.8B architecture (24 layers, full-attention every 4th). At
Ornith-9B's full 262K-token window, int4 is what lets a single agent
hold the whole window locally on a 24 GB GPU.

**Chunked prefill:** a single forward pass over the whole prompt makes the
full-attention layers materialize a `[batch, heads, S, S]` score matrix, so
peak VRAM grows with S². Prompts longer than `CRANE_PREFILL_CHUNK` (default
2048 tokens, the size crane-serve prefills in) are instead fed through the
existing K/V and GDN caches one chunk at a time, and attention walks each
chunk's queries in slices with a bounded score matrix, which makes the peak
linear in context length; shorter prompts and decode steps take exactly the
single-pass path. Measured on an RX 7800 XT (16 GB) with `Qwen3.5-2B-Q8_0`,
peak VRAM and prefill throughput:

| Prompt   | Single pass (`CRANE_PREFILL_CHUNK=0`) | Chunked (`CRANE_PREFILL_CHUNK=512`) |
|---------:|---------------------------------------|--------------------|
| 4 165    | 8.02 GiB · 2249 t/s                   | 6.95 GiB · 2257 t/s |
| 8 253    | 11.51 GiB · 2177 t/s                  | 8.91 GiB · 2212 t/s |
| 12 341   | 15.95 GiB (99.8%) · 1423 t/s          | 11.58 GiB · 2139 t/s |
| 16 429   | **out of memory**                     | completes · 1979 t/s |

**Other toggles:**

- `CRANE_PREFILL_CHUNK=0` — disable chunked prefill (single-pass), or set a
  different chunk size in tokens.
- `CRANE_GDN_PORTABLE=1` — force the op-by-op GDN recurrence path on CUDA
  or ROCm instead of the fused kernel (cross-check numerics).
- `CRANE_FULL_RECOMPUTE=1` — force the O(n²) reset-and-reprocess decode
  path (debugging cross-check for the incremental path).
- `CRANE_PROF=1` — profile the forward pass. Reports, every `CRANE_PROF_EVERY`
  (64) passes, the time spent *submitting* a pass versus its wall time after a
  device sync, plus a per-stage breakdown. When the two are close the pass is
  dispatch-bound and no kernel change will help; `rocm-smi`'s busy counter
  cannot distinguish the two cases. Output goes to stderr, no `RUST_LOG` needed.
- `CRANE_PROF_SYNC=1` — with `CRANE_PROF`, sync the device around every stage so
  the per-stage numbers become *GPU* time instead of submission time. It removes
  all CPU/GPU overlap, so read it as a breakdown of where the GPU time goes, not
  as throughput. Without it a stage that happens to block (a host round-trip, a
  kernel that waits) charges the whole drained queue to itself.
- `CRANE_PROF_DEVICE=1` (SYCL; also set `CANDLE_SYCL_PROFILE=1`) — with
  `CRANE_PROF`, per-stage *GPU* time from device timestamps, with no syncs:
  the pass runs as it normally would, so this is the accurate breakdown.
- `CRANE_QWEN4_SYCL_GRAPH=1` — replay Qwen4's single-token runs of GDN layers
  as recorded SYCL graphs (as `CRANE_QWEN4_CUDA_GRAPH=1` does on CUDA). Cuts
  host submission time, but costs a little throughput while decode is GPU-bound.
- `CRANE_TOPK_HOST=1` — force the host sort for top-k sampling on ROCm
  instead of the GPU kernel (A/B the kernel against the path it replaces).
- `cargo run -p crane-core --release --features cuda --bin gdn_bench`
  (or `--features rocm`) — micro-benchmark for the fused GDN recurrence in
  isolation.
- `cargo run -p crane-core --release --features rocm --bin topk_bench`
  (or `--features cuda`) — micro-benchmark for the GPU top-k kernel against
  the host sort, `[N] [K] [iters]`.

**Limitation:** the Qwen 3.5 backend caps `max_concurrent=1` — KV swap
and batched decode aren't implemented yet (hybrid layer types complicate
a generic GPU-batched implementation).

✨ **Multimodal & Vision support**: For models like PaddleOCR-VL, Gemma4-VL, and **Qwen 3.5-VL**, the endpoints accept OpenAI's structured `messages.[]content.[{type: "image_url", image_url: {url: "..."}}]` payload (remote URL or `data:image/...;base64,...` inline). For Qwen 3.5-VL: launch with `--model-type qwen3_5_vl`; for an end-to-end example that spawns the server and sends a sample image, run `cargo run --release --features cuda --example qwen3_5_vl_chat`. See [crane-serve/README.md](crane-serve/README.md) for full API documentation with request/response examples.

**Text-only switch for Qwen 3.5-VL / Ornith:** vision-capable checkpoints load
with vision by default (matching what the checkpoint declares in
`config.json`). For users who don't need it, the vision tower still costs
extra VRAM (~600M params, kept unquantized) — pass `--text-only` to opt out
and load the same checkpoint directory as a plain text model instead.
`Qwen3_5TextModel` only ever reads `language_model.*` tensors, so the vision
weights are never even loaded into memory; this path also unlocks `--quant`,
which is not available on the VLM load path.


### Qwen3.8-Flash-Next (`qwen4_exp`)

A preview of the Qwen4 architecture (`model_type: "qwen4_exp"`, GGUF
`general.architecture = "qwen4exp"`): Qwen 3.5-style GDN + softmax layers
with a 512-expert MoE, four hyper-connection residual streams, a per-layer
n-gram embedding (PLE) looked up from a ~320M-row hashed table, and QSA
sparse attention (a 2048-token budget of pooled key blocks). Crane runs the
[ISTA-DASLab GSQ-RCO Coder GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF)
(256 of 512 experts, IQ2_S / IQ3_XXS / IQ3_S / IQ4_NL / IQ4_XS / Q2_0) with
the 29.6 GB first shard on the GPU and the 28.8 GB n-gram table from the
second shard kept on the host.

```bash
# fetch both shards (58 GB)
./data/crane-model-download --model qwen3.8-flash-next-coder-gguf --path ~/models

# pass the first shard; the second is found next to it
./target/release/crane-serve -m /path/to/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf
cargo run --release --no-default-features --features sycl -p crane-examples \
  --bin qwen4_exp_simple -- /path/to/...-00001-of-00002.gguf "Reverse a string in Rust."
```

`CRANE_PLE_RAM=auto|1|0` controls the n-gram table: `auto` (default) copies
it into RAM when available memory covers it plus 4 GiB, otherwise it is
memory-mapped. Keep it in RAM (or the model on an SSD): every token reads 16
random rows, which on a spinning disk drops decode to ~1 tok/s. Prefill runs
in chunks of 1024 tokens by default (`CRANE_PREFILL_CHUNK`): the packed
experts cost mostly per chunk, but a chunk's temporaries must fit in the
~2.7 GiB the weights leave on a 32 GB card. On an Arc Pro B70 with the table
in RAM: ~15 tok/s decode on short prompts, ~10 tok/s at 4k context and ~4 tok/s
at 20k; prefill ~120–130 tok/s (a 20k-token prompt in under 3 minutes). Text only for now; the vision tower (`mmproj`) and the MTP
head are not loaded.

### Qwen4-35B-A3B (`qwen4_moe`)

The released Qwen4 is the same architecture as Flash-Next above
(transformers' `qwen4_moe` is an unchanged subclass of `qwen4_exp`, and its
GGUFs declare `general.architecture = "qwen4exp"`), scaled to 40 layers,
hidden 2048, 256 experts with 8 active and a ~160M-row n-gram table, so it
runs through the same code on every backend. Crane runs the
[unsloth GGUFs](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF): the first
shard holds the transformer weights, the second only the n-gram table
(IQ4_NL for the UD-Q4 quants, 11.5 GB, kept on the host).

```bash
# fetch both shards of UD-Q4_K_M (35 GB)
./data/crane-model-download --model qwen4-35b-a3b-gguf --path ~/models

# pass the first shard; the second is found next to it
./target/release/crane-serve -m /path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
cargo run --release --features sycl -p crane-examples \
  --bin qwen4_exp_simple -- /path/to/...-00001-of-00002.gguf "Reverse a string in Rust."
```

Thinking is on by default; `reasoning_effort` takes the template's own values
(`xhigh`, `high`, `low`, `off`) and `chat_template_kwargs: {"enable_thinking":
false}` turns it off. On an Arc Pro B70 (UD-Q4_K_M, table in RAM): load
~45–75 s, ~21 tok/s decode and ~24 tok/s prefill on short prompts. Text only;
the vision tower (`mmproj`) and the MTP layer are not loaded.

### MiniCPM-V 4.6 / 4.7 (vision-language)

MiniCPM-V pairs a NaViT SigLIP-style vision tower (mid-stack window merger +
hierarchical downsample merger) with Qwen 3.5's hybrid GDN/attention decoder.
4.7 (1B) adds canvas M-RoPE, a `4x` mode that keeps 4× more visual tokens for
fine detail (`16x` is the default), and an instruct-mode prompt that
pre-closes the think block (`enable_thinking=false`).

```bash
# download (safetensors, or a GGUF quant + the mmproj it needs)
./data/crane-model-download --model minicpm-v-4.7 --path ~/models
./data/crane-model-download --model minicpm-v-4.7-gguf --path ~/models --quant Q8_0

# serve — the checkpoint dir, or the GGUF (the mmproj*.gguf beside it is
# found automatically; pass --mmproj to point elsewhere)
crane-serve --model-path ~/models/vlm/MiniCPM-V-4.7-1B
crane-serve --model-path ~/models/vlm/MiniCPM-V-4.7-1B-gguf/MiniCPM-V-4_7-1B-Q8_0.gguf
```

Requests use OpenAI `image_url` parts (URL or `data:image/...;base64,…`);
at least one image is required on this route. A MiniCPM-V LLM GGUF is a plain
`qwen35` file — it is routed to the vision loader because a MiniCPM-V
`mmproj*.gguf` sits beside it (or force it with `--model-type minicpmv46`).
`mmproj-model-f16.gguf` serves both `16x` and `4x`; the `-4x` file only `4x`.

Tests: `cargo test -p crane-core --lib minicpm_v` (position-id and mmproj
name-mapping unit tests, no weights needed); HF parity via
`CRANE_MINICPM_V47_DIR=<dir> cargo test -p crane-core --features cuda --test minicpm_v47_hf_parity -- --ignored`
(GGUF variants: `CRANE_MINICPM_V47_GGUF` + `CRANE_MINICPM_V47_MMPROJ`).

**DSpark speculative decoding (opt-in, `--dspark`).** OpenBMB ships a small
drafter for 4.7 ([DSpark](https://arxiv.org/abs/2607.05147): a 5-layer block
drafter reading the target's hidden states, plus a Markov head that restores
dependency between neighbouring draft tokens). Crane drafts 15 tokens per
round, verifies them with the target in one pass, and accepts the matching
prefix — **greedy output is unchanged** (token-for-token identical to plain
decoding in f32; in bf16 the batched verification can flip a near-tie).

```bash
./data/crane-model-download --model minicpm-v-4.7-dspark --path ~/models        # or minicpm-v-4.7-dspark-gguf --quant Q8_0
crane-serve --model-path ~/models/vlm/MiniCPM-V-4.7-1B --dspark ~/models/vlm/MiniCPM-V-4.7-1B-DSpark
```

Speculation does not pay on every text, so `--dspark` carries an **adaptive
fallback**: it times a plain decode step once, compares the measured acceptance
(tokens per round) to the break-even `round cost / plain-step cost`, and while
speculation is losing it decodes plainly in stretches of 32–128 tokens, probing
again in between. Switching is priced in (a round trip costs ~1.5–2 rounds), so
noise near the break-even does not cause flapping, and the output is unchanged
either way (verified token-for-token in f32 with up to ~100 mode switches per
generation). `CRANE_DSPARK_ADAPTIVE=0` always speculates instead.

Text generation on an RTX 3090 (greedy, 256 tokens, 8 mixed prompts, tok/s end to end):

| weights | plain | `--dspark` | code / math / JSON prompts | prose prompts |
|---|---|---|---|---|
| BF16 safetensors | 115 | **~245** (2.1–2.2x) | 2.5–5.3x | 1.1–1.4x |
| GGUF Q8_0 | 188 | **~245** (1.3x) | 1.4–2.7x | 0.8–1.0x |
| GGUF Q4_K_M | 192 | **~277** (1.44x) | 1.2–3.1x | 0.85–1.0x |

A round costs ~10 ms (BF16) / ~11 ms (GGUF) to verify and ~3 ms to draft; a plain
quantized decode step is only ~5 ms (BF16: 8.5 ms), so on GGUF speculation pays
only above ~3 accepted tokens per round, which code and math reach (4–9) and
prose does not (~1.8). Without the fallback that prose ran at 0.4–0.7x; with it,
at about plain speed (short answers pay a few losing rounds before it switches).

Verification is fast because multi-token passes through the GDN layers run on
three fused CUDA kernels (`kernels/cuda/gdn_fused.cu`: conv+silu, Q/K/V prep with
gates and layout, gated norm), which replace ~45 small launches per layer.
Supported CUDA BF16 prefill now defaults to the native FLA chunk recurrence
and Transformers-compatible rounding, shared with Soma/XFuse05. Decode and
explicit serial verification retain the recurrent kernel. `CRANE_GDN_FLA=0`
restores the legacy arithmetic; `CRANE_GDN_FUSED=0` selects op-by-op preprocessing,
and `CRANE_GDN_PORTABLE=1` also forces portable recurrence.

For CUDA single-token decode, `CRANE_GDN_FUSED=1` enables fused convolution,
Q/K/V preparation and gated normalization for batch-one BF16 inputs with
128-wide heads and a four-tap convolution. In legacy mode (`CRANE_GDN_FLA=0`),
the convolution-only optimization also supports other head widths. This path is
opt-in, continues directly from the shared FLA prefill states, and preserves
current single-token rounding. Multi-token FLA arithmetic is unchanged.
F32 activations, as in GGUF models on CUDA, use F32 builds of the same three
kernels instead of the op-by-op path.

GPUs without BF16 kernels (pre-sm_80, e.g. V100) compute these models in F16.
The fused kernels have F16 builds and gate with either silu (Qwen 3.5) or
sigmoid (Qwen4-Exp); for F16 the fused single-token decode is on by default
(`CRANE_GDN_FUSED=0` turns it off) and matches the op-by-op path bit for bit.

Tests: `cargo test -p crane-core --features cuda --test gdn_fused --test topk_rows -- --ignored`
(legacy fused vs op chain, plus default FLA state/rollback/decode; use
`--test-threads=1` for environment-switching tests), `--test dspark_drafter_parity` (vs PyTorch), and
`--test minicpm_v47_dspark` (speculative == plain greedy).

**Metal (Apple Silicon).** Everything above also runs on Metal (`--features metal`;
F16 activations, BF16/F32 also supported). There every GDN pass (a decode step, a
verification block, a prefill chunk) goes through one fused path of five
dispatches (`kernels/metal/gdn_fused.metal`: conv+silu, Q/K/V prep with the
gates, the recurrence, gated norm), so a token gets the same GDN arithmetic
whether it is decoded alone or inside a verification block. The serial
recurrence kernel beats the chunked formulation at every prompt length on Metal
(2.5–2.8x per layer from 64 to 4096 tokens), so prefill uses it too
(`CRANE_GDN_CHUNKED=1` opts back in). The drafter's batched top-k and Markov
chain have Metal kernels as well (`kernels/metal/{topk,dspark}.metal`).

Text generation on an M3 Pro (18 GB), 1B, greedy, 128 tokens, the three
`minicpm_v47_dspark` prompts, tok/s end to end:

| weights | plain | `--dspark` prose | code | math |
|---|---|---|---|---|
| GGUF Q8_0 | ~90 | 0.85x (adaptive) | 1.18x | 1.9–2.2x |
| F16 safetensors | ~50 | 1.0x | 1.57x | 3.15x |

Per GDN layer the fused path is 5.4x faster than the op chain on a decode step
and ~33x on a 16-token verification block. Prompt ids match HF exactly; in f32,
greedy output matches HF-f32 token-for-token (16x and 4x) and the speculative
stream equals plain decoding under constant mode switching; GGUF Q8_0 tracks
HF-f32 for the full 64 tokens in 4x. A verification block costs ~2.3x a decode
step here (candle's quantized matmul and the 248k-vocab `lm_head`), so on GGUF
speculation pays above ~3.4 accepted tokens per round.

Tests: `cargo test -p crane-core --features metal --test gdn_fused --test topk_rows -- --ignored --test-threads=1`
(fused vs the portable op chain, F16 and BF16), `--lib metal_markov_chain`
(Markov kernel vs op chain vs CPU), plus `minicpm_v47_dspark` and
`minicpm_v47_hf_parity` as above (they pick Metal when available; the DSpark
test also takes `CRANE_MINICPM_V47_GGUF` + `CRANE_MINICPM_V47_MMPROJ`).

**SYCL (Intel Arc).** Everything above also runs with `--features sycl` (F16
activations, F32 also supported). The drafter's batched top-k and Markov chain
have SYCL kernels (`kernels/sycl/{topk,dspark}.cpp`, ports of the Metal ones);
the host-side top-k they replace cost ~115 ms per round. Verification blocks
take the existing fused SYCL GDN kernel, launched twice around the speculative
checkpoint.

Text generation on an Arc Pro B70, 1B, greedy, 128 tokens, the three
`minicpm_v47_dspark` prompts, end to end:

| weights | plain | `--dspark` prose | code | math |
|---|---|---|---|---|
| F16 safetensors | ~46 tok/s | 1.34–1.41x | 2.3x | 4.3x |
| GGUF Q8_0 | ~50 tok/s | 0.73x | 1.15x | 1.36x |

On GGUF a 15-token verification block costs ~5x a decode step (candle-sycl's
quantized matmul for multi-token inputs), so speculation pays only on code and
math. Greedy output matches HF-f32 token-for-token in f32 (16x and 4x), the
speculative stream equals plain decoding under constant mode switching, and
GGUF Q8_0 passes the HF parity tests.

Tests: `cargo test -p crane-core --no-default-features --features sycl --test topk_rows -- --ignored`
(kernel vs host sort, ties included), `--lib sycl_markov_chain` (Markov kernel
vs op chain vs CPU), plus `minicpm_v47_dspark` and `minicpm_v47_hf_parity` as
above (they pick SYCL when available).

### MuScriptor (Automatic Music Transcription)

[MuScriptor](https://huggingface.co/MuScriptor) is a decoder-only
transformer that transcribes a music recording (any genre, multiple
simultaneous instruments) into a multi-track Standard MIDI File. Audio of
any length is supported — it's split into consecutive 5-second chunks, with
each chunk's still-sounding notes teacher-forced into the next chunk's
opening tokens (*tie-prologue forcing*) so a note straddling a chunk
boundary keeps the same instrument instead of the model re-guessing it.
Decoding is greedy by default, or sampled via `--use-sampling` /
`--temperature` / `--top-k` / `--top-p`. Runs on CPU, CUDA, and (architecturally
— no Apple hardware in this repo's CI to confirm on) Metal.

**Weights** are gated on HuggingFace (CC BY-NC 4.0, non-commercial) — accept
each variant's license on its model page first, then download with either
the bundled downloader or `huggingface-cli` directly:

```bash
# Any one variant — pick small/medium/large for your speed/quality/VRAM budget.
./data/crane-model-download --model muscriptor-small --path ~/models --token hf_...
# or, without the helper script:
huggingface-cli download MuScriptor/muscriptor-small --local-dir ~/models/muscriptor-small
```

| Variant  | Params | HF repo |
|----------|-------:|---------|
| `small`  | ≈100M  | [MuScriptor/muscriptor-small](https://huggingface.co/MuScriptor/muscriptor-small) |
| `medium` | ≈300M  | [MuScriptor/muscriptor-medium](https://huggingface.co/MuScriptor/muscriptor-medium) |
| `large`  | ≈1.3B  | [MuScriptor/muscriptor-large](https://huggingface.co/MuScriptor/muscriptor-large) |

**Run:**

```bash
cargo run -p crane-examples --release --features cuda --bin muscriptor_transcribe -- \
  --model-dir ~/models/amt/muscriptor-small \
  --transcribe audio.wav \
  --output out.mid
# --model-dir above matches crane-model-download's <path>/<kind>/<dirname>
# layout; point it at wherever you actually downloaded the weights instead
# (e.g. ~/models/muscriptor-small if you used huggingface-cli directly).
# --duration omitted transcribes to the end of the file; --instruments
# acoustic_piano,acoustic_guitar hard-masks decoding to only those groups.
```

**Example — [Toccata and Fugue in D minor, BWV 565 (J.S. Bach)](data/audio/toccata-amp-fugue-js-bach.mp3)**,
48 s, transcribed end-to-end with each published variant (no `--duration`,
default greedy decoding):

| Variant | Output MIDI | Time (RTX 3090) | Peak VRAM |
|---------|-------------|-----------------:|----------:|
| `small` | [muscriptor_toccata_small.mid](data/audio/output/muscriptor_toccata_small.mid) | ≈ 5 s | ≈ 1 GB |
| `large` | [muscriptor_toccata_large.mid](data/audio/output/muscriptor_toccata_large.mid) | ≈ 35-40 s | ≈ 7 GB |

Both MIDI files download as-is (GitHub doesn't render an inline MIDI
player) — open with any DAW, `fluidsynth`, or a browser-based player like
<https://signal.vercel.app>. VRAM figures are per-process peak (f32
throughout); times are wall-clock for the whole 48 s / 10-chunk piece on
CUDA. Small is comfortable on essentially any GPU (or CPU, just much
slower — see the module README's performance notes); large's ≈7 GB f32
peak is comfortable on a 12 GB card and should fit an 8 GB one too, though
with little headroom left for anything else sharing that GPU — and it
goes lower still with `--dtype`/`--quant` (below). VRAM does **not** grow
with input length — every 5 s chunk gets an independent, fixed-size KV
cache; only wall-clock time scales with the piece's length.

**Precision / quantization:** `--dtype f32|f16|bf16` (default `f32`) picks
the transformer's compute dtype (and therefore its KV cache size); `--quant
q4k|q8_0|…` additionally in-situ-quantizes its linear projections, same
GGML levels as Qwen 3.5's `--quant`. The mel/class conditioners always stay
F32 regardless (numerically required, and negligible weight either way).
Measured on `large`, same 48 s piece:

| Config | Peak VRAM | Time |
|--------|----------:|-----:|
| f32 (default) | ≈7.1 GB | ≈27 s |
| f16 | ≈3.9 GB | ≈24 s |
| f16 + `q4k` | ≈2.2 GB | ≈51 s |

`--quant` trades VRAM for time here, not just precision — the quantized
matmul's per-step dequantize/cast overhead outweighs its bandwidth savings
at this model's single-token decode steps, so it gets *slower*, not
faster. Reach for `--dtype f16` alone when you just want smaller-and-a-bit-
faster; add `--quant` only when VRAM is the hard constraint. See the module
README for why.

See [`crane-core/src/models/muscriptor/README.md`](crane-core/src/models/muscriptor/README.md)
for the architecture, tokenizer, and conditioning details, and what's
still not implemented (classifier-free guidance, beam search, dedicated
int8/int4 KV-cache quantization).

### SAM 3 (text-prompted instance segmentation)

[SAM 3](https://huggingface.co/facebook/sam3) (Segment Anything with Concepts) finds
and segments **every instance of a concept** in an image — e.g. *"a person"*,
*"a red car"* — and returns per-instance boxes and binary masks. Crane runs the
**image path** on CPU, CUDA and Metal (plain candle, no custom kernels): ViT + FPN
backbone (24² windows + 4 global layers, axial 2-D RoPE), CLIP text encoder, fusion
encoder, DETR decoder, mask head.

**Weights** (`facebook/sam3`, `model.safetensors` + `tokenizer.json`, ≈3.4 GB) download
through **ModelScope** — the `.pt` weights in the repo are never fetched:

```bash
# needs the modelscope CLI:  pip install modelscope
modelscope download facebook/sam3 --local_dir checkpoints/sam3 model.safetensors tokenizer.json
```

**Run:**

```bash
# CLI (release build)
cargo run --release --features cuda -p crane-examples --bin sam_cli -- \
  <IMAGE> --prompt "a person" --device cuda

# or via a local checkpoint (default: checkpoints/sam3 if present, else a ModelScope download)
./target/release/sam_cli photo.jpg --prompt "a red car" --model-path checkpoints/sam3
```

```
SAM 3 segmentation of photo.jpg for "a person" on image 862x608 (0.9s)
  [0] score=0.955  bbox=(64,384)-(165,498)
  [1] score=0.930  bbox=(63,89)-(180,209)
visualization saved to photo_sam.png
```

The CLI saves a mask overlay next to the input image (per-instance colors, 2px
boxes, `--output` to override). **Crane SDK** (`crane::vision::PerceptionClient`):

```rust
use crane::common::config::{CommonConfig, DataType, DeviceConfig};
use crane::llm::LlmModelType;
use crane::vision::PerceptionClient;

let config = CommonConfig {
    model_path: "checkpoints/sam3".to_string(), // dir or .safetensors file
    model_type: LlmModelType::Vision,
    device: DeviceConfig::Cpu,                  // DeviceConfig::Cuda(0) on GPU
    dtype: DataType::F32,                        // DataType::F16 on GPU
    max_memory: None,
};
let client = PerceptionClient::sam3(config)?;
let instances = client.segment_file("photo.jpg", "a person", 0.3)?;
for inst in &instances { println!("{:.3}  {:?}", inst.score, inst.bbox); }
```

See [`data/docs/sam3.md`](data/docs/sam3.md) for the full CLI/SDK quick start,
exemplar boxes ("find more things like this") and the download layout. Only the
image path is implemented — no video tracking.

### Depth Anything 3 (monocular depth + confidence)

[Depth Anything 3](https://huggingface.co/depth-anything/DA3-BASE) predicts a
dense **metric depth map** and per-pixel **confidence** from a single image — the
monocular image path runs on CPU, CUDA and Metal (plain candle, no custom kernels).
The backbone is a DINOv2-style ViT (RoPE, qk-norm, layer-scale, 24² windows + global
layers) and the decoder is the DualDPT head; preprocessing is the cv2-faithful
"upper_bound_resize" policy, matching the reference implementation operator for operator.

**Weights** (`depth-anything/DA3-BASE`, `model.safetensors` + `config.json`, ≈0.5 GB)
download via hf-hub through `from_pretrained` (or the CLI default), or via ModelScope:

```bash
# DA3-LARGE-1.1 (mirror on ModelScope)
modelscope download depth-anything/DA3-LARGE-1.1 --local_dir checkpoints/depth-anything3
```

**Run:**

```bash
cargo run --release --features cuda -p crane-examples --bin depth_cli -- \
  <IMAGE> --device cuda

# or via a local checkpoint (default: checkpoints/depth-anything3 if present, else a downloads)
./target/release/depth_cli photo.jpg --model-path checkpoints/depth-anything3
```

```
Depth of photo.jpg (640x426 -> 504x336): 1.04s
  depth: min=0.448  max=3.241  (m)
  confidence: mean=1.940
side-by-side (original | depth) saved to photo_depth.png
```

**Example — mountain road** ([data/images/mountains.jpg](data/images/mountains.jpg), 1024×680):

![Side-by-side: original mountains road | turbo-colorized DA3-LARGE-1.1 depth map](data/docs/assets/depth-mountain.png)

The capture above was run with `depth_cli data/images/mountains.jpg --device cuda --dtype f16` — the CLI renders the original (left) and the turbo-colorized depth map (right) side by side, upscaled to the same size so the two align. Foreground cliffs and rock faces come out near (dark blue, bottom right), the mid-ground road and ridgeline mid-ground ( cyan/yellow), and the fog-covered peaks/clouds far (light pink/orange). The heavily fogged scene compresses depth ranges, which is exactly what the model shows — actual stats from the run: min 0.765 m / max 10.080 m over 504×336.

**Example — coffee shop** ([data/images/street.jpg](data/images/street.jpg), 1024×680):

![Side-by-side: street coffee scene | turbo-colorized DA3-LARGE-1.1 depth map](data/docs/assets/depth-street.png)

The coffee cup and table come out near (deep blue) and the blurred background far
(yellow-orange) — the per-pixel confidence mean was 8.856.

The CLI writes a side-by-side image (original left, turbo-colorized depth right, both at the original size) to `<img-stem>_depth.png` (`--output` to override), computed at the processed resolution (longest side = 504, rounded to a multiple of 14). **Crane SDK** (`crane::vision::PerceptionClient`, same unified
client as SAM 3):

```rust
use crane::common::config::{CommonConfig, DataType, DeviceConfig};
use crane::llm::LlmModelType;
use crane::vision::PerceptionClient;

let config = CommonConfig {
    model_path: "checkpoints/depth-anything3".to_string(), // dir or .safetensors file
    model_type: LlmModelType::Vision,
    device: DeviceConfig::Cpu,                  // DeviceConfig::Cuda(0) on GPU
    dtype: DataType::F32,                        // DataType::F16 on GPU
    max_memory: None,
};
let client = PerceptionClient::depth_anything3(config)?;
let out = client.depth_file("photo.jpg")?;
println!("depth {:.3} .. {:.3} m ({}x{})",
    out.depth.iter().cloned().fold(f32::MAX, f32::min),
    out.depth.iter().cloned().fold(f32::MIN, f32::max),
    out.out_w, out.out_h);
```

See [`data/docs/depthanything3.md`](data/docs/depthanything3.md) for the full CLI/SDK
quick start and the geometry/rescaling notes. The CAM/pose, 3D-Gaussian and sky heads
are intentionally not implemented.

Now you can run LLM extremly fast (about 6x faster than vanilla transformers on M1)!

## 📁 Project Structure

```
Crane/
├── crane-core/          # Core library: model implementations, tokenizer, generation
│   ├── src/models/      # Model architectures (Qwen 2.5, Qwen 3, Qwen 3.5, Hunyuan, etc.)
│   └── src/ops/gdn/     # Gated Delta Net (Qwen 3.5 linear-attention path) + fused CUDA/ROCm kernel
├── crane/               # High-level SDK: Chat, Vision, Audio, Multimodal clients
├── crane-serve/         # OpenAI & SGLang compatible API server
│   └── src/
│       ├── engine/      # Continuous batching inference engine
│       ├── handlers/    # HTTP request handlers (OpenAI, SGLang, common)
│       ├── openai_api.rs # OpenAI request/response types
│       ├── sglang_api.rs # SGLang API types
│       └── main.rs      # CLI entry point & router
├── example/             # Example binaries (chat, ASR, vision, OCR, TTS, ornith_tools)
├── vendor/              # Vendored references (llama.cpp, sglang, vllm)
└── scripts/             # Utility scripts
```

## 🍺 Contribution

PR are welcomed right now! Since we need support a brand range of new models, but both Crane and HuggingFace's Candle is very limited model scope, so please join and help!

1. How to add a new model?

Generally speaking, you can reference to: `crane-core/src/models/siglip2.rs` for support new model, and all new added models should placed into `crane-core/src/models` and add `pub mod` in `crane-core/src/models/mod.rs` .

For me, the easiest way is to using Claude 3.7 to help write Rust conversion from pytorch code into Rust Candle code, and then manually fixing issues, once the float values of output are matched, the model can be ready to go.

2. How to support a new arch?

As all we know, a TTS model or any model based on LLM, it might consist of different modules, for example, in Spark-TTS, we will have a BiCodec Model before LLM, these module can be made into a separated module, and for Spark-TTS itself, we can gathering all module to inference it correctly.

One can reference to `crane-core/src/models/namo2.rs` for new arch add, which uses `Siglip2`, `mm_projector`, `Qwen2.5` to support a VL model.


## ⚡ Inference Optimizations

Crane implements production-grade inference optimizations for **Qwen3**,
**Hunyuan Dense**, and **Qwen 3.5 / Ornith**.

Sampling-related environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `CRANE_FORCE_GPU_TOPK` | `0` | Force GPU topk sampling even for large vocabularies |
| `CRANE_TOPP_FALLBACK_TOPK` | `64` | Top-k size when top_p is active and GPU path is used |
| `CRANE_TOPK_SAMPLE_ON_CPU` | `0` | Force CPU sampling after GPU topk |
| `CRANE_SAMPLE_TRACE` | `0` | Enable detailed sampling timing logs. These are emitted at `debug` level, so also set `RUST_LOG=debug` (or `RUST_LOG=crane_serve=debug`) or the trace lines won't reach the console |

`crane-serve` honors the standard `RUST_LOG` variable (via `tracing_subscriber::EnvFilter`) for all logging, e.g. `RUST_LOG=debug` or `RUST_LOG=crane_serve=trace,crane_core=debug`. Unset, it defaults to `info` — the same level as before `RUST_LOG` support was wired up.

Qwen 3.5 / Ornith environment variables (see the
[Qwen 3.5 / Ornith section](#qwen-35--ornith-hybrid-gated-delta-net--softmax-attention)
above for context):

| Variable | Default | Description |
|----------|---------|-------------|
| `CRANE_GDN_FLA` | enabled for CUDA BF16 | Native FLA chunk prefill and current Transformers rounding (the XFuse05/Soma path); `0` restores legacy arithmetic. Unsupported fused shapes/dtypes/devices keep existing implementations |
| `CRANE_GDN_PORTABLE` | unset | Force the portable op-by-op GDN path on CUDA/ROCm (skip fused preprocessing and recurrence) |
| `CRANE_KV_QUANT` | unset | K/V cache representation: `int8` (≈2× smaller) or `int4` (≈4× smaller); unset = fp |
| `CRANE_FULL_RECOMPUTE` | unset | Force the O(n²) reset-and-reprocess decode path (debugging cross-check) |
| `CRANE_GDN_VTILE` | unset | V-column tile size for the fused CUDA/ROCm GDN kernel (advanced tuning) |
| `CRANE_PREFILL_CHUNK` | `2048` | Prefill chunk size in tokens. Prompts longer than this are fed through the KV/GDN caches in chunks, so peak VRAM grows linearly with context instead of quadratically. `0` disables chunking (single-pass prefill) |
| `CRANE_PROF` | unset | Profile the forward pass: submission time vs. wall time after a device sync, with a per-stage breakdown. Separates dispatch-bound from GPU-bound. Prints to stderr |
| `CRANE_PROF_EVERY` | `64` | Passes per `CRANE_PROF` summary line |
| `CRANE_PROF_SYNC` | unset | With `CRANE_PROF`, sync around every stage so stage times are GPU time, not submission time (kills overlap — use to attribute, not to measure) |
| `CRANE_PROF_DEVICE` | unset | SYCL, with `CRANE_PROF` and `CANDLE_SYCL_PROFILE=1`: stage times from device timestamps, without syncs (accurate GPU-time breakdown) |
| `CRANE_QWEN4_SYCL_GRAPH` | unset | `1` replays Qwen4's single-token GDN layer runs as SYCL graphs |
| `CRANE_MOE_DECODE_FUSED` | enabled | SYCL: one decode token's `MoE` layer (router + routing, routed and shared experts, combine) in three kernels; `0` restores the op chain |
| `CRANE_GDN_DECODE_ROWS` | unset | SYCL: `1` runs one decode token's GDN step (K = V = 128) on the older row-major kernel instead of the column-major one, for A/B |

## ⚡️ Speed

Here are some speedup compare between **Crane** can other framework.

f32:

| Model/Platform | mac M1 metal | mac M1 cpu | mac M4 metal | v100 GPU | pytorch |
| -------------- | ------------- | ---------- | ------------ | -------- | ------- |
| Qwen2.5-500M   | 17.5 t/s      | 14 t/s     | /            |          | 6.9 t/s |
| Qwen2.5-VL-3B  | /             | /          | /            |          |         |

f16:

| Model/Platform | mac M1 metal | mac M1 metal 16  | mac M4 metal 16 | pytorch |
| -------------- | ------------- | ---------------- | --------------- | ------- |
| Qwen2.5-500M   | 17.5 t/s      | **35 t/s** | /               | 6.9 t/s |
| Qwen2.5-VL-3B  | /             | /                | /               |         |

- *Crane* is blazing fast on macOS with metal, useful for you to run local models;
- int8 quantization still on the way, it's even faster!


## 📑 Citation

If you use Crane in your research or projects, please cite using BibTeX:

```bibtex
@misc{Crane,
  author       = {lucasjinreal},
  title        = {{Crane: Candle-based Rust Accelerated Neural Engine}},
  howpublished = {\url{https://github.com/lucasjinreal/Crane}},
  year         = {2025}
}
```
