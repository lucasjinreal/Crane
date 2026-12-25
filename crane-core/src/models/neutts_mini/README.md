# NeuTTS Mini 1 — Crane status

This is the Crane/Candle port of the `neutts-mini-1` engine in
`vendor/neutts/runtime/src/runtime/models/minitts/`. This README is the
engineering handoff for improving it.

Official source / docs: <https://github.com/neuphonic/neutts>
Runtime implementation: <https://github.com/neuphonic/neutts/tree/main/runtime>

Goal: close the speed gap to the official engine while preserving the
already-verified numerics / stream output.

## Current CPU state

Machine/settings: Intel(R) Core(TM) i7-14700KF, default 8 threads, 1.64 s
English clip, seed 42, voice `amelia`.

| Mode | Time (median-ish) | Wall time | RTF |
|---|---:|---:|---:|
| Official `neutts` (4 default threads) | **53–56 ms** | 1.64 s | 0.032–0.034 |
| Crane (default, 8 threads) | **~135–145 ms** | 1.64 s | 0.079–0.088 |
| Crane `CRANE_NEUTTS_CONV_PER_TAP=1` | **~126–133 ms** | 1.64 s | 0.077–0.081 |

Fox 3.00 s sentence:
- Official: **~112 ms** (RTF ~0.037)
- Crane: **~220 ms** (RTF ~0.074)

GPU RTX 5070 Ti, same clip: **~132 ms / RTF ~0.081**.

So the port is much faster than it was, but **not at official speed yet**.
Do not oversell the quality: low WAV diff vs reference can remain because
the port is numerically different by nature (q8_0, candle accumulation).

## Recent changes

- ggml-style decode executor (flat f32 workspace, bit-exact ops, raw KV cache).
- AVX-VNNI q8 panel quantization/gemm.
- Flat CPU attention and fast flat snake/conv for the decoder.
- Flat `gemm` paths for decoder/transformer when available.
- `CRANE_NEUTTS_CONV_PER_TAP=1`: conv done with per-tap f32 GEMM instead of
  `im2col + matmul`. **Not bit-identical**: only `3e-5` max difference in the
  WAV; keep off if you require bit-identical audio.
- CPU threads capped to 8 by default.

## Correctness

- 20/20 `neutts_mini` unit tests pass.
- The default mode is designed to be as close as possible to the
  pre-existing baseline; do not switch `CRANE_NEUTTS_CONV_PER_TAP=1`
  blindly if bit-identical audio is required.
- Compare audio by **same seed/text/voice** and with the same `seed`,
  not by waveform length alone. The stream / eos / violation lines and WAV
  length are important; rely on them.

## Known remaining gaps

This is the handoff. Do not merge optimizations without testing across
the full lattice (en, zh, ja, long fox-like clips).

1. **Final decoder batching.**
   The transformer is now amortized, but the SEANet is still dominated by
   long-row snake/up/residual/conv work. A flat `seanet` with proper
   batching/SIMD (and reusing buffers) can reduce the 0.47-0.51 s per
   3.0 s sentence.
2. **Conv / im2col trade-off.**
   `CONV_PER_TAP=1` helps but is not bit-identical. Either port the
   official per-tap idiom end-to-end carefully, or use a bit-exact
   im2col with SIMD-friendly layout, or branch as documented.
3. **Prefill scheduling.**
   Prefill for 126-row c-branch/stacked voice path is still expensive
   (~28-38 ms). Look at whether the workspace executor is doing the same
   panel path as decode/prefill, or at splitting or sharing more work.
4. **Parallel graph-independent work in the decode loop.**
   norm/rope/f16/gating are still row-parallel. Benchmarked in 8-thread
   mode `CRANE_NEUTTS_PROF=1`.
5. **GPU path.**
   GPU parity / f16 accumulation would need changes distinct from CPU.
6. **Golden audio regression.**
   Add a stable golden test from the same checkpoint/seed/text and
   compare `frames/stream/wAV` across CPU/GPU.
7. **Bench release across en, zh, ja, Korean, fox/long clips.**

## References

- Official NeuTTS Mini 1 repo: <https://github.com/neuphonic/neutts>
- Official runtime docs: <https://github.com/neuphonic/neutts/blob/main/runtime/README.md>
- Official C API docs: <https://github.com/neuphonic/neutts/blob/main/runtime/README.md#use-from-c>
- Ported reference sources (local): `vendor/neutts/runtime/src/runtime/models/minitts/` and `vendor/neutts/runtime/src/engine/neutts_mini.cpp`

## Suggested integration order

1. Add `CRANE_NEUTTS_CONV_PER_TAP` documentation and decide default
   (default ≈ bit-identical; `=1` for throughput).
2. Replace the remaining flat `sea_net` path with a bit-exact major
   upgrade; benchmark.
3. Tune `CRANE_NEUTTS_POOL_THREADS`, prefill executor, and threads for
   CPU; do not default to 12/16.
4. Re-verify on zh/ja/ko in addition to en.

## Running

`cargo run -p crane-examples --release --bin neutts_mini_tts -- \
    -m checkpoints/neutts-mini-1 -l en -v amelia -s 42 \
    -t "Hello from my own computer." -o /tmp/en.wav`

Defaults:
- CPU, 8 threads
- bit-identical/default baseline

Fast-ish:
`CRANE_NEUTTS_CONV_PER_TAP=1` (non-bit-identical, small ~3e-5 PCM difference)

---
