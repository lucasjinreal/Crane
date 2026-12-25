// SPDX-License-Identifier: MIT

//! NeuTTS Mini 1 ([Neuphonic](https://huggingface.co/neuphonic/neutts-mini-1))
//! in pure Rust/Candle.
//!
//! The model is a small multilingual TTS (nine languages, ~37 M speech-model
//! parameters + ~10.7 M decoder parameters) shipped as two GGUF files:
//!
//! * `neutts-backbone-q8_0.gguf` — a transformer with a *looped* layer
//!   schedule (`minitts.loop.*`) that generates a stream of discrete speech
//!   events (frame / unit-start / unit-end / pause / EOS) through a
//!   grammar-constrained exponential-race (Gumbel-max) sampler, with a
//!   FlowHead denoiser turning each frame's noise into a 96-d latent.
//! * `neutts-decoder-q8_0.gguf` — a streaming vocoder (`minidec`): a
//!   window-attention transformer at 2× frame rate feeding a SEANet
//!   transposed-conv upsampler (ratios 8/6/5/4) with snake activations,
//!   producing 1920 samples (80 ms) per frame at 24 kHz.
//!
//! This is a from-scratch port of the reference C++ engine in
//! `vendor/neutts/runtime/src/runtime/models/minitts/`. The generation loop,
//! grammar, sampler, front-ends and both networks are reproduced
//! operation-for-operation; against the reference engine (same seed, voice,
//! normalized text) the following are verified identical: the normalized
//! front-end output (zh is byte-identical), the prompt token ids, the RNG
//! draws (mt19937_64 Box-Muller eps / exponential q), the guide interpolation
//! `zg = zc + voice·(zc − zv)`, the grammar/MERGED step logic, the frame
//! budget formula, and the `y_of_x`/`latent_in` decoder feed.
//!
//! **Quantization & numeric gap.** Every q8_0 weight (backbone qkv/o/w1/w2,
//! the FlowHead ada/mlp/fada, the decoder input + transformer projections)
//! is kept packed and run through candle's `QMatMul`/`LinearLayer` — the same
//! path the other GGUF models use — not dequantized to f32. On CPU candle
//! quantizes the activation per row (`from_float`, identical to ggml's
//! `quantize_row_q8_0`) and runs an integer `vec_dot_q8_0_q8_0`; on CUDA it
//! dequantizes to f16 for tensor-core gemm. This is both faster (GPU RTF
//! ~0.11–0.13, CPU ~0.22–0.27) and numerically much closer to the reference
//! than the old f32-dequant path ever was.
//!
//! A residual gap remains: candle's block accumulation (fma) and the CUDA f16
//! gemm are not bit-identical to ggml's integer-dot-with-f32-accumulate, so
//! the sampled trajectory still diverges from the reference's (chaotic
//! sensitivity: the first gap draw already flips the START offset). The audio
//! is valid speech but paces slower than the reference (~2–3× on zh/ja), so
//! the text-adaptive frame cap is multiplied by 3 by default
//! (`CRANE_NEUTTS_FRAME_MULT`, hard 30 s cap unchanged) to let drifted
//! trajectories reach EOS instead of truncating mid-sentence. Closing the gap
//! for good means ggml-exact integer kernels with matching accumulation order
//! (and f32 accumulation on CUDA rather than f16 gemm).
//!
//! Not ported (deliberately, for this first usable version): Core ML / Neural
//! Engine paths, cross-call KV reuse and the CoreML prefill planner (speed
//! optimizations only), the per-language number/date normalisers, and the
//! Japanese MeCab + OpenJTalk front-end (see [`frontend`] — ja currently
//! segments per character, which the model reads but paces slowly).
//!
//! Verified on CPU and NVIDIA CUDA (RTX 5070 Ti): en/zh/ja all synthesize to
//! EOS with zero grammar violations; GPU RTF ≈ 0.2, CPU RTF ≈ 0.4. Streaming
//! (`speak_stream`) delivers first audio in ~60–180 ms.
//!
//! [`NeuTtsMini::new`] loads both GGUF files onto a [`Device`];
//! [`NeuTtsMini::speak`] / [`NeuTtsMini::speak_stream`] synthesize 24 kHz mono
//! PCM, the latter streaming audio chunks while generation continues.

pub mod backbone;
pub mod decoder;
pub mod flow;
pub mod frontend;
pub mod generate;
pub mod grammar;
pub mod mt19937;
#[cfg(feature = "cuda")]
mod cukern;
pub mod exec;
pub mod q8;
mod q8avx;
#[cfg(target_arch = "x86_64")]
pub mod q8pool;
pub mod q8panel;
#[cfg(target_arch = "x86_64")]
pub mod attn;
pub mod pool;
pub mod tokenizer;
pub mod voice;
pub mod zh_g2p;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use candle_core::Device;
use std::time::Instant;

pub use backbone::Backbone;
pub use decoder::{Decoder, State as DecoderState};
pub use generate::{GenResult, Generator};
pub use voice::Voice;

/// One synthesized request's output.
pub struct Speech {
    /// 24 kHz mono PCM in [-1, 1] (leading silence trimmed, as the reference
    /// engine does by default).
    pub samples: Vec<f32>,
    /// Generated latent frames (96-d each, row-major), pause stand-ins
    /// included — exactly what the decoder consumed.
    pub frames: Vec<f32>,
    /// The event stream (-1 = frame, else event class id).
    pub stream: Vec<i32>,
    /// (unit text, start_s, end_s) per spoken unit, relative to the trimmed audio.
    pub units: Vec<(String, f64, f64)>,
    /// Grammar violations found while parsing the stream (should be empty).
    pub violations: Vec<String>,
    /// Whether generation ended on EOS (vs. the frame cap).
    pub eos: bool,
    /// Samples trimmed off the front (leading silence).
    pub cut_samples: usize,
    /// Wall-clock time of the generation loop.
    pub gen_ms: f64,
    /// Wall-clock time of vocoder decoding.
    pub decode_ms: f64,
}

/// A stock voice: the `.mtv` encoding plus its transcript and language.
pub struct VoiceFile {
    pub voice: Voice,
    pub transcript: String,
    pub language: String,
}

/// The public entry point: a loaded NeuTTS Mini 1 engine.
pub struct NeuTtsMini {
    pub backbone: Arc<Backbone>,
    pub decoder: Arc<Decoder>,
    pub voices: HashMap<String, VoiceFile>,
    pub device: Device,
    pub model_dir: PathBuf,
}

impl NeuTtsMini {
    /// Load `neutts-backbone-q8_0.gguf` + `neutts-decoder-q8_0.gguf` from
    /// `dir`, onto `device`. Stock voices are discovered in `dir/voices`
    /// (with `voices.json`).
    pub fn new(dir: &Path, device: Device) -> Result<Self> {
        let bb = dir.join("neutts-backbone-q8_0.gguf");
        let dc = dir.join("neutts-decoder-q8_0.gguf");
        if !bb.exists() || !dc.exists() {
            bail!(
                "{}: expected neutts-backbone-q8_0.gguf + neutts-decoder-q8_0.gguf (NeuTTS Mini 1 download)",
                dir.display()
            );
        }
        let backbone = Arc::new(Backbone::from_gguf(&bb, &device)?);
        let decoder = Arc::new(Decoder::from_gguf(&dc, &device)?);
        let voices = load_voices(dir)?;
        Ok(Self {
            backbone,
            decoder,
            voices,
            device,
            model_dir: dir.to_path_buf(),
        })
    }

    /// Supported language codes (from the model metadata).
    pub fn languages(&self) -> &[String] {
        &self.backbone.languages
    }

    /// Stock voice names, sorted.
    pub fn voice_names(&self) -> Result<Vec<String>> {
        let mut v: Vec<String> = self.voices.keys().cloned().collect();
        v.sort();
        Ok(v)
    }

    /// Synthesize `text` with stock voice `voice`.
    pub fn speak(&self, text: &str, language: &str, voice: &str, seed: u64) -> Result<Speech> {
        let names = self.voice_names()?;
        let vf = self
            .voices
            .get(voice)
            .with_context(|| format!("unknown voice '{voice}' (have: {})", names.join(", ")))?;
        let transcript = self.normalize_transcript(&vf.transcript, &vf.language)?;
        self.speak_with(text, language, &vf.voice, &transcript, seed, None)
    }

    /// Like [`Self::speak`], but calls `on_audio` with each decoded chunk
    /// (24 kHz mono f32) as soon as it's available, while generation
    /// continues. Chunks start at frame 0 and grow 1, 2, 4, … 72 frames; the
    /// returned [`Speech::samples`] is the trimmed full audio (the streamed
    /// chunks include any leading silence).
    pub fn speak_stream(
        &self,
        text: &str,
        language: &str,
        voice: &str,
        seed: u64,
        mut on_audio: impl FnMut(&[f32]) -> bool,
    ) -> Result<Speech> {
        let vf = self
            .voices
            .get(voice)
            .with_context(|| format!("unknown voice '{voice}'"))?;
        let transcript = self.normalize_transcript(&vf.transcript, &vf.language)?;
        self.speak_with(text, language, &vf.voice, &transcript, seed, Some(&mut on_audio))
    }

    /// Synthesize with an explicit [`Voice`] + (already normalized)
    /// transcript, e.g. a custom `.mtv` loaded via [`Voice::from_mtv`].
    pub fn speak_voice(
        &self,
        text: &str,
        language: &str,
        voice: &Voice,
        voice_transcript: &str,
        seed: u64,
    ) -> Result<Speech> {
        self.speak_with(text, language, voice, voice_transcript, seed, None)
    }

    fn normalize_transcript(&self, transcript: &str, language: &str) -> Result<String> {
        if transcript.is_empty() {
            return Ok(String::new());
        }
        frontend::normalize(transcript, language, &self.model_dir)
    }

    fn speak_with(
        &self,
        text: &str,
        language: &str,
        voice: &Voice,
        voice_transcript: &str,
        seed: u64,
        mut on_audio: Option<&mut dyn FnMut(&[f32]) -> bool>,
    ) -> Result<Speech> {
        if self.backbone.lang_index(language) < 0 {
            bail!(
                "language '{language}' isn't one of the model's ({})",
                self.backbone.languages.join(", ")
            );
        }
        let norm = frontend::normalize(text, language, &self.model_dir)?;

        let mut generator = Generator::new(self.backbone.clone());
        let xdim = self.backbone.hp.xdim;
        let sr = self.decoder.sr as usize;
        let t_gen = Instant::now();

        // Streaming decoder drive (mirrors the reference Streamer's chunk
        // growth: first chunk 1 frame, then 2, 4, … up to 72).
        let mut dec_state: Option<DecoderState> = None;
        let mut decoded = 0usize;
        let mut next = 1usize;
        let mut streamed: Vec<f32> = Vec::new();

        let mut listener = |fr: &[f32], _st: &[i32]| -> bool {
            match on_audio.as_deref_mut() {
                None => true,
                Some(cb) => {
                    let n = fr.len() / xdim;
                    while n - decoded >= next {
                        let b = decoded + next;
                        let st =
                            dec_state.get_or_insert_with(|| self.decoder.reset_state().unwrap());
                        let audio = match self.decode_chunk(st, fr, decoded, b) {
                            Ok(a) => a,
                            Err(e) => {
                                eprintln!("neutts_mini: decode error: {e}");
                                return false;
                            }
                        };
                        streamed.extend_from_slice(&audio);
                        if !cb(&audio) {
                            return false;
                        }
                        decoded = b;
                        next = (2 * next).min(72);
                    }
                    true
                }
            }
        };

        let res = generator.run(&norm, language, voice, voice_transcript, seed, Some(&mut listener))?;
        let gen_ms = t_gen.elapsed().as_secs_f64() * 1e3;

        // Decode whatever wasn't streamed yet.
        let t_dec = Instant::now();
        let mut samples = streamed;
        let frames = res.frames.clone();
        let stream = res.stream.clone();
        let n = frames.len() / xdim;
        if n > decoded {
            let mut st = dec_state.get_or_insert_with(|| self.decoder.reset_state().unwrap());
            let audio = self.decode_chunk(&mut st, &frames, decoded, n)?;
            samples.extend_from_slice(&audio);
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1e3;

        // Trim leading silence, as the reference does by default.
        let first_start = generate::first_unit_start(&stream, res.max_frames);
        let cut = generate::lead_cut(true, first_start, samples.len(), sr);
        let units = res
            .units
            .iter()
            .map(|(u, a, b)| {
                (u.clone(), a - cut as f64 / sr as f64, b - cut as f64 / sr as f64)
            })
            .collect();

        Ok(Speech {
            samples: samples[cut..].to_vec(),
            frames,
            stream,
            units,
            violations: res.violations,
            eos: res.eos,
            cut_samples: cut,
            gen_ms,
            decode_ms,
        })
    }

    /// Decode frames `[from, to)` of `frames` (the full running latent
    /// buffer), advancing the streaming decoder state.
    fn decode_chunk(
        &self,
        st: &mut DecoderState,
        frames: &[f32],
        from: usize,
        to: usize,
    ) -> Result<Vec<f32>> {
        let xdim = self.backbone.hp.xdim;
        let prof = std::env::var_os("CRANE_NEUTTS_PROF").is_some();
        let t = Instant::now();
        let y = self.backbone.output_y(&frames[from * xdim..to * xdim], to - from)?;
        let t2 = t.elapsed().as_secs_f64() * 1e3;
        let inp = self.decoder.latent_in(&y, to - from)?;
        let t3 = t.elapsed().as_secs_f64() * 1e3;
        if prof {
            eprintln!("neutts_mini decoder: output_y {t2:.1} ms, latent_in {:.1} ms (n={})", t3 - t2, to - from);
        }
        self.decoder.decode_frames(st, &inp, to - from)
    }
}

fn load_voices(dir: &Path) -> Result<HashMap<String, VoiceFile>> {
    let vdir = dir.join("voices");
    let mut out = HashMap::new();
    if !vdir.is_dir() {
        return Ok(out);
    }
    let meta_path = vdir.join("voices.json");
    let meta: HashMap<String, serde_json::Value> = if meta_path.exists() {
        serde_json::from_str(&std::fs::read_to_string(&meta_path)?)?
    } else {
        Default::default()
    };
    let mut entries: Vec<_> = std::fs::read_dir(&vdir)?.collect();
    entries.sort_by_key(|e| e.as_ref().map(|d| d.path()).unwrap_or_default());
    for entry in entries {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) != Some("mtv") {
            continue;
        }
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        let voice =
            Voice::from_mtv(&path).with_context(|| format!("loading voice {}", path.display()))?;
        let (transcript, language) = match meta.get(&name) {
            Some(v) => (
                v.get("transcript").and_then(|t| t.as_str()).unwrap_or("").to_string(),
                v.get("language").and_then(|t| t.as_str()).unwrap_or("en").to_string(),
            ),
            None => (String::new(), "en".to_string()),
        };
        out.insert(
            name,
            VoiceFile {
                voice,
                transcript,
                language,
            },
        );
    }
    Ok(out)
}