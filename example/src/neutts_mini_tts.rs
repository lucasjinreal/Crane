//! NeuTTS Mini 1 TTS — pure Rust/Candle port (no PyTorch, no llama.cpp).
//!
//! Loads `checkpoints/neutts-mini-1` (backbone + decoder GGUF, q8_0) and
//! synthesizes 24 kHz mono WAV, on CPU or GPU.
//!
//! ```bash
//! # English (stock voice "amelia"), fixed seed:
//! cargo run -p crane-examples --release --bin neutts_mini_tts -- \
//!     -m checkpoints/neutts-mini-1 -l en -v amelia -s 42 \
//!     -t "The quick brown fox jumps over the lazy dog." -o /tmp/en.wav
//!
//! # Chinese (zh_g2p front-end) and Japanese (character-level v1 front-end):
//! cargo run -p crane-examples --release --bin neutts_mini_tts -- \
//!     -m checkpoints/neutts-mini-1 -l zh -v mei -t "今天天气很好。" -o /tmp/zh.wav
//! cargo run -p crane-examples --release --bin neutts_mini_tts -- \
//!     -m checkpoints/neutts-mini-1 -l ja -v haruka -t "こんにちは。" -o /tmp/ja.wav
//!
//! # GPU (CUDA build) and streaming playback-style output:
//! cargo run -p crane-examples --release --features cuda --bin neutts_mini_tts -- \
//!     -m checkpoints/neutts-mini-1 --device cuda --stream -t "..." -o /tmp/out.wav
//! ```

use std::time::Instant;

use anyhow::Result;
use clap::Parser;
use crane_core::models::neutts_mini::NeuTtsMini;

#[derive(Parser, Debug)]
#[clap(about = "NeuTTS Mini 1 TTS (pure Rust)", version, author)]
struct Args {
    /// Model directory (contains neutts-backbone-q8_0.gguf + neutts-decoder-q8_0.gguf).
    #[clap(short, long, default_value = "checkpoints/neutts-mini-1")]
    model_path: String,

    /// Text to synthesize.
    #[clap(short, long)]
    text: String,

    /// Language: en, zh, ja, fr, de, es, pt, it, ko.
    #[clap(short, long, default_value = "en")]
    language: String,

    /// Stock voice name (see <model>/voices).
    #[clap(short, long, default_value = "amelia")]
    voice: String,

    /// Random seed (same seed + text + voice ⇒ same audio).
    #[clap(short, long, default_value_t = 42)]
    seed: u64,

    /// Output WAV path (default: data/audio/output/neutts_mini_<voice>_<lang>.wav).
    #[clap(short, long)]
    out: Option<String>,

    /// Device: auto, cpu, cuda, metal.
    #[clap(long, default_value = "auto")]
    device: String,

    /// Rayon worker threads for CPU inference. Default: min(available cores, 6).
    /// This model is tiny — its per-step ops are small, and rayon's per-op
    /// parallel coordination overhead makes a high thread count counterproductive
    /// (measured on a 28-thread host: all cores RTF 0.53, 3-6 threads RTF 0.17).
    /// An already-set RAYON_NUM_THREADS is respected when this is absent.
    #[clap(long)]
    threads: Option<usize>,

    /// Stream audio chunks to stdout as they're decoded (logs progress).
    #[clap(long)]
    stream: bool,

    /// Print word timings.
    #[clap(long)]
    words: bool,

    /// Only run the text front-end and print the normalized text (debug).
    #[clap(long)]
    norm_only: bool,
}

fn pick_device(kind: &str) -> Result<crane_core::candle_core::Device> {
    use crane_core::candle_core::Device;
    match kind {
        "cpu" => Ok(Device::Cpu),
        "cuda" => Ok(Device::new_cuda(0)?),
        "metal" => Ok(Device::new_metal(0)?),
        "auto" => {
            #[cfg(feature = "cuda")]
            {
                if let Ok(d) = Device::new_cuda(0) {
                    return Ok(d);
                }
            }
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            {
                if let Ok(d) = Device::new_metal(0) {
                    return Ok(d);
                }
            }
            Ok(Device::Cpu)
        }
        other => anyhow::bail!("unknown device '{other}' (cpu/cuda/metal/auto)"),
    }
}

/// Cap rayon's worker threads before the global pool initializes. See the
/// `--threads` flag doc for why a high thread count hurts this small model.
fn init_threads(override_threads: Option<usize>) {
    let n = match override_threads {
        Some(n) if n > 0 => n,
        _ => match std::env::var("RAYON_NUM_THREADS") {
            Ok(_) => return, // the user already chose; leave it alone
            Err(_) => {
                let cores = std::thread::available_parallelism()
                    .map(|c| c.get())
                    .unwrap_or(1);
                cores.min(12).max(1)
            }
        },
    };
    // Safe: called at the top of main, before any rayon worker thread exists.
    unsafe { std::env::set_var("RAYON_NUM_THREADS", n.to_string()) };
}

fn main() -> Result<()> {
    let args = Args::parse();
    init_threads(args.threads);
    let device = pick_device(&args.device)?;
    println!("Loading NeuTTS Mini 1 from {} on {device:?}", args.model_path);
    let t0 = Instant::now();
    let tts = NeuTtsMini::new(std::path::Path::new(&args.model_path), device)?;
    println!("loaded in {:.2?}", t0.elapsed());
    println!("languages: {}", tts.languages().join(", "));

    if args.norm_only {
        let norm = crane_core::models::neutts_mini::frontend::normalize(
            &args.text,
            &args.language,
            &tts.model_dir,
        )?;
        println!("{norm}");
        return Ok(());
    }

    let t0 = Instant::now();
    let speech = if args.stream {
        let mut chunks = 0usize;
        let mut samples = 0usize;
        let first = Instant::now();
        let mut first_ms = None;
        let speech = tts.speak_stream(
            &args.text,
            &args.language,
            &args.voice,
            args.seed,
            |audio| {
                chunks += 1;
                samples += audio.len();
                if first_ms.is_none() {
                    first_ms = Some(first.elapsed().as_secs_f64() * 1000.0);
                }
                if chunks % 8 == 0 {
                    eprint!("\rchunk {chunks}, {:.1}s audio", samples as f64 / 24000.0);
                }
                true
            },
        )?;
        eprintln!();
        if let Some(ms) = first_ms {
            println!("time to first audio: {ms:.0} ms");
        }
        speech
    } else {
        tts.speak(&args.text, &args.language, &args.voice, args.seed)?
    };
    let elapsed = t0.elapsed();

    let secs = speech.samples.len() as f64 / 24000.0;
    println!(
        "{:.2}s of audio in {:.2?} (RTF {:.3})",
        secs,
        elapsed,
        elapsed.as_secs_f64() / secs.max(1e-9)
    );
    println!(
        "frames: {}, cut: {} samples, eos: {}, violations: {:?}, gen {:.0}ms, decode {:.0}ms",
        speech.frames.len() / 96,
        speech.cut_samples,
        speech.eos,
        speech.violations,
        speech.gen_ms,
        speech.decode_ms
    );
    if args.words {
        for (i, (u, a, b)) in speech.units.iter().enumerate().take(64) {
            println!("  word {i}: {u:?} {a:.3}-{b:.3}s");
        }
    }

    let out = args.out.unwrap_or_else(|| {
        std::format!(
            "data/audio/output/neutts_mini_{}_{}.wav",
            args.voice, args.language
        )
    });
    if let Some(parent) = std::path::Path::new(&out).parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 24000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&out, spec)?;
    for &s in &speech.samples {
        writer.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16)?;
    }
    writer.finalize()?;
    println!("wrote {out}");
    Ok(())
}