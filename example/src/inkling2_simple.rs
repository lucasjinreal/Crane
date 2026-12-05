//! Greedy chat with an Inkling 2 Mini GGUF (`unsloth/Inkling-2-Mini-GGUF`),
//! optionally with the checkpoint's `DSpark` drafter for speculative decoding.
//!
//! Usage:
//!   cargo run --release --features sycl --bin `inkling2_simple` -- \
//!       /path/to/Inkling-2-Mini-UD-Q4_K_M.gguf "Write a Rust function that reverses a string."
//!
//! `DSPARK=/path/to/Inkling-2-Mini` (the HF checkpoint directory holding
//! `config.json` and `mtp.safetensors`) enables speculative decoding; the
//! output is the same greedy text, produced several tokens per step.
//! `REASONING_EFFORT` (`none`, `low`, `medium`, `high`, ...; default `none`)
//! sets the template's thinking effort. Thinking and answer are printed as
//! they are generated, with the protocol's special tokens left out.

// Throughput printouts cast token counts to f64; one linear demo `main`.
#![allow(clippy::cast_precision_loss, clippy::too_many_lines)]

use std::io::Write;
use std::time::Instant;

use anyhow::Result;
use crane_core::autotokenizer::AutoTokenizer;
use crane_core::models::Device;
use crane_core::models::inkling2::serving::Model;

fn main() -> Result<()> {
    crane_core::utils::sycl_env::ensure_sycl_runtime_env();
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or_else(|| anyhow::anyhow!("usage: inkling2_simple <model.gguf> [prompt]"))?;
    let prompt = args
        .next()
        .unwrap_or_else(|| "Write a Rust function that reverses a string.".to_string());
    let max_new_tokens: usize = std::env::var("MAX_NEW_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    let effort = std::env::var("REASONING_EFFORT").unwrap_or_else(|_| "none".to_string());
    let dspark = std::env::var("DSPARK").ok().filter(|d| !d.is_empty());

    #[cfg(feature = "sycl")]
    let device = Device::new_sycl(0)?;
    #[cfg(not(feature = "sycl"))]
    let device = Device::cuda_if_available(0)?;
    eprintln!("Device: {device:?}");

    let t = Instant::now();
    let mut model = Model::from_gguf_file(
        std::path::Path::new(&path),
        &device,
        dspark.as_deref().map(std::path::Path::new),
    )?;
    eprintln!(
        "Loaded in {:.1}s{}",
        t.elapsed().as_secs_f64(),
        if model.has_drafter() {
            " (DSpark drafter)"
        } else {
            ""
        }
    );
    // Compiles the kernels and, with the drafter, measures plain decode as
    // the speculation policy's baseline.
    let t = Instant::now();
    model.warmup();
    eprintln!("Warmed up in {:.1}s", t.elapsed().as_secs_f64());

    // The GGUF's own chat template (no generation prompt: the model opens
    // its message itself).
    let template = AutoTokenizer::from_pretrained(&path, None).map_err(anyhow::Error::msg)?;
    let messages = serde_json::json!([{ "role": "user", "content": prompt }]);
    let text = template
        .apply_chat_template_full(
            &messages,
            None::<&serde_json::Value>,
            true,
            None,
            Some(&effort),
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let ids = model
        .tokenizer
        .tokenizer
        .encode(text, false)
        .map_err(anyhow::Error::msg)?
        .get_ids()
        .to_vec();

    let t = Instant::now();
    let logits = model.forward_step(&ids, 0)?;
    let first = logits.squeeze(0)?.argmax(0)?.to_scalar::<u32>()?;
    let prefill = t.elapsed().as_secs_f64();
    eprintln!(
        "Prefill: {} tokens in {prefill:.2}s ({:.1} tok/s)",
        ids.len(),
        ids.len() as f64 / prefill
    );

    let eos = model.eos_token_ids().to_vec();
    let mut pos = ids.len();
    // Tokens produced but not fed yet (speculation re-feeds them).
    let mut pending = vec![first];
    let mut generated = 0usize;
    let t = Instant::now();
    'decode: while generated < max_new_tokens {
        // A greedy step: several verified tokens with the drafter, else one.
        let fresh = if let Some(step) = model.speculative_step(&pending, pos)? {
            pos += step.committed;
            step.tokens
        } else {
            let logits = model.forward_step(&pending, pos)?;
            pos += pending.len();
            vec![logits.squeeze(0)?.argmax(0)?.to_scalar::<u32>()?]
        };
        // Print the token(s) fed this step: the pending ones.
        for &tok in &pending {
            if eos.contains(&tok) || generated >= max_new_tokens {
                break 'decode;
            }
            if let Some(piece) = model.tokenizer.next_token(tok)? {
                print!("{piece}");
                std::io::stdout().flush()?;
            }
            generated += 1;
        }
        pending = fresh;
    }
    if let Some(rest) = model.tokenizer.decode_rest()? {
        print!("{rest}");
    }
    println!();
    let decode = t.elapsed().as_secs_f64();
    eprintln!(
        "Decode: {generated} tokens in {decode:.2}s ({:.2} tok/s)",
        generated as f64 / decode.max(1e-9)
    );
    let totals = model.spec_totals();
    if totals.rounds > 0 {
        eprintln!(
            "DSpark: {} rounds, {:.2} tokens/round, {} plain steps",
            totals.rounds,
            totals.tokens as f64 / totals.rounds as f64,
            totals.plain_steps
        );
    }
    Ok(())
}
