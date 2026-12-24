// SPDX-License-Identifier: MIT

//! Inkling 2 attention on the released GGUF: every layer's tensors load under
//! the names and shapes the module expects, and a forward pass gives finite
//! output that does not depend on how the tokens are chunked.
//!
//! Run with `CRANE_INKLING_GGUF=/path/to/Inkling-2-Mini-UD-Q4_K_M.gguf`
//! (unsloth/Inkling-2-Mini-GGUF).

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::cast_possible_truncation
)]

use candle_core::{DType, Device, Result, Tensor};
use crane_core::candle_core::quantized::gguf_file::Value;
use crane_core::{candle_core, candle_nn};

use crane_core::models::inkling2::attention::{
    Attention, AttnCache, AttnDims, AttnInput, LogScale, RelPositions,
};
use crane_core::quantized::extended_gguf::read_content_lenient;
use crane_core::quantized::gguf_file::{Gguf, mmap_gguf_file};

fn key<'a>(md: &'a std::collections::HashMap<String, Value>, name: &str) -> &'a Value {
    md.get(&format!("inkling2_loop.{name}"))
        .unwrap_or_else(|| panic!("missing inkling2_loop.{name}"))
}

/// Any integer metadata value (the file mixes U32 and I32).
fn int(v: &Value) -> usize {
    match v {
        Value::U8(x) => usize::from(*x),
        Value::U16(x) => usize::from(*x),
        Value::U32(x) => usize::try_from(*x).expect("fits usize"),
        Value::U64(x) => usize::try_from(*x).expect("fits usize"),
        Value::I32(x) => usize::try_from(*x).expect("non-negative"),
        Value::I64(x) => usize::try_from(*x).expect("non-negative"),
        other => panic!("not an integer: {other:?}"),
    }
}

#[test]
#[ignore = "needs CRANE_INKLING_GGUF pointing to an Inkling 2 Mini GGUF"]
fn released_attention_layers_load_and_run() -> Result<()> {
    let path = std::env::var("CRANE_INKLING_GGUF").expect("set CRANE_INKLING_GGUF");
    let mmap = mmap_gguf_file(&path)?;
    let ct = read_content_lenient(mmap.as_ref())?;
    let dev = Device::Cpu;
    let mut gg = Gguf::new(ct, std::fs::File::open(&path)?, dev.clone(), DType::F32);

    let md = gg.metadata().clone();
    let u = |name: &str| -> Result<usize> { Ok(int(key(&md, name))) };
    let f = |name: &str| key(&md, name).to_f32().map(f64::from);
    let heads = key(&md, "attention.head_count").to_vec()?;
    let kv_heads = key(&md, "attention.head_count_kv").to_vec()?;
    let swa = key(&md, "attention.sliding_window_pattern").to_vec()?;
    let layers = u("block_count")?;
    assert_eq!(
        (heads.len(), kv_heads.len(), swa.len()),
        (layers, layers, layers)
    );
    let log_scale = Some(LogScale {
        floor: f64::from(u32::try_from(u("attention.log_scale_floor")?).expect("small floor")),
        alpha: f("attention.log_scale_alpha")?,
    });
    let window = u("attention.sliding_window")?;

    let hidden = u("embedding_length")?;
    // Deterministic, roughly unit-scale input.
    let x: Vec<f32> = (0..9 * hidden)
        .map(|i| ((i * 7919 % 1009) as f32 / 504.5 - 1.0) * 1.7)
        .collect();
    let x = Tensor::from_vec(x, (9, hidden), &dev)?;
    for layer in 0..layers {
        let sliding = swa[layer].to_bool()?;
        let dims = AttnDims {
            hidden,
            num_heads: int(&heads[layer]),
            num_kv_heads: int(&kv_heads[layer]),
            head_dim: u("attention.key_length")?,
            d_rel: u("attention.relative_length")?,
            rel_extent: if sliding {
                window
            } else {
                u("attention.relative_extent")?
            },
            window: sliding.then_some(window),
            qk_clip: f("attention.qk_clip")?,
            rel_clip: f("attention.relative_clip")?,
            rms_eps: f("attention.layer_norm_rms_epsilon")?,
        };
        let attn = Attention::load(&mut gg, layer, dims)?;

        let mut outs = Vec::new();
        for chunks in [&[9usize][..], &[4, 1, 4]] {
            let mut cache = AttnCache::default();
            let mut parts = Vec::new();
            for &n in chunks {
                let start = cache.end();
                let pos = RelPositions::new(&dims, log_scale, start, n, cache.base(), &dev)?;
                let xs = x.narrow(0, start, n)?;
                parts.push(attn.forward(AttnInput::Shared(&xs), &pos, &mut cache)?);
            }
            outs.push(Tensor::cat(&parts, 0)?.flatten_all()?.to_vec1::<f32>()?);
        }
        let (whole, chunked) = (&outs[0], &outs[1]);
        assert!(
            whole.iter().all(|v| v.is_finite()),
            "layer {layer}: non-finite output"
        );
        let scale = whole.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(scale > 0.0, "layer {layer}: all-zero output");
        let err = whole
            .iter()
            .zip(chunked)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        // Different chunk sizes take different matmul paths, and a rounding
        // difference can flip a Q8 activation step: not bit-exact.
        assert!(
            err <= 1e-3 * scale,
            "layer {layer}: chunked differs by {err} (scale {scale})"
        );
    }
    Ok(())
}

#[allow(clippy::unnecessary_wraps)] // fallible on GPU features
fn test_device() -> Result<Device> {
    #[cfg(feature = "sycl")]
    if candle_core::utils::sycl_is_available() {
        return Device::new_sycl(0);
    }
    #[cfg(feature = "cuda")]
    return Device::new_cuda(0);
    #[allow(unreachable_code)]
    Ok(Device::Cpu)
}

/// Prompt logprobs against the vLLM XPU plugin's
/// (`inkling2-reference/reference_logprobs.json`, bf16 safetensors): for every
/// prompt position, the logprob of the actual next token and whether both
/// agree on the top token.
///
/// The match is close, not exact: the GGUF stores the bf16 attention and
/// embeddings as `Q8_0`, and the reference runs bf16 activations. That noise
/// shows on unlikely tokens and near-ties (on the chat prompt Crane's own F16
/// and F32 runs differ by up to ~0.5 there), so the bar is the error on
/// plausible tokens (reference logprob above -5, below 0.1) and top-1
/// agreement (at least 90%).
///
/// Run with `CRANE_INKLING_GGUF` and `CRANE_INKLING_REF` (the JSON) set, on a
/// GPU feature (`sycl` or `cuda`).
#[test]
#[ignore = "needs CRANE_INKLING_GGUF and CRANE_INKLING_REF"]
fn prompt_logprobs_match_vllm_reference() -> Result<()> {
    use crane_core::models::inkling2::model::Inkling2TextModel;

    let path = std::env::var("CRANE_INKLING_GGUF").expect("set CRANE_INKLING_GGUF");
    let reference = std::env::var("CRANE_INKLING_REF").expect("set CRANE_INKLING_REF");
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(reference)?).expect("reference JSON");
    let dev = test_device()?;
    let t0 = std::time::Instant::now();
    let mut model = Inkling2TextModel::load_gguf(std::path::Path::new(&path), &dev)?;
    eprintln!("loaded on {dev:?} in {:.1}s", t0.elapsed().as_secs_f64());

    let only = std::env::var("CRANE_INKLING_CASES").ok();
    let mut failures = Vec::new();
    for (name, case) in reference["cases"].as_object().expect("cases") {
        if only
            .as_ref()
            .is_some_and(|o| !o.split(',').any(|c| c == name))
        {
            continue;
        }
        let ids: Vec<u32> = case["token_ids"]
            .as_array()
            .expect("token_ids")
            .iter()
            .map(|v| u32::try_from(v.as_u64().expect("id")).expect("u32 id"))
            .collect();
        model.reset();
        let t0 = std::time::Instant::now();
        // Rows of log-softmax, a chunk at a time: 512-token chunks for the
        // long case (its full logits would not fit at once); for short ones
        // half the prompt, then one token at a time as in generation.
        let chunks: Vec<usize> = if ids.len() > 64 {
            ids.chunks(512).map(<[u32]>::len).collect()
        } else {
            std::iter::once(ids.len() / 2)
                .chain(std::iter::repeat_n(1, ids.len() - ids.len() / 2))
                .collect()
        };
        let mut rows: Vec<Vec<f32>> = Vec::new();
        let mut at = 0;
        for n in chunks {
            let lp = candle_nn::ops::log_softmax(&model.forward_all(&ids[at..at + n])?, 1)?;
            rows.extend(lp.to_dtype(DType::F32)?.to_vec2::<f32>()?);
            at += n;
        }
        let secs = t0.elapsed().as_secs_f64();
        let ref_lp = case["prompt_logprobs"].as_array().expect("prompt_logprobs");
        let (mut sum, mut max, mut top_agree, mut n) = (0f64, 0f64, 0usize, 0usize);
        let (mut likely_sum, mut likely_n) = (0f64, 0usize);
        let mut worst = (0usize, 0f64, 0f64);
        for pos in 1..ids.len() {
            let want = ref_lp[pos].as_object().expect("position logprobs");
            let next = ids[pos];
            let w = want[&next.to_string()].as_f64().expect("logprob");
            let row = &rows[pos - 1];
            let g = f64::from(row[next as usize]);
            let err = (g - w).abs();
            sum += err;
            if w > -5.0 {
                likely_sum += err;
                likely_n += 1;
            }
            if err > max {
                max = err;
                worst = (pos, g, w);
            }
            let ref_top = want
                .iter()
                .max_by(|a, b| a.1.as_f64().unwrap().total_cmp(&b.1.as_f64().unwrap()))
                .map(|(k, _)| k.parse::<usize>().expect("token id"))
                .expect("non-empty");
            let our_top = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .expect("non-empty");
            top_agree += usize::from(ref_top == our_top);
            n += 1;
            if std::env::var_os("CRANE_INKLING_VERBOSE").is_some() {
                eprintln!(
                    "  pos {pos:>4} next {next:>6}: {g:8.3} vs {w:8.3} | top {our_top} ({:.3}) vs {ref_top} ({:.3})",
                    row[our_top],
                    want[&ref_top.to_string()].as_f64().unwrap()
                );
            }
        }
        let mean = sum / n as f64;
        let likely = likely_sum / likely_n.max(1) as f64;
        let agree = top_agree as f64 / n as f64;
        eprintln!(
            "{name:>9}: {n:>5} positions in {secs:6.1}s | |dlogprob| mean {mean:.4} \
             (plausible {likely:.4} over {likely_n}) max {max:.4} (pos {}: {:.3} vs {:.3}) | \
             top-1 agree {:.1}%",
            worst.0,
            worst.1,
            worst.2,
            100.0 * agree
        );
        // Crane's own F32 CPU run scores ~0.054 on chat's 10 plausible
        // positions, so the bar sits above that noise floor.
        if likely > 0.1 || agree < 0.9 {
            failures.push(format!(
                "{name}: plausible error {likely:.4}, top-1 {agree:.3}"
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
    Ok(())
}

/// Decode speed: prefill 64 tokens, then time 32 single-token steps (greedy).
/// With `CRANE_PROF=1` the profiler breaks the passes down.
#[test]
#[ignore = "needs CRANE_INKLING_GGUF"]
fn decode_speed() -> Result<()> {
    use crane_core::models::inkling2::model::Inkling2TextModel;

    let path = std::env::var("CRANE_INKLING_GGUF").expect("set CRANE_INKLING_GGUF");
    let dev = test_device()?;
    let mut model = Inkling2TextModel::load_gguf(std::path::Path::new(&path), &dev)?;
    let prompt: Vec<u32> = (0..64).map(|i| 1000 + i * 37).collect();
    let mut next = model.forward(&prompt)?.argmax(0)?.to_scalar::<u32>()?;
    // Warm up the single-token kernels.
    for _ in 0..4 {
        next = model.forward(&[next])?.argmax(0)?.to_scalar::<u32>()?;
    }
    let steps = 32;
    let t0 = std::time::Instant::now();
    for _ in 0..steps {
        next = model.forward(&[next])?.argmax(0)?.to_scalar::<u32>()?;
    }
    let secs = t0.elapsed().as_secs_f64();
    eprintln!(
        "decode: {steps} tokens in {secs:.2}s = {:.2} tok/s ({:.1} ms/token)",
        f64::from(steps) / secs,
        1e3 * secs / f64::from(steps)
    );
    Ok(())
}

/// Natural-text token ids: the first `n` of the reference's long case when
/// `CRANE_INKLING_REF` is set (random ids make the 48 visits amplify rounding
/// differences chaotically), else arbitrary ids.
fn sample_tokens(n: usize) -> Vec<u32> {
    if let Ok(path) = std::env::var("CRANE_INKLING_REF") {
        let reference: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).expect("reference"))
                .expect("reference JSON");
        let ids = reference["cases"]["long_3k"]["token_ids"]
            .as_array()
            .expect("token_ids");
        return ids[..n]
            .iter()
            .map(|v| u32::try_from(v.as_u64().expect("id")).expect("u32"))
            .collect();
    }
    (0..n)
        .map(|i| 1000 + u32::try_from((i * 7919) % 50000).expect("small"))
        .collect()
}

/// Speculative verification without rollback: a chunk that keeps only its
/// first tokens, then the discarded tokens fed again, predicts the text like
/// one plain pass, including on the discarded rows. Exact equality is not
/// the bar: chunk sizes change matmul paths, an `int8` activation step can
/// flip, and 48 visits amplify that, so this compares each actual next
/// token's log-probability and the top-1 choice (with the plain chunk-size
/// noise floor printed beside them). The exact keep semantics are tested on
/// the attention layer (`attention_tests.rs`). Use `CRANE_INKLING_REF` for
/// natural text.
#[test]
#[ignore = "needs CRANE_INKLING_GGUF"]
fn spec_forward_keeps_only_committed_tokens() -> Result<()> {
    use crane_core::models::inkling2::model::Inkling2TextModel;

    let path = std::env::var("CRANE_INKLING_GGUF").expect("set CRANE_INKLING_GGUF");
    let dev = test_device()?;
    let mut model = Inkling2TextModel::load_gguf(std::path::Path::new(&path), &dev)?;
    let taps = [5usize, 23, 41, 48];
    let tokens = sample_tokens(40);
    let next_lp = |logits: &Tensor, first: usize| -> Result<(Vec<f32>, Vec<u32>)> {
        let lp = candle_nn::ops::log_softmax(&logits.to_dtype(DType::F32)?, 1)?.to_vec2::<f32>()?;
        let lp_next = lp
            .iter()
            .enumerate()
            .filter(|(r, _)| first + r + 1 < tokens.len())
            .map(|(r, row)| row[tokens[first + r + 1] as usize])
            .collect();
        Ok((lp_next, logits.argmax(1)?.to_vec1::<u32>()?))
    };
    let compare = |a: &(Vec<f32>, Vec<u32>), b: &(Vec<f32>, Vec<u32>)| -> (f32, f32) {
        let n = a.0.len().min(b.0.len());
        let mean = a.0[..n]
            .iter()
            .zip(&b.0[..n])
            .map(|(x, y)| (x - y).abs())
            .sum::<f32>()
            / n as f32;
        let agree = a.1.iter().zip(&b.1).filter(|(x, y)| x == y).count() as f32 / a.1.len() as f32;
        (mean, agree)
    };

    let (want_logits, want_feats) = model.forward_spec(&tokens, 40, 40, &taps)?;
    model.reset();
    let floor = compare(
        &next_lp(&model.forward_all(&tokens[..20])?, 0)?,
        &next_lp(&want_logits.narrow(0, 0, 20)?, 0)?,
    );
    eprintln!(
        "noise floor (plain 20-token pass vs rows of the 40-token pass): mean |dlogprob| {:.4}, top-1 {:.3}",
        floor.0, floor.1
    );
    // The floor for the last chunk: plain passes cut the same way (20, 3, 17).
    model.reset();
    model.forward_all(&tokens[..20])?;
    model.forward_all(&tokens[20..23])?;
    let plain_tail = next_lp(&model.forward_all(&tokens[23..])?, 23)?;
    let tail_floor = compare(&plain_tail, &next_lp(&want_logits.narrow(0, 23, 17)?, 23)?);
    eprintln!(
        "noise floor for rows 23.. (plain 20/3/17 chunks): mean |dlogprob| {:.4}, top-1 {:.3}",
        tail_floor.0, tail_floor.1
    );
    model.reset();
    // (fed, kept): the second chunk keeps 3 of its 10 tokens, the third
    // starts again at 23.
    let mut at = 0;
    let mut tail = None;
    for (n, keep) in [(20, 20), (10, 3), (17, 17)] {
        let (l, f) = model.forward_spec(&tokens[at..at + n], keep, n, &taps)?;
        assert_eq!(f.dims(), [n, taps.len(), 2304]);
        let (mean, agree) = compare(
            &next_lp(&l, at)?,
            &next_lp(&want_logits.narrow(0, at, n)?, at)?,
        );
        let df = (f - want_feats.narrow(0, at, n)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        eprintln!(
            "chunk at {at} ({n} fed, {keep} kept): mean |dlogprob| {mean:.4}, top-1 {agree:.3}, features max diff {df:.3}"
        );
        assert!(agree >= 0.95, "chunk at {at}: top-1 agreement {agree}");
        if at == 23 {
            tail = Some(next_lp(&l, at)?);
        }
        at += keep;
    }
    assert_eq!(model.seen_tokens(), 40);
    // After the discarded drafts, the model must be where plain chunks of
    // the kept tokens leave it: same predictions up to rounding.
    let (mean, agree) = compare(&tail.expect("third chunk"), &plain_tail);
    eprintln!(
        "rows 23.. keep path vs plain 20/3/17 chunks: mean |dlogprob| {mean:.4}, top-1 {agree:.3}"
    );
    assert!(
        mean < 0.01 && agree >= 0.95,
        "keep path differs from plain chunks"
    );
    Ok(())
}

/// Dump one `DSpark` draft round for the torch reference
/// (`tests/inkling2_dspark_ref.py`): the prompt's target features, the
/// anchor, the block hidden states, every step's logits and the drafts.
/// Needs `CRANE_INKLING_GGUF`, `CRANE_INKLING_DIR` (the HF checkpoint with
/// `config.json` and `mtp.safetensors`) and `CRANE_DSPARK_DUMP` (output path).
#[test]
#[ignore = "needs CRANE_INKLING_GGUF, CRANE_INKLING_DIR and CRANE_DSPARK_DUMP"]
fn dspark_round_dump() -> Result<()> {
    use crane_core::models::inkling2::dspark::Inkling2Drafter;
    use crane_core::models::inkling2::model::Inkling2TextModel;

    let path = std::env::var("CRANE_INKLING_GGUF").expect("set CRANE_INKLING_GGUF");
    let dir = std::env::var("CRANE_INKLING_DIR").expect("set CRANE_INKLING_DIR");
    let out = std::env::var("CRANE_DSPARK_DUMP").expect("set CRANE_DSPARK_DUMP");
    let dev = test_device()?;
    let mut model = Inkling2TextModel::load_gguf(std::path::Path::new(&path), &dev)?;
    let mut drafter = Inkling2Drafter::load(std::path::Path::new(&dir), &model)?;
    let taps = drafter.config().target_layer_ids.clone();
    let prompt = sample_tokens(1100);
    let (logits, features) = model.forward_spec(&prompt, prompt.len(), 1, &taps)?;
    let anchor = logits.argmax(1)?.to_vec1::<u32>()?[0];
    drafter.append_context(&features)?;
    let trace = drafter.draft_traced(anchor, &model, true)?;
    eprintln!("anchor {anchor}, drafts {:?}", trace.tokens);
    let mut tensors = std::collections::HashMap::new();
    tensors.insert("features".to_string(), features.to_dtype(DType::F32)?);
    tensors.insert("anchor".to_string(), Tensor::new(&[anchor], &dev)?);
    tensors.insert("hidden".to_string(), trace.hidden.to_dtype(DType::F32)?);
    tensors.insert("logits".to_string(), trace.logits.expect("logits"));
    tensors.insert(
        "drafts".to_string(),
        Tensor::new(trace.tokens.as_slice(), &dev)?,
    );
    let tensors: std::collections::HashMap<_, _> = tensors
        .into_iter()
        .map(|(k, v)| v.to_device(&Device::Cpu).map(|v| (k, v)))
        .collect::<Result<_>>()?;
    candle_core::safetensors::save(&tensors, out)?;
    Ok(())
}

/// Greedy speculative decoding with the checkpoint's `DSpark` drafter against
/// plain greedy decoding, on the reference's prompts: the token streams (equal
/// up to the first floating-point near-tie between batched verification and
/// one-token decoding), the acceptance length and both speeds. Needs
/// `CRANE_INKLING_GGUF`, `CRANE_INKLING_DIR` and `CRANE_INKLING_REF`;
/// `CRANE_SPEC_TOKENS` sets the length (default 128).
#[test]
#[ignore = "needs CRANE_INKLING_GGUF, CRANE_INKLING_DIR and CRANE_INKLING_REF"]
fn spec_decode_matches_greedy() -> Result<()> {
    use crane_core::models::inkling2::dspark::Inkling2Drafter;
    use crane_core::models::inkling2::model::Inkling2TextModel;
    use crane_core::models::inkling2::spec::generate_greedy;

    let path = std::env::var("CRANE_INKLING_GGUF").expect("set CRANE_INKLING_GGUF");
    let dir = std::env::var("CRANE_INKLING_DIR").expect("set CRANE_INKLING_DIR");
    let reference: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(
        std::env::var("CRANE_INKLING_REF").expect("set CRANE_INKLING_REF"),
    )?)
    .expect("reference JSON");
    let max_new: usize = std::env::var("CRANE_SPEC_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);
    let eos = [200_006u32];
    let dev = test_device()?;
    let mut model = Inkling2TextModel::load_gguf(std::path::Path::new(&path), &dev)?;
    let mut drafter = Inkling2Drafter::load(std::path::Path::new(&dir), &model)?;

    for name in ["code", "chat", "long_3k"] {
        let prompt: Vec<u32> = reference["cases"][name]["token_ids"]
            .as_array()
            .expect("token_ids")
            .iter()
            .map(|v| u32::try_from(v.as_u64().expect("id")).expect("u32"))
            .collect();

        // Plain greedy (warm the kernels with the first step), with the
        // top-1/top-2 logit gap of every step.
        let top2_gap = |logits: &Tensor| -> Result<f32> {
            let v = logits.to_vec1::<f32>()?;
            let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            for x in v {
                if x > a {
                    b = a;
                    a = x;
                } else if x > b {
                    b = x;
                }
            }
            Ok(a - b)
        };
        model.reset();
        let logits = model.forward(&prompt)?;
        let mut gaps = vec![top2_gap(&logits)?];
        let mut next = logits.argmax(0)?.to_scalar::<u32>()?;
        let mut plain = vec![next];
        let t = std::time::Instant::now();
        while plain.len() < max_new && !eos.contains(&next) {
            let logits = model.forward(&[next])?;
            gaps.push(top2_gap(&logits)?);
            next = logits.argmax(0)?.to_scalar::<u32>()?;
            plain.push(next);
        }
        let plain_tps = (plain.len() - 1) as f64 / t.elapsed().as_secs_f64();

        let (spec, stats) = generate_greedy(&mut model, &mut drafter, &prompt, max_new, &eos)?;
        let decode_secs = stats.draft_secs + stats.verify_secs;
        let spec_tps = (spec.len() - 1) as f64 / decode_secs;
        let same = plain.iter().zip(&spec).take_while(|(a, b)| a == b).count();
        eprintln!(
            "{name:>8}: {} plain / {} spec tokens, identical for the first {same} | acceptance {:.2} tokens/round over {} rounds | plain {plain_tps:.1} tok/s, spec {spec_tps:.1} tok/s (draft {:.0} ms, verify {:.0} ms per round)",
            plain.len(),
            spec.len(),
            stats.acceptance_length(),
            stats.rounds,
            1e3 * stats.draft_secs / stats.rounds as f64,
            1e3 * stats.verify_secs / stats.rounds as f64,
        );
        // A divergence is fine where plain greedy itself was near a tie
        // (batched verification rounds differently from one-token decode).
        if same < spec.len().min(plain.len()) {
            eprintln!(
                "{name:>8}: first divergence at token {same}: plain {} vs spec {}, plain top-2 gap {:.3}",
                plain[same], spec[same], gaps[same]
            );
            assert!(
                gaps[same] < 0.5,
                "{name}: diverged at a clear choice (gap {})",
                gaps[same]
            );
        }
    }
    Ok(())
}

/// The tokenizer built from the GGUF (`tokenizer.ggml.pre = inkling2`: the
/// checkpoint's split regex and BPE with `ignore_merges`) encodes like the
/// checkpoint's `tokenizer.json` on varied text, and reproduces the vLLM
/// reference's token ids for its plain-text prompts. Needs
/// `CRANE_INKLING_GGUF`, `CRANE_INKLING_DIR` and `CRANE_INKLING_REF`.
#[test]
#[ignore = "needs CRANE_INKLING_GGUF, CRANE_INKLING_DIR and CRANE_INKLING_REF"]
fn gguf_tokenizer_matches_checkpoint() {
    use crane_core::utils::tokenizer_utils::build_tokenizer_from_gguf_path;

    let gguf = std::env::var("CRANE_INKLING_GGUF").expect("set CRANE_INKLING_GGUF");
    let dir = std::env::var("CRANE_INKLING_DIR").expect("set CRANE_INKLING_DIR");
    let ours = build_tokenizer_from_gguf_path(&gguf)
        .expect("parse GGUF")
        .expect("embedded tokenizer");
    let hf =
        tokenizers::Tokenizer::from_file(format!("{dir}/tokenizer.json")).expect("tokenizer.json");
    let samples = [
        "The capital of France is Paris. The capital of Germany is",
        "fn fibonacci(n: u64) -> u64 {\n    match n {\n        0 => 0,\n        1 => 1,\n",
        "/usr/local/bin/crane_serve --model-path ./models/Inkling-2-Mini.gguf",
        "I'm sure they've said it's 1234567 dollars, isn't it?  Yes!!\n\n\tTabs\r\nCRLF",
        "Ünïcödé — ñandú 漢字 かな 한국어 🚀 emoji, x² + y² = z²",
        "snake_case_identifier camelCaseIdentifier HTTPServerError",
        "<|im_start|>user\nWhat is 17*23?<|im_end|>\n",
    ];
    for s in samples {
        let a = ours.encode(s, false).expect("encode").get_ids().to_vec();
        let b = hf.encode(s, false).expect("encode").get_ids().to_vec();
        assert_eq!(a, b, "{s:?}");
        let back = ours.decode(&a, false).expect("decode");
        assert_eq!(back, s, "round trip");
    }
    let reference: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            std::env::var("CRANE_INKLING_REF").expect("set CRANE_INKLING_REF"),
        )
        .expect("reference"),
    )
    .expect("reference JSON");
    let long = std::fs::read_to_string(
        std::path::Path::new(&std::env::var("CRANE_INKLING_REF").unwrap())
            .with_file_name("long_source.txt"),
    )
    .expect("long_source.txt");
    for (name, text) in [
        (
            "plain_en",
            "The capital of France is Paris. The capital of Germany is".to_string(),
        ),
        (
            "code",
            "fn fibonacci(n: u64) -> u64 {\n    match n {\n        0 => 0,\n        1 => 1,\n"
                .to_string(),
        ),
        ("long_3k", long),
    ] {
        let want: Vec<u32> = reference["cases"][name]["token_ids"]
            .as_array()
            .expect("ids")
            .iter()
            .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
            .collect();
        let got = ours
            .encode(text.as_str(), false)
            .expect("encode")
            .get_ids()
            .to_vec();
        assert_eq!(got, want, "{name}");
    }
}

/// The GGUF's chat template renders through Crane's Jinja environment as
/// vLLM rendered it (the reference's `chat` case token ids), and a
/// tool-calling conversation renders the protocol's markers: the tool
/// declaration (sorted, compact JSON), the assistant's call as
/// `<|content_invoke_tool_json|>{"name":…,"args":…}` and the tool result.
#[test]
#[ignore = "needs CRANE_INKLING_GGUF and CRANE_INKLING_REF"]
fn gguf_chat_template_renders_like_vllm() {
    use crane_core::autotokenizer::AutoTokenizer;
    use crane_core::utils::tokenizer_utils::build_tokenizer_from_gguf_path;

    let gguf = std::env::var("CRANE_INKLING_GGUF").expect("set CRANE_INKLING_GGUF");
    let auto = AutoTokenizer::from_pretrained(&gguf, None).expect("AutoTokenizer");
    let tok = build_tokenizer_from_gguf_path(&gguf)
        .expect("parse")
        .expect("tokenizer");
    let messages = serde_json::json!([
        {"role": "user", "content": "What is 17*23? Answer briefly."}
    ]);
    let prompt = auto
        .apply_chat_template_full(&messages, None::<&serde_json::Value>, true, None, None)
        .expect("render");
    let ids = tok
        .encode(prompt.as_str(), false)
        .expect("encode")
        .get_ids()
        .to_vec();
    let reference: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            std::env::var("CRANE_INKLING_REF").expect("set CRANE_INKLING_REF"),
        )
        .expect("reference"),
    )
    .expect("reference JSON");
    let want: Vec<u32> = reference["cases"]["chat"]["token_ids"]
        .as_array()
        .expect("ids")
        .iter()
        .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
        .collect();
    assert_eq!(ids, want, "{prompt:?}");

    let tools = serde_json::json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
        }
    }]);
    let messages = serde_json::json!([
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "call_0", "type": "function",
            "function": {"name": "get_weather", "arguments": {"city": "Paris"}}
        }]},
        {"role": "tool", "tool_call_id": "call_0", "content": "18 C, sunny"}
    ]);
    let prompt = auto
        .apply_chat_template_full(&messages, Some(&tools), true, None, Some("low"))
        .expect("render with tools");
    for part in [
        "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Current weather\",\"name\":\"get_weather\"",
        "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>",
        "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>",
        "<|content_model_end_sampling|>",
        "<|message_tool|>get_weather<|content_text|>18 C, sunny<|end_message|>",
    ] {
        assert!(prompt.contains(part), "missing {part:?} in {prompt:?}");
    }
}
