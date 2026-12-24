// SPDX-License-Identifier: MIT

//! Greedy speculative decoding of [`Inkling2TextModel`] with its `DSpark`
//! drafter ([`Inkling2Drafter`]).
//!
//! Round structure (as Crane's Qwen 3.5 `DSpark` loop): the *pending* tokens end
//! with the anchor, the newest token, which the target has not consumed yet.
//! The drafter proposes `block_size - 1` tokens after it; the target verifies
//! `pending + drafts` in one pass but keeps only `pending` in its caches
//! ([`Inkling2TextModel::forward_spec`]), so rejected drafts leave no trace and
//! nothing rolls back. The accepted drafts and the target's own next token
//! (the bonus) become the next round's pending. The output is the target's
//! greedy stream, up to floating-point differences between the batched
//! verification pass and one-token decoding.

use std::time::Instant;

use candle_core::{D, Result, Tensor, bail};

use super::dspark::Inkling2Drafter;
use super::model::Inkling2TextModel;

/// Prompt chunk for the prefill (target features for every token).
const PREFILL_CHUNK: usize = 1024;

/// Counters of one [`generate_greedy`] call.
#[derive(Debug, Clone, Default)]
pub struct SpecStats {
    pub rounds: usize,
    /// Drafts the target accepted, over all rounds.
    pub accepted: usize,
    pub tokens: usize,
    pub prefill_secs: f64,
    pub draft_secs: f64,
    pub verify_secs: f64,
}

impl SpecStats {
    /// Tokens per round (accepted drafts plus the bonus).
    #[must_use]
    pub fn acceptance_length(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            (self.accepted + self.rounds) as f64 / self.rounds as f64
        }
    }
}

fn argmax_rows(logits: &Tensor) -> Result<Vec<u32>> {
    logits.argmax(D::Minus1)?.to_vec1::<u32>()
}

/// One speculative round's outcome ([`round`]).
#[derive(Debug, Clone)]
pub struct Round {
    /// The verified continuation: the accepted drafts, then the bonus token.
    pub tokens: Vec<u32>,
    /// How many of `tokens` were drafts (the rest is the bonus).
    pub accepted: usize,
    pub draft_secs: f64,
    pub verify_secs: f64,
}

/// One round after `pending` (the tokens the target has not consumed yet,
/// ending with the anchor): draft, verify `pending + drafts` in one pass
/// keeping only `pending`, and hand the drafter the features of the anchor
/// and the accepted drafts. Afterwards the target has consumed `pending`, and
/// the returned tokens are the next round's pending.
///
/// The drafter's context must cover every position before the anchor
/// (`ctx_len == seen + pending.len() - 1`).
///
/// # Errors
///
/// Returns an error if `pending` is empty, the drafter's context is out of
/// step with the target, or a forward pass fails.
pub fn round(
    model: &mut Inkling2TextModel,
    drafter: &mut Inkling2Drafter,
    pending: &[u32],
) -> Result<Round> {
    let Some(&anchor) = pending.last() else {
        bail!("inkling2 speculative round needs a pending token");
    };
    let p = pending.len();
    if drafter.ctx_len() + 1 != model.seen_tokens() + p {
        bail!(
            "inkling2 DSpark: drafter context {} is out of step with {} cached + {p} pending tokens",
            drafter.ctx_len(),
            model.seen_tokens()
        );
    }
    let taps = drafter.config().target_layer_ids.clone();
    let n_draft = drafter.config().num_drafts();

    let t = Instant::now();
    let drafts = drafter.draft(anchor, model)?;
    let draft_secs = t.elapsed().as_secs_f64();

    let t = Instant::now();
    let mut input = pending.to_vec();
    input.extend_from_slice(&drafts);
    // Logits after the anchor and after every draft.
    let (logits, features) = model.forward_spec(&input, p, n_draft + 1, &taps)?;
    let posterior = argmax_rows(&logits)?;
    let verify_secs = t.elapsed().as_secs_f64();

    let mut accepted = 0;
    while accepted < n_draft && drafts[accepted] == posterior[accepted] {
        accepted += 1;
    }
    // The anchor and the accepted drafts now have features from this pass
    // (computed over the right context); the bonus is the new anchor.
    drafter.append_context(&features.narrow(0, p - 1, accepted + 1)?)?;
    let mut tokens = drafts[..accepted].to_vec();
    tokens.push(posterior[accepted]);
    Ok(Round {
        tokens,
        accepted,
        draft_secs,
        verify_secs,
    })
}

/// Feed `tokens` (prompt chunks or plain steps) at the target's current end,
/// keeping the drafter's context covering every consumed position, and
/// return the last token's logits (`[1, vocab]`).
///
/// # Errors
///
/// Returns an error if `tokens` is empty or a forward pass fails.
pub fn feed(
    model: &mut Inkling2TextModel,
    drafter: &mut Inkling2Drafter,
    tokens: &[u32],
) -> Result<Tensor> {
    if tokens.is_empty() {
        bail!("inkling2: nothing to feed");
    }
    let taps = drafter.config().target_layer_ids.clone();
    let mut last = None;
    for chunk in tokens.chunks(PREFILL_CHUNK) {
        let start = model.seen_tokens();
        let (logits, features) = model.forward_spec(chunk, chunk.len(), 1, &taps)?;
        // Re-fed pending tokens already have features (from their round).
        let have = drafter.ctx_len().saturating_sub(start).min(chunk.len());
        if have < chunk.len() {
            drafter.append_context(&features.narrow(0, have, chunk.len() - have)?)?;
        }
        last = Some(logits);
    }
    last.ok_or_else(|| candle_core::Error::Msg("nothing fed".into()))
}

/// Greedy-decode up to `max_new` tokens after `prompt` (a fresh sequence:
/// both caches are reset), stopping after a token in `eos`. Returns the
/// generated tokens (the stop token included) and the counters.
///
/// # Errors
///
/// Returns an error if `prompt` is empty or a forward pass fails.
///
/// # Panics
///
/// Never: the `expect`s guard invariants (the output and the pending tokens
/// are never empty).
pub fn generate_greedy(
    model: &mut Inkling2TextModel,
    drafter: &mut Inkling2Drafter,
    prompt: &[u32],
    max_new: usize,
    eos: &[u32],
) -> Result<(Vec<u32>, SpecStats)> {
    if prompt.is_empty() {
        bail!("inkling2 speculative decoding needs a prompt");
    }
    let mut stats = SpecStats::default();
    model.reset();
    drafter.reset();

    let t0 = Instant::now();
    let first = argmax_rows(&feed(model, drafter, prompt)?)?[0];
    stats.prefill_secs = t0.elapsed().as_secs_f64();

    let mut out = vec![first];
    let mut pending = vec![first];
    while out.len() < max_new && !eos.contains(out.last().expect("not empty")) {
        let r = round(model, drafter, &pending)?;
        stats.rounds += 1;
        stats.accepted += r.accepted;
        stats.draft_secs += r.draft_secs;
        stats.verify_secs += r.verify_secs;
        for &tok in &r.tokens {
            if out.len() >= max_new || eos.contains(out.last().expect("not empty")) {
                break;
            }
            out.push(tok);
        }
        pending = r.tokens;
    }
    stats.tokens = out.len();
    Ok((out, stats))
}
