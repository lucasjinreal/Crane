// SPDX-License-Identifier: MIT

//! Greedy speculative decoding with the model's own MTP head.
//!
//! Each round drafts `k` tokens with the MTP head, verifies them with one
//! target forward over `[next, drafts..]`, keeps the longest agreeing
//! prefix and rewinds the rest. A verify row is bit-identical to feeding its
//! token alone, so the output is exactly the target's greedy decode.
//!
//! The MTP cache holds, for each position `p`, the head's step over token `p`
//! with the target's streams at `p - 1` (zeros before the first token). The
//! drafts a round accepts get their entries in the next round's first draft
//! step, which takes them together with `next`.

use candle_core::{D, DType, Result, Tensor, bail};

use super::model::Qwen4ExpTextModel;

/// Counts over a generation.
#[derive(Debug, Default, Clone, Copy)]
pub struct SpecStats {
    pub rounds: usize,
    pub drafted: usize,
    pub accepted: usize,
}

/// One sequence's speculative-decoding state.
pub struct MtpSpec {
    /// Drafts per round.
    k: usize,
    /// Fed to the target, not yet to the MTP head: the last round's accepted
    /// drafts.
    pending: Vec<u32>,
    /// The target's prediction after the last fed token: not fed yet.
    next: u32,
    /// The target's streams at the positions before `pending` and `next`,
    /// `[pending.len() + 1, hc * hidden]`.
    h: Tensor,
    pub stats: SpecStats,
}

fn argmax_rows(logits: &Tensor) -> Result<Vec<u32>> {
    logits.argmax(D::Minus1)?.to_dtype(DType::U32)?.to_vec1()
}

impl MtpSpec {
    /// Start a sequence: prefill `prompt` into the target and the MTP head.
    /// `k` drafts per round, at most [`crate::models::qwen3_5::MAX_DECODE_TOKENS`]
    /// `- 1` to keep the verify on the multi-token kernels.
    ///
    /// # Errors
    ///
    /// Returns an error without the MTP head, for an empty prompt or `k == 0`,
    /// or if a forward fails.
    pub fn prefill(model: &mut Qwen4ExpTextModel, prompt: &[u32], k: usize) -> Result<Self> {
        if !model.has_mtp() {
            bail!("speculative decoding needs the MTP head (load_gguf_with_mtp)")
        }
        if prompt.is_empty() || k == 0 {
            bail!("MtpSpec needs a prompt and k >= 1")
        }
        model.reset()?;
        let (logits, streams) = model.forward_with_streams(prompt)?;
        let p = prompt.len();
        // Token `i` is paired with the streams of position `i - 1`.
        let first = Tensor::zeros((1, streams.dim(1)?), streams.dtype(), streams.device())?;
        let prev = Tensor::cat(&[&first, &streams.narrow(0, 0, p - 1)?], 0)?;
        let step = match super::model::prefill_chunk() {
            0 => p,
            c => c,
        };
        for a in (0..p).step_by(step) {
            let n = step.min(p - a);
            model.mtp_forward(&prompt[a..a + n], &prev.narrow(0, a, n)?, false)?;
        }
        Ok(Self {
            k,
            pending: Vec::new(),
            next: logits.argmax(0)?.to_dtype(DType::U32)?.to_scalar()?,
            h: streams.narrow(0, p - 1, 1)?,
            stats: SpecStats::default(),
        })
    }

    /// One round: returns the tokens it decoded (1 to `k + 1`), in order.
    ///
    /// # Errors
    ///
    /// Returns an error if a forward or the rewind fails.
    pub fn step(&mut self, model: &mut Qwen4ExpTextModel) -> Result<Vec<u32>> {
        let n = model.seen_tokens();
        let mut block = Vec::with_capacity(self.k + 1);
        block.push(self.next);
        let mut tokens = std::mem::take(&mut self.pending);
        tokens.push(self.next);
        let mut h = self.h.clone();
        for _ in 0..self.k {
            let (logits, streams) = model.mtp_forward(&tokens, &h, true)?;
            let logits = logits.ok_or_else(|| candle_core::Error::Msg("no MTP logits".into()))?;
            let draft = argmax_rows(&logits)?[0];
            block.push(draft);
            tokens = vec![draft];
            h = streams.narrow(0, streams.dim(0)? - 1, 1)?;
        }

        let (logits, streams) = model.forward_verify(&block)?;
        let preds = argmax_rows(&logits)?;
        let accepted = (0..self.k)
            .take_while(|&i| preds[i] == block[i + 1])
            .count();
        model.rewind(accepted + 1)?;
        // Draft steps past `next` read draft streams: their entries go, and
        // the accepted drafts are redone from the target's in the next round.
        model.mtp_truncate(n + 1);
        self.pending = block[1..=accepted].to_vec();
        self.h = streams.narrow(0, 0, accepted + 1)?;
        self.next = preds[accepted];
        self.stats.rounds += 1;
        self.stats.drafted += self.k;
        self.stats.accepted += accepted;
        block.truncate(accepted + 1);
        Ok(block)
    }
}
