// SPDX-License-Identifier: MIT

//! [`Inkling2TextModel`] with its tokenizer, stop tokens and optional `DSpark`
//! drafter: the unit the serving backend drives.
//!
//! Two ways to advance a sequence, mixable freely:
//!
//! - [`Model::forward_step`] feeds tokens (a prompt chunk, or one token) and
//!   returns the next-token logits, for any sampling. With a drafter loaded it
//!   also hands the drafter every new token's target features, so speculation
//!   can start from any point.
//! - [`Model::speculative_step`] runs one greedy speculative round
//!   ([`super::spec::round`]): the returned tokens are the target's own greedy
//!   continuation, and only the fed (pending) tokens enter the caches, so the
//!   returned ones are fed again next time, as pending.
//!
//! An adaptive policy measures both and backs off from speculation while it
//! loses to plain decoding (prose accepts fewer drafts than code), probing
//! again after a doubling stretch of plain steps. `CRANE_DSPARK_ADAPTIVE=0`
//! always speculates.

use std::path::Path;
use std::time::Instant;

use candle_core::{Device, Tensor};

use super::dspark::Inkling2Drafter;
use super::model::Inkling2TextModel;
use super::spec;

/// A speculative step's outcome ([`Model::speculative_step`]).
#[derive(Debug, Clone)]
pub struct SpecStep {
    /// The target's greedy continuation (accepted drafts, then the bonus).
    pub tokens: Vec<u32>,
    /// How many of the fed tokens the caches now hold (all of them).
    pub committed: usize,
}

/// Running totals of the speculative steps, for logs.
#[derive(Debug, Clone, Default)]
pub struct SpecTotals {
    pub rounds: usize,
    pub accepted: usize,
    pub tokens: usize,
    pub secs: f64,
    pub plain_steps: usize,
}

/// When speculation pays. The plain rate is an exponential average of
/// one-token steps; speculation is judged over windows of [`WINDOW`] rounds
/// (total time over total tokens), since single rounds swing between one
/// token and eight.
#[derive(Debug, Clone)]
struct SpecPolicy {
    adaptive: bool,
    plain_secs: Option<f64>,
    window_secs: f64,
    window_tokens: usize,
    window_rounds: usize,
    /// Plain steps left before the next probe.
    cooldown: usize,
    /// Length of the next back-off.
    stretch: usize,
}

const WINDOW: usize = 8;
const MIN_STRETCH: usize = 32;
const MAX_STRETCH: usize = 512;

impl SpecPolicy {
    fn new() -> Self {
        Self {
            adaptive: std::env::var("CRANE_DSPARK_ADAPTIVE").map_or(true, |v| v != "0"),
            plain_secs: None,
            window_secs: 0.0,
            window_tokens: 0,
            window_rounds: 0,
            cooldown: 0,
            stretch: MIN_STRETCH,
        }
    }

    fn speculate(&mut self) -> bool {
        if !self.adaptive || self.cooldown == 0 {
            return true;
        }
        self.cooldown -= 1;
        false
    }

    fn on_plain(&mut self, secs: f64) {
        self.plain_secs = Some(self.plain_secs.map_or(secs, |v| 0.8 * v + 0.2 * secs));
    }

    fn on_round(&mut self, secs: f64, tokens: usize) {
        self.window_secs += secs;
        self.window_tokens += tokens;
        self.window_rounds += 1;
        if self.window_rounds < WINDOW {
            return;
        }
        let rate = self.window_secs / self.window_tokens.max(1) as f64;
        self.reset_window();
        let Some(plain) = self.plain_secs else {
            return;
        };
        if rate > 1.05 * plain {
            // Losing: decode plainly for a while, longer each time.
            self.cooldown = self.stretch;
            self.stretch = (self.stretch * 2).min(MAX_STRETCH);
        } else if rate < plain {
            self.stretch = MIN_STRETCH;
        }
    }

    fn reset_window(&mut self) {
        self.window_secs = 0.0;
        self.window_tokens = 0;
        self.window_rounds = 0;
    }
}

/// [`Inkling2TextModel`] with its tokenizer, stop tokens and optional drafter.
pub struct Model {
    pub tokenizer: crate::utils::token_output_stream::TokenOutputStream,
    eos_token_ids: Vec<u32>,
    pub inner: Inkling2TextModel,
    drafter: Option<Inkling2Drafter>,
    policy: SpecPolicy,
    totals: SpecTotals,
}

impl Model {
    /// Load an `inkling2_loop` GGUF; tokenizer and chat template come from
    /// its metadata. `drafter_dir` (the HF checkpoint directory with
    /// `config.json` and `mtp.safetensors`) enables speculative decoding.
    ///
    /// # Errors
    ///
    /// Returns an error if the model, its tokenizer or the drafter fails to load.
    pub fn from_gguf_file(
        path: &Path,
        device: &Device,
        drafter_dir: Option<&Path>,
    ) -> anyhow::Result<Self> {
        use crate::utils::tokenizer_utils::resolve_gguf_tokenizer;

        let mmap = crate::quantized::gguf_file::mmap_gguf_file(path)?;
        let (ct, _) = crate::quantized::extended_gguf::read_content(mmap.as_ref())?;
        let tokenizer = resolve_gguf_tokenizer(&ct, path)?;
        let mut eos_token_ids: Vec<u32> = ct
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.to_u32().ok())
            .into_iter()
            .collect();
        // The protocol's end of a model turn (the GGUF's eos already, kept
        // explicit in case a conversion names another).
        if let Some(id) = tokenizer.token_to_id("<|content_model_end_sampling|>")
            && !eos_token_ids.contains(&id)
        {
            eos_token_ids.push(id);
        }
        drop(mmap);

        let inner = Inkling2TextModel::load_gguf(path, device)?;
        let drafter = drafter_dir
            .map(|dir| Inkling2Drafter::load(dir, &inner))
            .transpose()?;
        Ok(Self {
            tokenizer: crate::utils::token_output_stream::TokenOutputStream::new(tokenizer),
            eos_token_ids,
            inner,
            drafter,
            policy: SpecPolicy::new(),
            totals: SpecTotals::default(),
        })
    }

    #[must_use]
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    /// Whether a drafter is loaded.
    #[must_use]
    pub fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }

    /// Totals of the speculative steps so far.
    #[must_use]
    pub fn spec_totals(&self) -> &SpecTotals {
        &self.totals
    }

    /// Take and reset the totals (per-request logging).
    pub fn take_spec_totals(&mut self) -> SpecTotals {
        std::mem::take(&mut self.totals)
    }

    /// Native maximum context length.
    #[must_use]
    pub fn max_position_embeddings(&self) -> usize {
        self.inner.config().context_length
    }

    /// Start a new sequence at `start_pos == 0`, or check it continues.
    fn sync(&mut self, start_pos: usize) -> anyhow::Result<()> {
        if start_pos == 0 && self.inner.seen_tokens() > 0 {
            self.clear_kv_cache()?;
        } else if start_pos != self.inner.seen_tokens() {
            anyhow::bail!(
                "inkling2: start_pos {start_pos} does not continue the {} cached tokens",
                self.inner.seen_tokens()
            );
        }
        Ok(())
    }

    /// Next-token logits `[1, vocab]` after feeding `input_ids` at
    /// `start_pos` (which must continue the cached sequence, or be `0` to
    /// start a new one).
    ///
    /// # Errors
    ///
    /// Returns an error if `start_pos` is out of step or the forward pass fails.
    pub fn forward_step(&mut self, input_ids: &[u32], start_pos: usize) -> anyhow::Result<Tensor> {
        self.sync(start_pos)?;
        let t = Instant::now();
        let logits = match self.drafter.as_mut() {
            Some(drafter) => spec::feed(&mut self.inner, drafter, input_ids)?,
            None => self.inner.forward(input_ids)?.unsqueeze(0)?,
        };
        if input_ids.len() == 1 && self.drafter.is_some() {
            // Read the result so the time covers the step itself.
            logits.device().synchronize()?;
            self.policy.on_plain(t.elapsed().as_secs_f64());
            self.totals.plain_steps += 1;
        }
        Ok(logits)
    }

    /// One greedy speculative round after `input_ids` (the tokens not yet
    /// fed, ending with the newest) at `start_pos`. `None` without a drafter
    /// or when the policy picks a plain step; the caller then uses
    /// [`Self::forward_step`].
    ///
    /// # Errors
    ///
    /// Returns an error if `start_pos` is out of step or a forward pass fails.
    ///
    /// # Panics
    ///
    /// Never: the drafter's presence is checked first.
    pub fn speculative_step(
        &mut self,
        input_ids: &[u32],
        start_pos: usize,
    ) -> anyhow::Result<Option<SpecStep>> {
        if self.drafter.is_none() || input_ids.is_empty() || !self.policy.speculate() {
            return Ok(None);
        }
        self.sync(start_pos)?;
        let drafter = self.drafter.as_mut().expect("checked above");
        let r = spec::round(&mut self.inner, drafter, input_ids)?;
        let secs = r.draft_secs + r.verify_secs;
        self.policy.on_round(secs, r.tokens.len());
        self.totals.rounds += 1;
        self.totals.accepted += r.accepted;
        self.totals.tokens += r.tokens.len();
        self.totals.secs += secs;
        Ok(Some(SpecStep {
            tokens: r.tokens,
            committed: input_ids.len(),
        }))
    }

    /// Drop every cache (target and drafter), starting a new sequence.
    ///
    /// # Errors
    ///
    /// Never fails today; kept fallible for the backend trait.
    pub fn clear_kv_cache(&mut self) -> anyhow::Result<()> {
        self.inner.reset();
        if let Some(d) = self.drafter.as_mut() {
            d.reset();
        }
        Ok(())
    }

    /// Compile the kernels before the first request, and with a drafter
    /// measure plain decode steps as the policy's baseline.
    pub fn warmup(&mut self) {
        let run = |m: &mut Self| -> anyhow::Result<()> {
            // Over 16 tokens, so the prefill attention path compiles too.
            let prompt: Vec<u32> = (0..32).map(|i| 1000 + i * 31).collect();
            let mut next = m.forward_step(&prompt, 0)?.argmax(1)?.to_vec1::<u32>()?[0];
            let mut pos = prompt.len();
            for _ in 0..6 {
                next = m.forward_step(&[next], pos)?.argmax(1)?.to_vec1::<u32>()?[0];
                pos += 1;
            }
            if m.drafter.is_some() {
                let mut pending = vec![next];
                for _ in 0..3 {
                    if let Some(step) = m.speculative_step(&pending, pos)? {
                        pos += step.committed;
                        pending = step.tokens;
                    }
                }
            }
            m.clear_kv_cache()
        };
        if let Err(e) = run(self) {
            eprintln!("[inkling2] warmup failed (non-fatal): {e}");
            let _ = self.clear_kv_cache();
        }
        // The warmup's rounds are not representative of real text.
        self.policy.reset_window();
        self.policy.cooldown = 0;
        self.totals = SpecTotals::default();
    }
}
