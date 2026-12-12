//! Env-gated forward-pass profiling (`CRANE_PROF=1`).
//!
//! Answers one question the usual counters cannot: at decode's `seq_len == 1`
//! every op is a separate kernel launch, so the forward pass can be limited by
//! how fast the *CPU* enqueues work rather than by how fast the GPU runs it.
//! `rocm-smi`'s "GPU busy" reads high in both cases — it samples whether a
//! kernel is resident, not whether the queue ever starves — so it cannot tell
//! them apart.
//!
//! Each pass is therefore timed twice: `enqueue` is wall time to the point the
//! last op has been submitted, `wall` is after an explicit device sync. If the
//! two are close the pass is dispatch-bound and no kernel will fix it; if
//! `enqueue` is a small fraction of `wall` the GPU is the bottleneck.
//!
//! Span timings are CPU-side only and take no syncs, so they measure submission
//! cost without perturbing it — which is exactly the quantity of interest when
//! the answer is "dispatch-bound". They do *not* attribute GPU time unless
//! `CRANE_PROF_SYNC=1` is set, which syncs the device around every span and so
//! turns each into GPU time (at the cost of all CPU/GPU overlap — read those
//! numbers as a breakdown, never as throughput). Without it a span that ends up
//! blocking (a host round-trip, a kernel that waits) charges the whole drained
//! queue to itself, which is how the GDN `qkv` span once read ~10-19 ms.
//!
//! On SYCL, `CRANE_PROF_DEVICE=1` (with `CANDLE_SYCL_PROFILE=1`, which gives
//! the queue device timestamps) attributes GPU time without the syncs: each
//! span brackets its work with two queue markers, read once the pass has
//! synchronized. The pass then runs as it normally would, so span times are
//! the device time of exactly that work, nested spans included.
//!
//! Everything here compiles to a predictable-branch no-op when the variable is
//! unset: [`timed`] calls the closure directly and [`pass`] returns `None`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use candle_core::Device;
use ribo::utils::log::tracing;

/// Emit a line through `tracing` if the current subscriber would actually
/// surface it at `INFO` for this module, otherwise `eprintln!` it directly.
///
/// `CRANE_PROF` alone must be enough to see output, without also needing
/// `RUST_LOG` set correctly. That is the trap `CRANE_SAMPLE_TRACE` already
/// fell into. `INFO`, not `TRACE`, because `crane-serve` already
/// defaults `RUST_LOG` to `info`, so this is visible with no extra
/// configuration in the common case. The `eprintln!` fallback still covers
/// the rest (no subscriber installed, or `RUST_LOG` lowered below `info`).
macro_rules! prof_log {
    ($($arg:tt)*) => {
        if tracing::enabled!(tracing::Level::INFO) {
            tracing::info!($($arg)*);
        } else {
            eprintln!($($arg)*);
        }
    };
}

/// One measured region of the forward pass.
///
/// The variants form five non-overlapping tiers: [`Span::Embed`]..=[`Span::Ple`]
/// partition the whole pass, [`Span::GdnProj`]..=[`Span::GdnFinish`] partition
/// [`Span::Gdn`], [`Span::GdnPrep`]..=[`Span::GdnPost`] partition
/// [`Span::GdnRecur`], [`Span::MoeRouter`]..=[`Span::MoeMisc`] partition
/// [`Span::Mlp`] for `MoE` layers, and [`Span::MoeActivation`]/
/// [`Span::MoeGateUp`]/[`Span::MoeDownProj`]/[`Span::MoeInputPrep`]/
/// [`Span::MoeCombine`] time the `swiglu()` activation, the two
/// `indexed_moe_forward` GEMMs, and the reshape/combine steps around them
/// inside `fused_forward` specifically, and [`Span::MoeCpuXsDev`]/
/// [`Span::MoeCpuWeightsDev`]/[`Span::MoeCpuOutDev`] time
/// `cpu_batched_forward`'s three `MoeToDevice` calls individually.
/// `MoeActivation` applies across every `MoE` dispatch path
/// ([`Span::MoeFused`], the per-expert [`Span::MoeExpert`] loop, and
/// `cpu_batched_forward`); the fused-path breakdown applies only inside the
/// fused path, and together with `MoeActivation` should sum to `MoeFused`
/// there; the `cpu_batched_forward` breakdown's three spans should each
/// equal one of `MoeToDevice`'s three calls in that function, and together
/// sum to `MoeToDevice`'s total there. Each of the first four tiers is
/// reported on its own line and should sum to its parent. In the fused path
/// and the per-expert loop, [`Span::MoeActivation`] is a subset of time
/// already counted by [`Span::MoeFused`]/[`Span::MoeExpert`]; in
/// `cpu_batched_forward` it runs between two separate [`Span::MoeExpert`]
/// spans instead of inside either, so there it is additional time not
/// counted by [`Span::MoeExpert`]. Every span in these lower tiers is
/// reported for diagnostic purposes only and not summed into anything.
#[derive(Clone, Copy)]
pub enum Span {
    // Tier 1 — the whole pass.
    Embed,
    BlockNorm,
    Attn,
    Gdn,
    Mlp,
    Resid,
    Head,
    /// Per-layer n-gram embedding (Qwen4-Exp): hash, host gather, gated conv.
    Ple,
    // Tier 2 — inside `Gdn`.
    GdnProj,
    GdnConv,
    GdnQkv,
    GdnRecur,
    GdnFinish,
    // Tier 3 — inside `GdnRecur`.
    GdnPrep,
    GdnLaunch,
    GdnPost,
    // Tier 2b — inside `Mlp` (MoE layers only).
    MoeRouter,
    MoeToDevice,
    MoeExpert,
    /// Fused `indexed_moe_forward` dispatch path (CUDA/ROCm).
    MoeFused,
    /// Everything else in `SparseMoeBlock::forward` not covered by the other
    /// Tier2b spans: the input reshape/F32 cast, the `topk_ids`/`topk_weights`
    /// device-to-host sync and the per-expert token/weight list build that
    /// follows it, the per-expert `Tensor::new`/`index_select` calls, and the
    /// final output dtype cast and reshape.
    MoeMisc,
    // Tier 3b: nested inside `MoeFused` or `MoeExpert` in the fused and
    // per-expert-loop paths (a subset of that span's time, not additional
    // time), but a sibling of the two `MoeExpert` spans in
    // `cpu_batched_forward` (additional time there, not a subset).
    /// Time spent inside the `swiglu()` activation specifically, isolated
    /// from the matmuls around it so a slow `MoE` layer can be attributed to
    /// the activation kernel or to the expert projections.
    MoeActivation,
    /// Time spent inside `fused_forward`'s gate+up `indexed_moe_forward`
    /// call specifically, isolated from the down projection and activation
    /// around it so a slow fused `MoE` layer can be attributed to a
    /// specific GEMM. A subset of [`Span::MoeFused`]'s time.
    MoeGateUp,
    /// Time spent inside `fused_forward`'s down `indexed_moe_forward` call
    /// specifically. A subset of [`Span::MoeFused`]'s time.
    MoeDownProj,
    /// Time spent reshaping `fused_forward`'s input (`unsqueeze` +
    /// `contiguous`) before the gate+up projection. A subset of
    /// [`Span::MoeFused`]'s time.
    MoeInputPrep,
    /// Time spent inside `fused_forward`'s `combine_expert_outputs` call,
    /// which reads the down-projection output to build the final weighted
    /// sum. A subset of [`Span::MoeFused`]'s time. Added because
    /// [`Span::MoeGateUp`]/[`Span::MoeDownProj`] measured near-zero even
    /// though [`Span::MoeFused`] did not, indicating `indexed_moe_forward`'s
    /// kernel launches are async and the GPU work they enqueue is only
    /// actually waited on wherever the first following call reads real
    /// output values -- this span checks whether that point is here.
    MoeCombine,
    // Tier 3c: nested inside `cpu_batched_forward`'s three `MoeToDevice`
    // calls specifically (a subset of that span's time), added to attribute
    // `to_dev`'s cost across its three independent host<->device crossings
    // rather than only seeing their combined total.
    /// Time spent moving `cpu_batched_forward`'s activation input
    /// (`xs_f32`, GPU->CPU) specifically. A subset of one of
    /// [`Span::MoeToDevice`]'s three calls in that function.
    MoeCpuXsDev,
    /// Time spent moving `cpu_batched_forward`'s routing weights
    /// (`topk_weights`, GPU->CPU) specifically. A subset of one of
    /// [`Span::MoeToDevice`]'s three calls in that function.
    MoeCpuWeightsDev,
    /// Time spent moving `cpu_batched_forward`'s combined output back
    /// (CPU->GPU) specifically. A subset of one of [`Span::MoeToDevice`]'s
    /// three calls in that function.
    MoeCpuOutDev,
}

const NUM_SPANS: usize = 29;
const TIER1: std::ops::Range<usize> = 0..8;
const TIER2: std::ops::Range<usize> = 8..13;
const TIER3: std::ops::Range<usize> = 13..16;
const TIER2_MOE: std::ops::Range<usize> = 16..21;
const TIER3_MOE: std::ops::Range<usize> = 21..26;
const TIER3C_MOE: std::ops::Range<usize> = 26..29;

const NAMES: [&str; NUM_SPANS] = [
    "embed",
    "norm",
    "attn",
    "gdn",
    "mlp",
    "resid",
    "head",
    "ple", //
    "proj",
    "conv",
    "qkv",
    "recur",
    "finish", //
    "prep",
    "launch",
    "post", //
    "router",
    "to_dev",
    "expert",
    "fused",
    "misc", //
    "swiglu",
    "gate_up",
    "down_proj",
    "input_prep",
    "combine",
    "cpu_xs",
    "cpu_weights",
    "cpu_out",
];

static SPAN_NS: [AtomicU64; NUM_SPANS] = [const { AtomicU64::new(0) }; NUM_SPANS];

/// Whether `CRANE_PROF` is set to something other than `0`.
#[must_use]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("CRANE_PROF") {
        Ok(v) => !matches!(v.trim(), "" | "0"),
        Err(_) => false,
    })
}

/// `CRANE_PROF_SYNC=1`: synchronize the device around every span, so span
/// times become *GPU* time rather than submission time. Perturbs the pass (no
/// CPU/GPU pipelining), so use it to attribute, not to measure throughput.
fn sync_spans() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        enabled() && std::env::var("CRANE_PROF_SYNC").is_ok_and(|v| !matches!(v.trim(), "" | "0"))
    })
}

/// `CRANE_PROF_DEVICE=1`: span times are device time, from queue markers
/// (SYCL only; see the module docs).
fn device_spans() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "sycl")
            && enabled()
            && std::env::var("CRANE_PROF_DEVICE").is_ok_and(|v| !matches!(v.trim(), "" | "0"))
    })
}

/// The device of the pass in progress, for [`sync_spans`] and
/// [`device_spans`].
static SYNC_DEVICE: Mutex<Option<Device>> = Mutex::new(None);

#[cfg(feature = "sycl")]
type DeviceMarker = candle_core::sycl_backend::k::Marker;
#[cfg(not(feature = "sycl"))]
type DeviceMarker = ();

/// Spans bracketed by markers in the pass in progress, resolved by
/// [`PassTimer::finish`] after its sync.
static PENDING: Mutex<Vec<(Span, DeviceMarker, DeviceMarker)>> = Mutex::new(Vec::new());

fn marker() -> Option<DeviceMarker> {
    #[cfg(feature = "sycl")]
    if let Ok(dev) = SYNC_DEVICE.lock()
        && let Some(Device::Sycl(dev)) = dev.as_ref()
    {
        return dev.queue().marker();
    }
    None
}

/// Charge each pending span its device time; `false` when the markers carry
/// no timestamps (the queue was created without `CANDLE_SYCL_PROFILE=1`).
fn resolve_markers() -> bool {
    let Ok(mut pending) = PENDING.lock() else {
        return true;
    };
    #[cfg_attr(not(feature = "sycl"), allow(unused_mut))]
    let mut ok = true;
    for (span, start, end) in pending.drain(..) {
        #[cfg(feature = "sycl")]
        match (start.ns(), end.ns()) {
            (Some(a), Some(b)) => {
                SPAN_NS[span as usize].fetch_add(b.saturating_sub(a), Ordering::Relaxed);
            },
            _ => ok = false,
        }
        #[cfg(not(feature = "sycl"))]
        let _ = (span, start, end);
    }
    ok
}

fn sync_span_device() {
    if !sync_spans() {
        return;
    }
    if let Ok(dev) = SYNC_DEVICE.lock()
        && let Some(dev) = dev.as_ref()
    {
        let _ = dev.synchronize();
    }
}

/// Passes per summary line; `CRANE_PROF_EVERY`, default 64.
fn report_every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("CRANE_PROF_EVERY")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|n| *n > 0)
            .unwrap_or(64)
    })
}

/// Run `f`, charging its wall time to `span`.
///
/// Nesting is allowed as long as the nested span belongs to a lower tier; a
/// span never subtracts its children, so overlapping spans within one tier
/// would double-count.
#[inline]
pub fn timed<T>(span: Span, f: impl FnOnce() -> T) -> T {
    if !enabled() {
        return f();
    }
    if device_spans() {
        // A span inside a recorded graph has no markers; it is not timed.
        let Some(start) = marker() else {
            return f();
        };
        let out = f();
        if let Some(end) = marker()
            && let Ok(mut pending) = PENDING.lock()
        {
            pending.push((span, start, end));
        }
        return out;
    }
    sync_span_device();
    let t0 = Instant::now();
    let out = f();
    sync_span_device();
    #[allow(clippy::cast_possible_truncation)]
    SPAN_NS[span as usize].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    out
}

/// Running totals for one kind of pass (decode or prefill).
#[derive(Default, Clone, Copy)]
struct Totals {
    passes: u64,
    tokens: u64,
    enqueue_ns: u64,
    wall_ns: u64,
    spans: [u64; NUM_SPANS],
}

static TOTALS: Mutex<[Totals; 2]> = Mutex::new([
    Totals {
        passes: 0,
        tokens: 0,
        enqueue_ns: 0,
        wall_ns: 0,
        spans: [0; NUM_SPANS],
    },
    Totals {
        passes: 0,
        tokens: 0,
        enqueue_ns: 0,
        wall_ns: 0,
        spans: [0; NUM_SPANS],
    },
]);

/// A forward pass being measured. Created by [`pass`], closed by
/// [`PassTimer::finish`].
pub struct PassTimer {
    start: Instant,
    seq_len: usize,
    spans_at_start: [u64; NUM_SPANS],
}

/// Begin timing a forward pass over `seq_len` tokens, or `None` when profiling
/// is off.
#[must_use]
pub fn pass(seq_len: usize, device: &Device) -> Option<PassTimer> {
    if !enabled() {
        return None;
    }
    if sync_spans() || device_spans() {
        if let Ok(mut dev) = SYNC_DEVICE.lock() {
            *dev = Some(device.clone());
        }
        let _ = device.synchronize();
    }
    Some(PassTimer {
        start: Instant::now(),
        seq_len,
        spans_at_start: std::array::from_fn(|i| SPAN_NS[i].load(Ordering::Relaxed)),
    })
}

impl PassTimer {
    /// Close the pass: record enqueue time, synchronize `device`, record wall
    /// time, and emit a summary every `CRANE_PROF_EVERY` passes of this kind.
    ///
    /// The sync is what separates submission cost from execution cost, so it is
    /// deliberate rather than incidental — it only ever runs under
    /// `CRANE_PROF`.
    pub fn finish(self, device: &Device) {
        let enqueue = self.start.elapsed();
        // A sync failure here is a profiling artifact, not a model error, and
        // the caller has no useful response to it — the pass itself succeeded.
        if let Err(e) = device.synchronize() {
            prof_log!("[crane-prof] device sync failed, dropping sample: {e}");
            return;
        }
        let wall = self.start.elapsed();
        if device_spans() && !resolve_markers() {
            static HINT: std::sync::Once = std::sync::Once::new();
            HINT.call_once(|| {
                prof_log!(
                    "[crane-prof] CRANE_PROF_DEVICE needs CANDLE_SYCL_PROFILE=1 for device timestamps"
                );
            });
        }

        // Decode is a single token; anything longer is a prefill (chunk).
        let kind = usize::from(self.seq_len > 1);
        let Ok(mut totals) = TOTALS.lock() else {
            return;
        };
        let t = &mut totals[kind];
        t.passes += 1;
        t.tokens += self.seq_len as u64;
        t.enqueue_ns += enqueue.as_nanos() as u64;
        t.wall_ns += wall.as_nanos() as u64;
        for ((total, span), start) in t.spans.iter_mut().zip(&SPAN_NS).zip(&self.spans_at_start) {
            *total += span.load(Ordering::Relaxed) - *start;
        }

        if t.passes % report_every() == 0 {
            let snapshot = *t;
            *t = Totals::default();
            drop(totals);
            report(kind, &snapshot);
        }
    }
}

/// Emit one window's summary, normalized per pass.
fn report(kind: usize, t: &Totals) {
    let label = if kind == 0 { "decode" } else { "prefill" };
    let per = |ns: u64| ns as f64 / t.passes as f64 / 1e6;
    let (enqueue, wall) = (per(t.enqueue_ns), per(t.wall_ns));
    let ratio = if wall > 0.0 {
        enqueue / wall * 100.0
    } else {
        0.0
    };

    let line = |range: std::ops::Range<usize>| {
        range
            .map(|i| format!("{} {:.2}", NAMES[i], per(t.spans[i])))
            .collect::<Vec<_>>()
            .join("  ")
    };
    let sum = |range: std::ops::Range<usize>| range.map(|i| per(t.spans[i])).sum::<f64>();

    prof_log!(
        "[crane-prof] {label} n={} tokens={} | enqueue {enqueue:.2} ms  wall {wall:.2} ms  \
         enqueue/wall {ratio:.0}%",
        t.passes,
        t.tokens,
    );
    prof_log!(
        "[crane-prof]   pass:  {} | sum {:.2} ms",
        line(TIER1),
        sum(TIER1)
    );
    prof_log!(
        "[crane-prof]   gdn:   {} | sum {:.2} ms",
        line(TIER2),
        sum(TIER2)
    );
    prof_log!(
        "[crane-prof]   recur: {} | sum {:.2} ms",
        line(TIER3),
        sum(TIER3)
    );
    prof_log!(
        "[crane-prof]   moe:   {} | sum {:.2} ms",
        line(TIER2_MOE),
        sum(TIER2_MOE)
    );
    prof_log!("[crane-prof]   moe_detail: {}", line(TIER3_MOE));
    prof_log!("[crane-prof]   moe_cpu_detail: {}", line(TIER3C_MOE));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With `CRANE_PROF` unset, `timed` must still return the closure's value
    /// and `pass` must hand back nothing to time.
    #[test]
    fn disabled_is_transparent() {
        assert!(
            !enabled(),
            "CRANE_PROF must be unset in the test environment"
        );
        assert_eq!(timed(Span::Embed, || 7), 7);
        assert!(pass(1, &candle_core::Device::Cpu).is_none());
        assert_eq!(SPAN_NS[Span::Embed as usize].load(Ordering::Relaxed), 0);
    }

    /// The five tiers must partition the span list exactly — a span left out
    /// of every tier would be recorded and never reported.
    #[test]
    fn tiers_cover_every_span() {
        assert_eq!(TIER1.start, 0);
        assert_eq!(TIER1.end, TIER2.start);
        assert_eq!(TIER2.end, TIER3.start);
        assert_eq!(TIER3.end, TIER2_MOE.start);
        assert_eq!(TIER2_MOE.end, TIER3_MOE.start);
        assert_eq!(TIER3_MOE.end, TIER3C_MOE.start);
        assert_eq!(TIER3C_MOE.end, NUM_SPANS);
        assert_eq!(NAMES.len(), NUM_SPANS);
    }
}
