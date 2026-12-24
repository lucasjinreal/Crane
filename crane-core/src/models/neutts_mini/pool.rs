//! Persistent spin-wait worker pool for the NeuTTS Mini CPU hot paths.
//!
//! ggml-style dispatch without per-call pool installation: worker threads
//! are spawned once and spin on a generation counter; the calling thread
//! publishes a job, bumps the generation, notifies condvar-sleeping workers,
//! then steals chunks alongside them. Dispatch overhead is ~1-2 µs instead
//! of the tens of µs a freshly-installed pool costs per call.
//!
//! Chunk stealing: workers pull `[start, start+chunk)` ranges off a shared
//! cursor until the item space is exhausted, so P/E-core asymmetry and
//! uneven items self-balance. The calling thread participates as one of the
//! workers (it is the one that already has the caches hot).
//!
//! Job lifetime: the dispatcher blocks until every worker has finished the
//! current generation before clearing the job slot, so the raw job pointer
//! held by workers is always valid while dereferenced.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

/// One unit of parallel work: `run(start, end)` processes items
/// `[start, end)` of the job's item space.
pub trait Job: Sync {
    fn run(&self, start: usize, end: usize);
}

/// Raw reference to a published job (dispatcher outlives every dereference).
#[derive(Clone, Copy)]
struct JobRef {
    job: *const dyn Job,
    items: usize,
    chunk: usize,
}

// SAFETY: the job pointer is only dereferenced by workers while a dispatch
// is in flight, and the dispatcher blocks until every worker has finished
// before clearing the slot or returning — so the pointee outlives all uses.
unsafe impl Send for JobRef {}

/// Erase the job reference's lifetime for the slot. SAFETY: `Pool::run`
/// blocks until every worker finished the generation before returning (and
/// before the caller's `job` borrow could end), so the pointee outlives all
/// worker dereferences.
unsafe fn erase_job<'a>(job: &'a dyn Job) -> *const dyn Job {
    std::mem::transmute(job)
}

struct Shared {
    /// Monotonic job generation; workers wait for it to change.
    generation: AtomicU64,
    /// Workers that finished the current generation.
    done: AtomicU64,
    /// Next unclaimed chunk index (work-stealing cursor), reset per dispatch.
    next: AtomicU64,
    /// Published job slot; written before `gen` is bumped (release).
    job: Mutex<Option<JobRef>>,
    /// Sleep queue for workers that spun long enough to park.
    cv: Condvar,
    mtx: Mutex<u8>,
}

/// Spins before parking on the condvar (~10-20 µs of `pause` iterations).
const SPIN_LIMIT: u32 = 20_000;

pub struct Pool {
    shared: &'static Shared,
    /// Total participants, including the calling thread.
    nworkers: usize,
    /// Serializes dispatches: exactly one job is published at a time, so
    /// workers never see a slot overwrite or mixed `done` counts. Uncontended
    /// in production (one caller thread); tests with concurrent callers take
    /// it in turn. **Jobs must not dispatch nested** (self-deadlock).
    disp: Mutex<()>,
}

fn worker(shared: &'static Shared) {
    let mut last: u64 = 0;
    loop {
        // Fast path: spin on the generation counter.
        let mut spins: u32 = 0;
        while shared.generation.load(Ordering::Acquire) == last {
            std::hint::spin_loop();
            spins += 1;
            if spins >= SPIN_LIMIT {
                // Slow path: park until the dispatcher notifies us.
                let lk = shared.mtx.lock().unwrap_or_else(|e| e.into_inner());
                let mut lk = lk;
                while shared.generation.load(Ordering::Acquire) == last {
                    lk = shared.cv.wait(lk).unwrap();
                }
                break;
            }
        }
        last = shared.generation.load(Ordering::Acquire);
        let jr = *shared
            .job
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .expect("job slot published before generation bump");
        loop {
            let start = shared.next.fetch_add(jr.chunk as u64, Ordering::Relaxed) as usize;
            if start >= jr.items {
                break;
            }
            let end = (start + jr.chunk).min(jr.items);
            // SAFETY: the dispatcher waits for `done == nworkers-1` before
            // clearing the slot or returning, so `jr.job` outlives this call.
            // A panicking job must still count as done, or the dispatcher
            // would spin forever on a dead worker.
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // SAFETY: see above.
                unsafe { (*jr.job).run(start, end) }
            }));
            if r.is_err() {
                eprintln!("neutts pool worker panicked in job chunk {start}..{end}");
            }
        }
        shared.done.fetch_add(1, Ordering::Release);
    }
}

impl Pool {
    /// Number of participating threads (workers + caller).
    pub fn threads(&self) -> usize {
        self.nworkers
    }

    /// Run `job` over `items` work items in `chunk`-sized stolen chunks,
    /// using every worker plus the calling thread.
    pub fn run(&self, items: usize, chunk: usize, job: &dyn Job) {
        // Recover from a poisoned lock (a panicking job must not wedge the
        // pool for the rest of the process).
        let _guard = self.disp.lock().unwrap_or_else(|e| e.into_inner());
        let s = self.shared;
        let chunk = chunk.max(1).min(items.max(1));
        *s.job.lock().unwrap_or_else(|e| e.into_inner()) = Some(JobRef {
            job: unsafe { erase_job(job) },
            items,
            chunk,
        });
        s.next.store(0, Ordering::Relaxed);
        s.done.store(0, Ordering::Release);
        s.generation.fetch_add(1, Ordering::Release);
        {
            // Wake parked workers (no-op when all are spinning).
            let _lk = s.mtx.lock().unwrap_or_else(|e| e.into_inner());
            s.cv.notify_all();
        }
        loop {
            let start = s.next.fetch_add(chunk as u64, Ordering::Relaxed) as usize;
            if start >= items {
                break;
            }
            let end = (start + chunk).min(items);
            job.run(start, end);
        }
        let target = (self.nworkers - 1).max(0) as u64;
        while s.done.load(Ordering::Acquire) != target {
            std::hint::spin_loop();
        }
        *s.job.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

/// Process-wide pool, sized from `CRANE_NEUTTS_POOL_THREADS` (default:
/// `min(available_parallelism, 12)`, matching the tuned CPU thread cap).
pub fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let nt = std::env::var("CRANE_NEUTTS_POOL_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|v| v.get())
                    .unwrap_or(4)
                    .min(12)
            })
            .clamp(1, 64);
        let shared: &'static Shared = Box::leak(Box::new(Shared {
            generation: AtomicU64::new(0),
            done: AtomicU64::new(0),
            next: AtomicU64::new(0),
            job: Mutex::new(None),
            cv: Condvar::new(),
            mtx: Mutex::new(0),
        }));
        for i in 1..nt {
            std::thread::Builder::new()
                .name(format!("neutts-pool-{i}"))
                .spawn(move || worker(shared))
                .expect("spawn neutts pool worker");
        }
        Pool {
            shared,
            nworkers: nt,
            disp: Mutex::new(()),
        }
    })
}