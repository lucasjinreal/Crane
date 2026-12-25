//! Lock-free scratch worker pool for the NeuTTS Mini CPU hot paths.
//!
//! Worker threads spin on a generation counter for a while, then park on a
//! condvar; dispatch publishes a stack-borrowed closure, bumps the
//! generation once, and every participant (including the caller) steals
//! chunks off a shared atomic cursor. Unlike candle's generic barrier pool
//! there is no job mutex and no per-dispatch `unpark()` syscall on the hot
//! path — dispatch costs ~1–2 µs, which matters for the dozens of tiny
//! matmuls per decode step.
//!
//! Lifetime/safety: `execute_chunked` blocks until every worker has finished
//! the current generation before returning, so the closure reference stored
//! in the job descriptor is valid while any worker can read it. Nested
//! dispatches from a worker run inline.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

thread_local! {
    static IN_POOL: Cell<bool> = const { Cell::new(false) };
}

/// One unit of parallel work: `run(start, end)` processes items
/// `[start, end)` of the job's item space.
pub trait Job: Sync {
    fn run(&self, start: usize, end: usize);
}

type Tramp = unsafe fn(*const (), usize, usize);

#[derive(Clone, Copy)]
struct Desc {
    tramp: Tramp,
    data: *const (),
    items: usize,
    chunk: usize,
}

struct Shared {
    generation: AtomicU64,
    done: AtomicU64,
    next: AtomicU64,
    sleeping: AtomicUsize,
    desc: std::cell::UnsafeCell<Desc>,
    cv: Condvar,
    mtx: Mutex<u8>,
}

unsafe impl Sync for Shared {}

impl Shared {
    fn desc(&self) -> Desc {
        // SAFETY: the descriptor is written before the release bump of
        // `generation` and only read after the matching acquire load, while
        // the dispatcher keeps the previous generation live until every
        // worker has signalled `done`.
        unsafe { *self.desc.get() }
    }
}

const SPIN_LIMIT: u32 = 20_000;

unsafe fn trampoline<F: Fn(usize, usize) + Sync>(
    data: *const (),
    start: usize,
    end: usize,
) {
    let f = unsafe { &*(data as *const F) };
    f(start, end);
}

fn worker(shared: &'static Shared) {
    IN_POOL.with(|f| f.set(true));
    let mut last: u64 = 0;
    loop {
        let mut spins = 0u32;
        loop {
            let g = shared.generation.load(Ordering::Acquire);
            if g != last {
                last = g;
                break;
            }
            spins += 1;
            if spins < SPIN_LIMIT {
                std::hint::spin_loop();
            } else {
                shared.sleeping.fetch_add(1, Ordering::AcqRel);
                if shared.generation.load(Ordering::Acquire) == last {
                    let mut lk = shared.mtx.lock().unwrap_or_else(|e| e.into_inner());
                    while shared.generation.load(Ordering::Acquire) == last {
                        lk = shared.cv.wait(lk).unwrap_or_else(|e| e.into_inner());
                    }
                }
                shared.sleeping.fetch_sub(1, Ordering::AcqRel);
                let g = shared.generation.load(Ordering::Acquire);
                if g == last {
                    continue;
                }
                last = g;
                break;
            }
        }
        let d = shared.desc();
        loop {
            let start = shared.next.fetch_add(d.chunk as u64, Ordering::Relaxed) as usize;
            if start >= d.items {
                break;
            }
            let end = (start + d.chunk).min(d.items);
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                (d.tramp)(d.data, start, end)
            }));
            if r.is_err() {
                eprintln!("neutts pool worker panicked in chunk {start}..{end}");
            }
        }
        shared.done.fetch_add(1, Ordering::Release);
    }
}

fn execute_chunked_impl<F: Fn(usize, usize) + Sync>(
    items: usize,
    chunk: usize,
    f: F,
) {
    if items == 0 {
        return;
    }
    if IN_POOL.with(|f| f.get()) {
        f(0, items);
        return;
    }
    let shared = &pool().shared;
    let nworkers = pool().nworkers;
    if nworkers <= 1 {
        f(0, items);
        return;
    }
    let _guard = pool().disp.lock().unwrap_or_else(|e| e.into_inner());
    let chunk = chunk.max(1).min(items);
    unsafe {
        *shared.desc.get() = Desc {
            tramp: trampoline::<F>,
            data: &f as *const F as *const (),
            items,
            chunk,
        };
    }
    shared.next.store(0, Ordering::Relaxed);
    shared.done.store(0, Ordering::Release);
    shared.generation.fetch_add(1, Ordering::Release);
    if shared.sleeping.load(Ordering::Acquire) > 0 {
        let _lk = shared.mtx.lock().unwrap_or_else(|e| e.into_inner());
        shared.cv.notify_all();
    }
    loop {
        let start = shared.next.fetch_add(chunk as u64, Ordering::Relaxed) as usize;
        if start >= items {
            break;
        }
        let end = (start + chunk).min(items);
        f(start, end);
    }
    let target = (nworkers - 1) as u64;
    while shared.done.load(Ordering::Acquire) != target {
        std::hint::spin_loop();
    }
}

/// Run `f(start, end)` over disjoint chunks of `items` on the pool
/// (including the calling thread).
pub fn execute_chunked<F: Fn(usize, usize) + Sync>(items: usize, f: F) {
    if items == 0 {
        return;
    }
    let nthreads = number_of_threads();
    let chunk = items.div_ceil(nthreads * 8).max(1);
    execute_chunked_impl(items, chunk, f);
}

/// Run with an explicit chunk size (kept for the old `Job` API/bench).
pub fn execute_chunked_with_chunk<F: Fn(usize, usize) + Sync>(
    items: usize,
    chunk: usize,
    f: F,
) {
    execute_chunked_impl(items, chunk, f);
}

/// Number of pool participants including the calling thread.
pub fn number_of_threads() -> usize {
    pool().nworkers
}

pub struct Pool {
    shared: &'static Shared,
    nworkers: usize,
    disp: Mutex<()>,
}

impl Pool {
    pub fn threads(&self) -> usize {
        self.nworkers
    }

    pub fn run(&self, items: usize, chunk: usize, job: &dyn Job) {
        let items = items;
        let chunk = chunk.max(1);
        execute_chunked_with_chunk(items, chunk, move |lo, hi| job.run(lo, hi));
    }
}

/// Process-wide pool, sized from `CRANE_NEUTTS_POOL_THREADS` (default:
/// `min(available_parallelism, 12)`).
pub fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let nt = std::env::var("CRANE_NEUTTS_POOL_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .or_else(|| {
                std::env::var("RAYON_NUM_THREADS")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
            })
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|v| v.get())
                    .unwrap_or(4)
                    .min(8)
            })
            .clamp(1, 64);
        let shared: &'static Shared = Box::leak(Box::new(Shared {
            generation: AtomicU64::new(0),
            done: AtomicU64::new(0),
            next: AtomicU64::new(0),
            sleeping: AtomicUsize::new(0),
            desc: std::cell::UnsafeCell::new(Desc {
                tramp: trampoline::<fn(usize, usize)>,
                data: std::ptr::null(),
                items: 0,
                chunk: 1,
            }),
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
