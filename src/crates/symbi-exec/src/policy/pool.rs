// =============================================================================
// pool.rs
//
// owns the march thread pool and the dynamic scope of a tile task on a worker.
// nested tasks restore the surrounding task on return and during unwinding.
//
// usage:
//  march_in_own_pool(name, stack_bytes, || tasks_together(count, run_tile));
// =============================================================================

// the pools of `march_in_own_pool` whose registry is alive, and the threads they have started
// and not yet ended, over the process
static OWN_POOLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static OWN_POOL_THREADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// counts one live pool from its creation to its drop. a pool's start handler owns one, so the
/// count falls when the pool's registry is freed
struct PoolMark;

impl PoolMark {
    fn new() -> Self {
        OWN_POOLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        PoolMark
    }
}

impl Drop for PoolMark {
    fn drop(&mut self) {
        OWN_POOLS.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// run `f` on worker 0 of a thread pool built for this call, the caller blocked until it
/// returns: a parallel region `f` opens starts on its own thread at once and the pool's other
/// threads take what it splits off. a thread outside every pool hands each region to the global
/// pool and sleeps until the region completes, two thread wake-ups per region whatever its
/// size, which a march of many small dispatches pays on each.
///
/// worker 0 is named `name` and has `stack_bytes` of stack; the other threads have the default
/// stack. the pool has the default thread count, `RAYON_NUM_THREADS` when that is set. `f` runs
/// start to end on the one thread, so the thread-local state it books stays readable inside it.
/// a panic in `f` resumes on the caller with its payload. on either exit every thread of the
/// pool has ended and the pool's registry is freed by the time this returns.
///
/// `SYMBI_RUN_POOL=off` runs `f` on a lone thread of the same name and stack, outside every
/// pool, an A/B switch for measurements.
pub fn march_in_own_pool<T: Send>(name: &str, stack_bytes: usize, f: impl FnOnce() -> T + Send) -> T {
    use std::sync::atomic::Ordering::Relaxed;
    if std::env::var("SYMBI_RUN_POOL").is_ok_and(|v| v.eq_ignore_ascii_case("off")) {
        return std::thread::scope(|scope| {
            let lone = std::thread::Builder::new()
                .name(name.into())
                .stack_size(stack_bytes)
                .spawn_scoped(scope, f)
                .expect("the march thread starts");
            match lone.join() {
                Ok(value) => value,
                Err(payload) => std::panic::resume_unwind(payload),
            }
        });
    }
    let march = std::sync::Mutex::new(Some(f));
    // the scope joins every thread of the pool after the pool is dropped, on return and on unwind
    std::thread::scope(|scope| {
        let mark = PoolMark::new();
        let pool = rayon::ThreadPoolBuilder::new()
            .spawn_handler(|worker| {
                let mut thread = std::thread::Builder::new();
                if worker.index() == 0 {
                    thread = thread.name(name.into()).stack_size(stack_bytes);
                }
                thread.spawn_scoped(scope, || worker.run()).map(|_| ())
            })
            .start_handler(move |_| {
                let _owned_by_the_registry = &mark;
                OWN_POOL_THREADS.fetch_add(1, Relaxed);
            })
            .exit_handler(|_| {
                OWN_POOL_THREADS.fetch_sub(1, Relaxed);
            })
            .build()
            .expect("the march pool starts");
        // every worker answers the broadcast and worker 0 alone takes the march
        let mut answers = pool.broadcast(|worker| {
            if worker.index() != 0 {
                return None;
            }
            let f = march.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).take();
            f.map(|f| f())
        });
        answers.swap_remove(0).expect("worker 0 ran the march")
    })
}

/// the pools of `march_in_own_pool` whose registry is alive, over the process
pub fn own_pools() -> usize {
    OWN_POOLS.load(std::sync::atomic::Ordering::Relaxed)
}

/// the threads the pools of `march_in_own_pool` have started and not yet ended, over the process
pub fn own_pool_threads() -> usize {
    OWN_POOL_THREADS.load(std::sync::atomic::Ordering::Relaxed)
}

/// the threads of the pool a parallel region opened on the calling thread runs in, and whether
/// the calling thread is one of them
pub fn pool_of_caller() -> (usize, bool) {
    (rayon::current_num_threads(), rayon::current_thread_index().is_some())
}

thread_local! {
    // set on a pool thread while it runs one task of `tasks_together`
    static ONE_TASK_PER_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn in_tile_task() -> bool {
    ONE_TASK_PER_THREAD.get()
}

struct TaskScope(bool);

impl Drop for TaskScope {
    fn drop(&mut self) {
        ONE_TASK_PER_THREAD.set(self.0);
    }
}

fn with_tile_policy<T>(task: impl FnOnce() -> T) -> T {
    let _scope = TaskScope(ONE_TASK_PER_THREAD.replace(true));
    task()
}

/// prepare a launch in the same pool and block policy used for concurrent tiles.
pub fn on_tile_thread<T: Send>(task: impl FnOnce() -> T + Send) -> T {
    rayon::scope(|_| with_tile_policy(task))
}

/// run `task(k)` for every `k` below `n`, one task to a pool thread at a time, and return when
/// all have. a host dispatch a task makes over a window the block policy keeps whole runs as one
/// serial block on the task's own thread, so the tasks are the parallel units; a window the
/// policy tiles is still split across the pool's idle threads. each output cell is computed once
/// either way, the same bits as the dispatch made outside a task.
pub fn tasks_together(n: usize, task: impl Fn(usize) + Sync) {
    use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
    (0..n).into_par_iter().with_max_len(1).for_each(|kk| {
        with_tile_policy(|| task(kk));
    });
}

#[cfg(test)]
mod own_pool_tests {
    use super::{march_in_own_pool, own_pool_threads, own_pools, pool_of_caller};
    use rayon::iter::{IntoParallelIterator, ParallelIterator};
    use std::sync::Mutex;

    const STACK: usize = 64 * 1024 * 1024;
    // the gauges are process-wide: one march at a time reads them
    static ONE_MARCH: Mutex<()> = Mutex::new(());

    /// recurse until the frames below `top` hold `want` bytes of stack, and return the bytes held
    #[inline(never)]
    fn descend(want: usize, top: usize) -> usize {
        let frame = std::hint::black_box([0u8; 1024]);
        let held = top.abs_diff(frame.as_ptr() as usize);
        if held >= want { held } else { descend(want, top) + (frame[0] as usize) }
    }

    /// the march runs on worker 0 of a pool of its own, on the named thread with the requested
    /// stack, and its regions use the pool's threads; when the march returns, the pool's
    /// threads have ended and its registry is freed, run after run
    #[test]
    fn a_march_runs_on_worker_0_of_a_pool_that_ends_with_it() {
        let _one = ONE_MARCH.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        assert!(std::env::var("SYMBI_RUN_POOL").is_err(), "the switch is set; the gate would test nothing");
        assert_eq!((own_pools(), own_pool_threads()), (0, 0));
        assert_eq!(pool_of_caller().1, false, "the test thread starts outside every pool");
        let caller = std::thread::current().id();
        for _ in 0..8 {
            let (threads, sum, deep) = march_in_own_pool("the-march", STACK, || {
                assert_ne!(std::thread::current().id(), caller);
                assert_eq!(std::thread::current().name(), Some("the-march"));
                assert_eq!(rayon::current_thread_index(), Some(0), "the march is worker 0 of its pool");
                let (threads, inside) = pool_of_caller();
                assert!(inside);
                // the registry is alive and every thread of the pool starts
                assert_eq!(own_pools(), 1);
                let start = std::time::Instant::now();
                while own_pool_threads() != threads {
                    assert!(start.elapsed().as_secs() < 10, "{} of the pool's {threads} threads started", own_pool_threads());
                    std::thread::yield_now();
                }
                // 48 MiB of frames fit the march thread's stack, past the default of any thread
                let top = 0u8;
                let deep = descend(48 * 1024 * 1024, &top as *const u8 as usize);
                // a region opened here runs in this pool: every index is seen once
                let sum: u64 = (0..10_000u64).into_par_iter().map(|ii| ii * ii).sum();
                (threads, sum, deep)
            });
            assert!(threads >= 1);
            assert!(deep >= 48 * 1024 * 1024, "the march reached {deep} bytes of stack");
            assert_eq!(sum, (0..10_000u64).map(|ii| ii * ii).sum::<u64>());
            assert_eq!(own_pool_threads(), 0, "threads of a returned march's pool are still alive");
            assert_eq!(own_pools(), 0, "the registry of a returned march's pool is still held");
            assert_eq!(pool_of_caller().1, false, "the caller stays outside every pool");
        }
    }

    /// a panic in the march resumes on the caller with its payload, the pool's threads ended
    /// and its registry freed
    #[test]
    fn a_march_that_panics_leaves_no_pool_behind() {
        let _one = ONE_MARCH.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        assert!(std::env::var("SYMBI_RUN_POOL").is_err(), "the switch is set; the gate would test nothing");
        for _ in 0..8 {
            let caught = std::panic::catch_unwind(|| {
                march_in_own_pool("the-march", STACK, || {
                    assert_eq!((own_pools(), rayon::current_thread_index()), (1, Some(0)));
                    // a region is open on the pool's other threads when the march fails
                    (0..10_000u64).into_par_iter().for_each(|ii| {
                        if ii == 7_777 {
                            std::panic::panic_any("the march failed");
                        }
                    });
                })
            });
            let payload = caught.expect_err("the panic reached the caller");
            assert_eq!(payload.downcast_ref::<&str>(), Some(&"the march failed"));
            assert_eq!(own_pool_threads(), 0, "threads of a failed march's pool are still alive");
            assert_eq!(own_pools(), 0, "the registry of a failed march's pool is still held");
        }
    }

    /// a march started from a worker of another pool runs in a pool of its own, and that
    /// worker is back in its pool when the march returns
    #[test]
    fn a_march_started_inside_another_pool_takes_its_own() {
        let _one = ONE_MARCH.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let outer = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let (inner, after) = outer.install(|| {
            let inner = march_in_own_pool("the-march", STACK, || (rayon::current_thread_index(), own_pools()));
            (inner, pool_of_caller())
        });
        assert_eq!(inner, (Some(0), 1));
        assert_eq!(after, (2, true));
        assert_eq!((own_pools(), own_pool_threads()), (0, 0));
    }
}

/// keep the network endpoint on its owner while a pool task reads local data.
/// both calls finish before the owner can scatter received values, including
/// when polling returns an error.
pub fn while_polling<T>(work: impl FnOnce() + Send, poll: impl FnOnce() -> T) -> T {
    rayon::in_place_scope(|scope| {
        scope.spawn(move |_| work());
        poll()
    })
}
