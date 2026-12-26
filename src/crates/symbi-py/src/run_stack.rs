// =============================================================================
// run_stack.rs
//
// size the stack that hosts a solver run.
//
// usage:
//   use crate::run_stack::on_run_stack;
// =============================================================================

/// the stack a run executes on: the dispatch onto a run's monomorphized driver holds every
/// driver's state in one frame, about 12 MB optimized and over 100 MB unoptimized, past the 8 MiB
/// a python main thread is commonly given. the reservation is virtual; a run commits the pages its
/// frames touch
const RUN_STACK_BYTES: usize = 512 * 1024 * 1024;

/// run `f` on a thread with `RUN_STACK_BYTES` of stack, worker 0 of a thread pool that lives for
/// this run, the caller blocked until it returns; a panic on that thread resumes on the caller.
/// the run's kernels are dispatched from that thread, which starts each dispatch itself while
/// the pool's other threads share it. the projection ledger the run booked on its thread becomes
/// the caller's, where `projection_ledger_report` reads it
pub(super) fn on_run_stack<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    let (value, (attempted, accepted)) =
        symbi::symbi_exec::policy::march_in_own_pool("simbi-run", RUN_STACK_BYTES, || {
            (f(), symbi_sim::projection_ledger::ledger_report())
        });
    symbi_sim::projection_ledger::ledger_adopt(attempted, accepted);
    value
}

#[cfg(test)]
mod run_stack_tests {
    use super::on_run_stack;
    use symbi_sim::projection_ledger::{self, ProjectionReceipt};

    /// the projection ledger a run books on its own thread is the one `projection_ledger_report`
    /// reads on the caller once the run returns
    #[test]
    fn the_caller_reads_the_projection_ledger_the_run_booked() {
        projection_ledger::ledger_reset();
        on_run_stack(|| {
            let scope = projection_ledger::open_scope();
            let mut receipt = ProjectionReceipt::empty();
            receipt.fired = true;
            receipt.projected_cells = 3;
            receipt.min_theta = 0.25;
            projection_ledger::record(&receipt, 1.0);
            projection_ledger::step_commit();
            drop(scope);
        });
        let (attempted, accepted) = projection_ledger::ledger_report();
        assert_eq!((attempted.passes_fired, attempted.projected_cells), (1, 3));
        assert_eq!(
            (
                accepted.passes_fired,
                accepted.projected_cells,
                accepted.min_theta
            ),
            (1, 3, 0.25)
        );
    }

    /// a panic on the run thread resumes on the caller with its own payload
    #[test]
    fn a_panic_on_the_run_thread_resumes_on_the_caller() {
        let caught = std::panic::catch_unwind(|| on_run_stack(|| panic!("the run failed")));
        let payload = caught.expect_err("the panic reached the caller");
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"the run failed"));
    }

    /// the run executes on worker 0 of its own pool, and the pool ends with the run: its
    /// threads have ended and its registry is freed when the run returns and when it panics
    #[test]
    fn the_pool_of_a_run_ends_with_the_run() {
        use symbi::symbi_exec::policy::{own_pool_threads, own_pools};
        assert!(
            std::env::var("SYMBI_RUN_POOL").is_err(),
            "the switch is set; the gate would test nothing"
        );
        use symbi::symbi_exec::policy::pool_of_caller;
        let inside = on_run_stack(|| {
            (
                pool_of_caller().1,
                std::thread::current().name().map(str::to_owned),
            )
        });
        assert_eq!(inside, (true, Some("simbi-run".to_owned())));
        let _ = std::panic::catch_unwind(|| on_run_stack(|| panic!("the run failed")));
        // the other tests of this module run concurrently and each ends its own pool: the
        // counts reach zero once all of them have returned
        let start = std::time::Instant::now();
        while (own_pools(), own_pool_threads()) != (0, 0) {
            assert!(
                start.elapsed().as_secs() < 30,
                "{} pools and {} of their threads outlive their runs",
                own_pools(),
                own_pool_threads()
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
}
