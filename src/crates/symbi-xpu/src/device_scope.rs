// =============================================================================
// device_scope.rs
//
// the device a closure runs on, restored on every exit. each gpu backend keeps the logical
// device bound on a thread in a thread-local cell and selects it in the runtime through its own
// `select` function; `scoped` binds `ord` for the closure and restores the previous device when
// the closure returns or unwinds, so a panic caught above it (a rejected stage the step
// transaction rolls back, a failed tile operation) leaves the caller's device bound.
// - selecting `ord` fails: panics before the closure runs, naming the device
// - restoring fails on a normal return: panics, naming both devices
// - restoring fails while unwinding: reports on stderr and leaves the unwinding panic the one that
//   propagates (a second panic during unwinding aborts the process)
// the thread-local cell holds the previous device after every exit, so the next device operation
// selects it again.
//
// usage (inside a backend):
//  pub fn with_device<R>(ord: i32, f: impl FnOnce() -> R) -> R {
//      device_scope::scoped(&CURRENT_DEVICE, select, ord, f)
//  }
// =============================================================================
#![cfg_attr(not(feature = "gpu"), allow(dead_code))]

use std::cell::Cell;
use std::thread::LocalKey;

/// run `f` with logical device `ord` selected through `select` and recorded in `current`,
/// restoring the previous device on return and on unwind
pub(crate) fn scoped<R>(current: &'static LocalKey<Cell<i32>>, select: fn(i32) -> Result<(), String>, ord: i32, f: impl FnOnce() -> R) -> R {
    let prev = current.with(Cell::get);
    if let Err(e) = select(ord) {
        panic!("with_device({ord}): selecting the device failed: {e}");
    }
    current.with(|c| c.set(ord));
    let _restore = Restore { current, select, prev, ord };
    f()
}

/// restores the previous device when the scope ends, however it ends
struct Restore {
    current: &'static LocalKey<Cell<i32>>,
    select: fn(i32) -> Result<(), String>,
    prev: i32,
    ord: i32,
}

impl Drop for Restore {
    fn drop(&mut self) {
        let restored = (self.select)(self.prev);
        self.current.with(|c| c.set(self.prev));
        if let Err(e) = restored {
            let message = format!("with_device({}): restoring device {} failed: {e}", self.ord, self.prev);
            if std::thread::panicking() {
                eprintln!("{message} (while unwinding a panic, which propagates)");
            } else {
                panic!("{message}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    thread_local! {
        // the logical device the scope records, and the device the stand-in runtime selected last
        static CURRENT: Cell<i32> = const { Cell::new(0) };
        static RUNTIME: Cell<i32> = const { Cell::new(0) };
        // a device the stand-in runtime refuses to select
        static REFUSED: Cell<i32> = const { Cell::new(-1) };
    }

    fn select(ord: i32) -> Result<(), String> {
        if REFUSED.with(Cell::get) == ord {
            return Err(format!("device {ord} refused"));
        }
        RUNTIME.with(|r| r.set(ord));
        Ok(())
    }

    fn with_device<R>(ord: i32, f: impl FnOnce() -> R) -> R {
        scoped(&CURRENT, select, ord, f)
    }

    fn bound() -> (i32, i32) {
        (CURRENT.with(Cell::get), RUNTIME.with(Cell::get))
    }

    fn reset() {
        CURRENT.with(|c| c.set(0));
        RUNTIME.with(|r| r.set(0));
        REFUSED.with(|r| r.set(-1));
    }

    #[test]
    fn a_normal_return_restores_the_callers_device() {
        reset();
        let inside = with_device(1, bound);
        assert_eq!(inside, (1, 1), "the closure ran on device 1");
        assert_eq!(bound(), (0, 0), "the caller's device after the scope");
    }

    #[test]
    fn nested_scopes_restore_each_enclosing_device() {
        reset();
        let seen = with_device(1, || {
            let inner = with_device(2, bound);
            (inner, bound())
        });
        assert_eq!(seen, ((2, 2), (1, 1)), "the inner scope ran on 2 and returned to 1");
        assert_eq!(bound(), (0, 0));
    }

    #[test]
    fn a_panic_restores_the_callers_device() {
        reset();
        let caught = catch_unwind(AssertUnwindSafe(|| with_device(1, || -> () { panic!("injected kernel failure") })));
        assert!(caught.is_err(), "the injected panic propagated");
        assert_eq!(bound(), (0, 0), "a caught failure left device 1 selected");
    }

    #[test]
    fn a_panic_in_a_nested_scope_restores_every_enclosing_device() {
        reset();
        let caught = catch_unwind(AssertUnwindSafe(|| with_device(1, || with_device(2, || -> () { panic!("injected kernel failure") }))));
        assert!(caught.is_err());
        assert_eq!(bound(), (0, 0));
        // a panic caught inside the outer scope leaves the outer device bound there
        let inside = with_device(1, || {
            let _ = catch_unwind(AssertUnwindSafe(|| with_device(2, || -> () { panic!("injected kernel failure") })));
            bound()
        });
        assert_eq!(inside, (1, 1), "the outer scope's device after a caught inner failure");
        assert_eq!(bound(), (0, 0));
    }

    #[test]
    fn a_failed_selection_panics_before_the_closure_runs() {
        reset();
        REFUSED.with(|r| r.set(3));
        let mut ran = false;
        let caught = catch_unwind(AssertUnwindSafe(|| with_device(3, || ran = true)));
        let message = *caught.expect_err("selecting a refused device panics").downcast::<String>().expect("a formatted message");
        assert!(message.contains("selecting the device failed") && message.contains("device 3 refused"), "{message}");
        assert!(!ran, "the closure ran on a device that was never selected");
        assert_eq!(bound(), (0, 0));
    }

    #[test]
    fn a_failed_restore_on_a_normal_return_panics_and_names_both_devices() {
        reset();
        // the caller stands on device 4, which the runtime refuses to select again
        CURRENT.with(|c| c.set(4));
        RUNTIME.with(|r| r.set(4));
        REFUSED.with(|r| r.set(4));
        let caught = catch_unwind(AssertUnwindSafe(|| with_device(1, || 7)));
        let message = *caught.expect_err("a failed restore panics").downcast::<String>().expect("a formatted message");
        assert!(message.contains("with_device(1): restoring device 4 failed"), "{message}");
        assert_eq!(CURRENT.with(Cell::get), 4, "the recorded device is the caller's");
    }

    #[test]
    fn a_failed_restore_while_unwinding_keeps_the_original_panic() {
        reset();
        CURRENT.with(|c| c.set(4));
        RUNTIME.with(|r| r.set(4));
        REFUSED.with(|r| r.set(4));
        // a second panic during unwinding would abort the test process; reaching the assertion
        // shows the scope reported the failure without one
        let caught = catch_unwind(AssertUnwindSafe(|| with_device(1, || -> () { panic!("the original failure") })));
        let message = *caught.expect_err("the closure's panic propagates").downcast::<&str>().expect("the closure's own message");
        assert_eq!(message, "the original failure");
        assert_eq!(CURRENT.with(Cell::get), 4, "the recorded device is the caller's");
    }
}
