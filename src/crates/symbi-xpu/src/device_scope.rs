// =============================================================================
// device_scope.rs
//
// owns the logical device on the calling thread. each backend supplies its runtime
// selector. the previous binding is restored on return and on unwind. selection
// failure stops the closure. restore failure reports both ordinals and preserves
// a panic already in flight.
//
// usage:
//  with_device(ord, run_tile);
// =============================================================================
#![cfg_attr(not(feature = "gpu"), allow(dead_code))]

use std::cell::Cell;

/// number of logical device slots for contexts, dispatchers and reduction scratch.
pub const MAX_GPUS: usize = 16;

thread_local! {
    static CURRENT: Cell<i32> = const { Cell::new(0) };
}

/// logical device bound on the calling thread.
pub fn current_device() -> i32 {
    CURRENT.get()
}

/// logical ordinals retain independent resources when they share a physical GPU.
pub(crate) fn current_slot<T>(slots: &[T; MAX_GPUS]) -> &T {
    &slots[current_device() as usize]
}

pub(crate) fn physical_device(ord: i32, count: i32) -> i32 {
    if count > 0 { ord % count } else { 0 }
}

/// bind a logical device for the dynamic extent of the closure.
#[cfg(feature = "gpu")]
pub fn with_device<R>(ord: i32, f: impl FnOnce() -> R) -> R {
    scoped(crate::gpu_backend::select_device, ord, f)
}

fn scoped<R>(select: fn(i32) -> Result<(), String>, ord: i32, f: impl FnOnce() -> R) -> R {
    let prev = current_device();
    if let Err(e) = select(ord) {
        panic!("with_device({ord}): selecting the device failed: {e}");
    }
    CURRENT.set(ord);
    let _restore = Restore { select, prev, ord };
    f()
}

/// restores the previous device when the scope ends, however it ends
struct Restore {
    select: fn(i32) -> Result<(), String>,
    prev: i32,
    ord: i32,
}

impl Drop for Restore {
    fn drop(&mut self) {
        let restored = (self.select)(self.prev);
        CURRENT.set(self.prev);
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
        scoped(select, ord, f)
    }

    fn bound() -> (i32, i32) {
        (current_device(), RUNTIME.with(Cell::get))
    }

    fn reset() {
        CURRENT.with(|c| c.set(0));
        RUNTIME.with(|r| r.set(0));
        REFUSED.with(|r| r.set(-1));
    }

    #[test]
    fn logical_slots_follow_the_thread_even_on_a_shared_gpu() {
        reset();
        let slots: [usize; MAX_GPUS] = std::array::from_fn(|ii| ii);
        assert_eq!(physical_device(3, 2), physical_device(1, 2));
        assert_eq!(physical_device(3, 2), 1);
        assert_eq!(physical_device(3, 0), 0);
        with_device(3, || {
            assert_eq!(*current_slot(&slots), 3);
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    assert_eq!(*current_slot(&slots), 0);
                    with_device(1, || assert_eq!(*current_slot(&slots), 1));
                    assert_eq!(*current_slot(&slots), 0);
                });
            });
            let failed = catch_unwind(|| with_device(1, || {
                assert_eq!(*current_slot(&slots), 1);
                panic!("tile failed");
            }));
            let reason = failed.unwrap_err();
            assert_eq!(reason.downcast_ref::<&str>(), Some(&"tile failed"));
            assert_eq!(*current_slot(&slots), 3);
        });
        assert_eq!(*current_slot(&slots), 0);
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
        assert_eq!(current_device(), 4, "the recorded device is the caller's");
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
        assert_eq!(current_device(), 4, "the recorded device is the caller's");
    }
}
