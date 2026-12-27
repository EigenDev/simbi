// =============================================================================
// dependencies.rs
//
// lower the field effects of one scalar sweep to the halo needed on entry.
// the logical output may replace the resident field through a buffer swap.
// the other inputs are borrowed cell values.
//
// usage:
//   let pass = Pass::lower::<1>(program.effects())?;
// =============================================================================

use symbi_ir::{AxisReach, Effects, FieldBind, ReadFootprint};

pub(super) fn resident() -> FieldBind {
    FieldBind::user("current")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Pass {
    pub radius: usize,
    replaces: bool,
}

impl Pass {
    pub(super) fn lower<const D: usize>(effects: &Effects) -> Result<Self, String> {
        let mut radius = 0;
        let resident = resident();
        for (field, footprint) in effects.reads() {
            let width = match footprint {
                ReadFootprint::Point => continue,
                ReadFootprint::Bounded(window) if window.0.len() == D => {
                    let mut max = 0;
                    for axis in &window.0 {
                        let AxisReach::Bounded(n) = axis else {
                            return Err(format!("unbounded axis on {field:?}"));
                        };
                        max = max.max(*n as usize);
                    }
                    max
                }
                _ => return Err(format!("expected a bounded {D}D read of {field:?}")),
            };
            if width > 0 && *field != resident {
                return Err(format!("neighbor read of a cell-only input {field:?}"));
            }
            radius = radius.max(width);
        }
        Ok(Self {
            radius,
            replaces: effects.writes().any(|field| *field == resident),
        })
    }
}

/// each exchange fills the whole allocated width. readers of the same
/// version share that exchange until an operator overwrites the field.
#[derive(Default)]
pub(super) struct Halo {
    current: bool,
}

impl Halo {
    pub fn invalidate(&mut self) {
        self.current = false;
    }

    pub fn begin(&mut self, pass: Pass) -> bool {
        let exchange = pass.radius != 0 && !self.current;
        self.current = (self.current || exchange) && !pass.replaces;
        exchange
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symbi_ir::{AnalyzedKernelProgram, KernelWrite, Reach, trace_kernel};

    fn read(offset: i32, destination: &str) -> Pass {
        let op = AnalyzedKernelProgram::analyze(trace_kernel(|cx| {
            let value = cx.field_shifted("x", FieldBind::user("current"), 1, 0, offset);
            vec![KernelWrite::new(
                "out",
                FieldBind::user(destination),
                value.node(),
            )]
        }));
        Pass::lower::<1>(op.effects()).unwrap()
    }

    #[test]
    fn writes_split_versions_and_point_reads_preserve_the_halo() {
        let point = read(0, "output");
        let left = read(-1, "output");
        let far = read(3, "output");
        let update = read(1, "current");
        let local = read(0, "current");
        let passes = [point, left, point, far, update, far, local, point, left];
        assert_eq!(passes.map(|p| p.radius), [0, 1, 0, 3, 1, 3, 0, 0, 1]);
        let mut state = Halo::default();
        assert_eq!(
            passes.map(|p| state.begin(p)),
            [false, true, false, false, false, true, false, false, true]
        );
        assert!(!state.begin(left));
        state.invalidate();
        assert!(state.begin(left));
    }

    #[test]
    fn admission_requires_a_bounded_window_on_resident_storage() {
        let test =
            |name, fp| Pass::lower::<1>(&Effects::normalized([(FieldBind::user(name), fp)], []));
        let shift = ReadFootprint::Bounded(Reach(vec![AxisReach::Bounded(1)]));
        assert!(test("entry", ReadFootprint::Point).is_ok());
        assert!(test("entry", shift.clone()).is_err());
        assert!(test("current", shift).is_ok());
        assert!(test("current", ReadFootprint::Unbounded).is_err());
        assert!(
            test(
                "current",
                ReadFootprint::Bounded(Reach(vec![AxisReach::Unbounded]))
            )
            .is_err()
        );
        assert!(
            test(
                "current",
                ReadFootprint::Bounded(Reach(vec![AxisReach::Bounded(1); 2]))
            )
            .is_err()
        );
    }
}
