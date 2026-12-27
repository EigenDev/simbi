// =============================================================================
// fusion.rs
//
// inspect adjacent independent kernels within one launch context. each window
// carries the structural admission decision used by the graph splice.
// usage:
//   let windows = composition.fusion_windows();
// =============================================================================

use super::{Composition, Form};
use crate::gv::{FusionError, KernelProgram, check_fusion};
use symbi_abi::SweepAxis;

/// two parallel leaves in manifest order. a successful check permits the
/// splice attempt. windows may overlap, so selection belongs to the caller.
#[derive(Debug)]
pub struct FusionWindow<'a> {
    pub first: &'a KernelProgram,
    pub second: &'a KernelProgram,
    pub sweep: Option<SweepAxis>,
    pub admission: Result<(), FusionError>,
}

impl FusionWindow<'_> {
    /// materialize one candidate and retain the original plan for comparison.
    /// the enclosing window supplies the sweep for a directional launch.
    pub fn fuse(&self) -> Result<KernelProgram, FusionError> {
        self.admission.clone()?;
        crate::gv::try_fuse(self.first.clone(), self.second.clone())
    }
}

impl Composition {
    /// enumerate local opportunities in semantic order. each sequential
    /// boundary and each change of sweep closes the preceding window.
    pub fn fusion_windows(&self) -> Vec<FusionWindow<'_>> {
        let mut windows = Vec::new();
        self.collect_windows(&mut windows);
        windows
    }

    fn collect_windows<'a>(&'a self, windows: &mut Vec<FusionWindow<'a>>) {
        match &self.form {
            Form::Leaf { .. } => {}
            Form::Sequential(parts) => {
                for part in parts {
                    part.collect_windows(windows);
                }
            }
            Form::Parallel(parts) => {
                let mut previous = None;
                for part in parts {
                    if let Form::Leaf { program, sweep, .. } = &part.form {
                        if let Some((first, axis)) = previous
                            && axis == *sweep
                        {
                            windows.push(FusionWindow {
                                first,
                                second: program,
                                sweep: *sweep,
                                admission: check_fusion(first, program),
                            });
                        }
                        previous = Some((program, *sweep));
                    } else {
                        previous = None;
                        part.collect_windows(windows);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{KernelWrite, trace_kernel_for_domain};
    use symbi_algebra::{Space, domain};

    fn scale(output: &str, size: isize) -> KernelProgram {
        let cells = domain([
            Space {
                name: "i",
                lo: 0,
                hi: size,
            },
            Space {
                name: "j",
                lo: 0,
                hi: 8,
            },
        ]);
        trace_kernel_for_domain(&cells, |cx| {
            let scaled = cx.field("rho", "state.density") * cx.lit(2.0);
            vec![KernelWrite::new(output, output, scaled.node())]
        })
    }

    #[test]
    fn only_parallel_siblings_share_a_window() {
        let pair = scale("a", 8).parallel(scale("b", 8)).unwrap();
        let chain = scale("c", 8).then(pair).then(scale("d", 8));
        let group = scale("left", 8)
            .parallel(chain)
            .unwrap()
            .parallel(scale("right", 8))
            .unwrap();
        let windows = group.fusion_windows();
        assert_eq!(windows.len(), 1);
        let pair = &windows[0];
        assert!(pair.admission.is_ok());
        let fused = pair.fuse().unwrap();
        assert_eq!(fused.kernel().field_inputs().len(), 1);
        assert_eq!(
            fused
                .writes()
                .iter()
                .map(|w| w.key.as_str())
                .collect::<Vec<_>>(),
            ["a", "b"]
        );
        assert_eq!(group.programs().len(), 6);
    }

    #[test]
    fn a_launch_uses_one_sweep_and_one_domain() {
        let x = SweepAxis::new(0, 2);
        let y = SweepAxis::new(1, 2);
        let group = Composition::sweep(scale("a", 8), x)
            .parallel(Composition::sweep(scale("b", 8), y))
            .unwrap()
            .parallel(Composition::sweep(scale("c", 4), y))
            .unwrap();
        let windows = group.fusion_windows();
        assert_eq!(windows.len(), 1);
        assert_eq!(windows[0].sweep, Some(y));
        assert!(matches!(
            windows[0].admission,
            Err(FusionError::GradeMismatch { .. })
        ));
        let result = windows[0].fuse();
        assert!(matches!(result, Err(FusionError::GradeMismatch { .. })));
    }
}
