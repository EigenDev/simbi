// =============================================================================
// two_temperature.rs
//
// two thermal reservoirs at fixed volume. the gas stores total thermal
// and electron energy densities. escaped radiation accumulates separately.
//
// usage:
//   let step = rk2(rates(1.0, 3.0, 0.75, |electrons| electrons));
//   let next = step(initial, dt);
// =============================================================================

//! fixed-volume thermal energy densities and radiative losses.

use super::{LocalState, Scalar};

#[derive(Clone, Copy, Debug)]
pub struct Thermal<S> {
    pub total: S,
    pub electrons: S,
}

impl<S: Scalar> Thermal<S> {
    pub fn ions(self) -> S {
        self.total - self.electrons
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Budget<S> {
    pub gas: Thermal<S>,
    pub escaped: S,
}

impl Budget<f64> {
    /// both species and the cumulative emitted energy are finite and nonnegative.
    pub fn admissible(self) -> bool {
        [
            self.gas.total,
            self.gas.electrons,
            self.gas.ions(),
            self.escaped,
        ]
        .into_iter()
        .all(|energy| energy.is_finite() && energy >= 0.0)
    }
}

/// power per volume. positive exchange heats electrons, positive radiation leaves the gas.
#[derive(Clone, Copy, Debug)]
pub struct Transfers<S> {
    pub exchange: S,
    pub radiation: S,
}

/// the caller supplies positive heat capacities per volume, nonnegative
/// conductance and a nonnegative loss law evaluated on electron energy.
/// [Budget::admissible] checks state values. the coefficients are caller inputs.
///
/// ```
/// use symbi::reaction::{try_rk2, two_temperature::{Budget, Thermal, rates}};
/// let entry = Budget { gas: Thermal { total: 12.0, electrons: 1.0 }, escaped: 0.0 };
/// let rate = rates(1.0, 3.0, 0.75, |e| e);
/// let next = try_rk2(rate, Budget::admissible)(entry, 0.5).unwrap();
/// assert_eq!(next.gas.electrons, 1.21875);
/// assert_eq!(next.gas.ions(), 10.15625);
/// assert_eq!(next.escaped, 0.625);
/// ```
pub fn rates<S: Scalar>(
    ce: S,
    ci: S,
    conductance: S,
    loss: impl Fn(S) -> S,
) -> impl Fn(Budget<S>) -> Transfers<S> {
    move |stage| {
        let gas = stage.gas;
        let te = gas.electrons / ce;
        let ti = gas.ions() / ci;
        Transfers {
            exchange: conductance * (ti - te),
            radiation: loss(gas.electrons),
        }
    }
}

impl<S: Scalar> LocalState for Budget<S> {
    type Scalar = S;
    type Rate = Transfers<S>;

    fn advance(self, dt: S, rate: Transfers<S>) -> Self {
        let escaped = dt * rate.radiation;
        Self {
            gas: Thermal {
                total: self.gas.total - escaped,
                electrons: self.gas.electrons + (dt * rate.exchange - escaped),
            },
            escaped: self.escaped + escaped,
        }
    }

    fn blend(self, other: Self, combine: impl Fn(S, S) -> S) -> Self {
        Self {
            gas: Thermal {
                total: combine(self.gas.total, other.gas.total),
                electrons: combine(self.gas.electrons, other.gas.electrons),
            },
            escaped: combine(self.escaped, other.escaped),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reaction::{rk2, try_rk2};
    use symbi_ir::{AnalyzedKernelProgram, FieldBind, KernelWrite, ReadFootprint, trace_kernel};

    #[test]
    fn a_single_precision_step_accounts_for_both_transfers() {
        let entry = Budget {
            gas: Thermal {
                total: 12.0_f32,
                electrons: 1.0,
            },
            escaped: 0.25,
        };
        let next = rk2(rates(1.0, 3.0, 0.75, |e| e))(entry, 0.5);
        assert_eq!(next.gas.electrons, 1.21875);
        assert_eq!(next.gas.ions(), 10.15625);
        assert_eq!(next.escaped, 0.875);
    }

    #[test]
    fn one_local_kernel_advances_three_columns_like_individual_parcels() {
        let program = AnalyzedKernelProgram::analyze(trace_kernel(|cx| {
            let entry = Budget {
                gas: Thermal {
                    total: cx.field("total", FieldBind::user("total")),
                    electrons: cx.field("electrons", FieldBind::user("electrons")),
                },
                escaped: cx.field("escaped", FieldBind::user("escaped")),
            };
            let rate = rates(cx.scalar("ce"), cx.scalar("ci"), cx.scalar("k"), |e| e);
            let next = rk2(rate)(entry, cx.scalar("dt"));
            [
                ("gas_out", next.gas.total),
                ("electrons_out", next.gas.electrons),
                ("escaped_out", next.escaped),
            ]
            .map(|(name, value)| KernelWrite::new(name, FieldBind::user(name), value.node()))
            .to_vec()
        }));
        assert_eq!(program.effects().reads().count(), 3);
        assert_eq!(program.effects().writes().count(), 3);
        for (_, footprint) in program.effects().reads() {
            assert_eq!(*footprint, ReadFootprint::Point);
        }
        let kernel = symbi_jit::compile_gv_kernel(program.program(), 1).unwrap();
        for [ce, ci, k] in [[1.0, 3.0, 0.75], [2.0, 1.0, 0.5]] {
            let mut total = [12.0, 12.0, 12.0];
            let mut electrons = [1.0, 3.0, 10.0];
            let mut escaped = [0.0, 0.125, 2.0];
            let budget = [0, 1, 2].map(|ii| total[ii] + escaped[ii]);
            let dt = 1.0 / 32.0;
            let trial = try_rk2(rates(ce, ci, k, |e| e), Budget::admissible);
            for _ in 0..32 {
                let [mut gas_out, mut electrons_out, mut escaped_out] = [[f64::NAN; 3]; 3];
                kernel.run(
                    &[3],
                    &[0],
                    &[0],
                    &[3],
                    &[&total, &electrons, &escaped],
                    &[ce, ci, k, dt],
                    &mut [&mut gas_out, &mut electrons_out, &mut escaped_out],
                );
                for ii in 0..3 {
                    let cell = Budget {
                        gas: Thermal {
                            total: total[ii],
                            electrons: electrons[ii],
                        },
                        escaped: escaped[ii],
                    };
                    let next = trial(cell, dt).unwrap();
                    assert_eq!(gas_out[ii].to_bits(), next.gas.total.to_bits());
                    assert_eq!(electrons_out[ii].to_bits(), next.gas.electrons.to_bits());
                    assert_eq!(escaped_out[ii].to_bits(), next.escaped.to_bits());
                    assert!(escaped_out[ii] > escaped[ii]);
                    assert!((gas_out[ii] + escaped_out[ii] - budget[ii]).abs() < 2e-14);
                }
                (total, electrons, escaped) = (gas_out, electrons_out, escaped_out);
            }
            assert_eq!(32.0 * dt, 1.0);
        }
    }
}
