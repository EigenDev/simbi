// =============================================================================
// diagnostics.rs
//
// expose immutable run diagnostics through the Python interface.
//
// usage:
//   use crate::diagnostics::NativeRunDiagnostics;
// =============================================================================

use pyo3::prelude::*;

/// a count of cells and the subset inside a configured horizon.
#[pyclass(frozen, name = "_NativeCellCount")]
pub(super) struct NativeCellCount {
    inner: symbi_sim::guard_ledger::CellCount,
}

#[pymethods]
impl NativeCellCount {
    #[getter]
    fn total(&self) -> u64 {
        self.inner.total
    }
    #[getter]
    fn inside_horizon(&self) -> u64 {
        self.inner.inside_horizon
    }
}

/// the FOFC guard acts of a run: troubled and frozen cell counts.
#[pyclass(frozen, name = "_NativeGuardDiagnostics")]
pub(super) struct NativeGuardDiagnostics {
    inner: symbi_sim::guard_ledger::GuardTotals,
}

#[pymethods]
impl NativeGuardDiagnostics {
    #[getter]
    fn troubled_cells(&self) -> NativeCellCount {
        NativeCellCount {
            inner: self.inner.troubled_cells,
        }
    }
    #[getter]
    fn frozen_cells(&self) -> NativeCellCount {
        NativeCellCount {
            inner: self.inner.frozen_cells,
        }
    }
}

/// the admissible-boundary projection's accepted intervention totals.
#[pyclass(frozen, name = "_NativeProjectionDiagnostics")]
pub(super) struct NativeProjectionDiagnostics {
    inner: symbi_sim::projection_ledger::ProjectionLedger,
}

#[pymethods]
impl NativeProjectionDiagnostics {
    #[getter]
    fn passes_fired(&self) -> u64 {
        self.inner.passes_fired
    }
    #[getter]
    fn projected_cells(&self) -> u64 {
        self.inner.projected_cells
    }
    #[getter]
    fn min_theta(&self) -> f64 {
        self.inner.min_theta
    }
    /// the signed direct projection contribution to the accepted conserved mass.
    #[getter]
    fn injected_den_signed(&self) -> f64 {
        self.inner.injected_den.signed
    }
    /// the gross (L1) projection activity in the accepted conserved mass.
    #[getter]
    fn injected_den_gross(&self) -> f64 {
        self.inner.injected_den.abs
    }
    /// the signed direct projection contribution to the accepted conserved energy.
    #[getter]
    fn injected_nrg_signed(&self) -> f64 {
        self.inner.injected_nrg.signed
    }
    /// the gross (L1) projection activity in the accepted conserved energy.
    #[getter]
    fn injected_nrg_gross(&self) -> f64 {
        self.inner.injected_nrg.abs
    }
}

/// one run's accepted diagnostics: the projection and guard evidence of the
/// states that survived into the solution.
#[pyclass(frozen, name = "_NativeRunDiagnostics")]
pub(super) struct NativeRunDiagnostics {
    pub(super) inner: symbi_sim::run_diagnostics::RunDiagnostics,
}

#[pymethods]
impl NativeRunDiagnostics {
    #[getter]
    fn projection(&self) -> NativeProjectionDiagnostics {
        NativeProjectionDiagnostics {
            inner: self.inner.projection,
        }
    }
    #[getter]
    fn guards(&self) -> NativeGuardDiagnostics {
        NativeGuardDiagnostics {
            inner: self.inner.guards,
        }
    }
}
