// =============================================================================
// magnetic_slip.rs
//
// scratch storage for the magnetic slip solve on immersed bodies.
// face vectors follow the CT face domains and cell fields include halos.
//
// usage:
//   mhd.alloc_magnetic_slip_workspace(&allocated, has_energy)?;
// =============================================================================

use symbi_algebra::{Domain, OrderedNumeric};
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_grid::centering::Cell;
use symbi_xpu::{DefaultMemory, MemoryStorage};

use super::{BcellFields, BfaceFields, MhdStaggeredFields, array_field_zeros};

/// typed scratch fields for the implicit magnetic slip midpoint solve.
/// a body using `MagneticSpec::Slip` requests this workspace at attachment.
pub struct MagneticSlipWorkspace<
    const D: usize,
    const DOF: usize,
    M: MemoryStorage = DefaultMemory,
    Sc: Scalar + OrderedNumeric = f64,
> {
    /// the immutable substep-input face field B^0.
    pub input: BfaceFields<D, M, Sc>,
    /// the midpoint predictor's cell field B* = interp(B^0 - dt/2 L(B^0) B^0); the frozen dyad
    /// A(B*), its coefficient, and the shell mask read it.
    pub frozen_bcell: BcellFields<D, DOF, M, Sc>,
    /// the per-cell dyad staging F_q = A(B*)(R J).
    pub quadrature: BcellFields<D, DOF, M, Sc>,
    /// the right-hand side (I - dt/2 L*) B^0.
    pub rhs: BfaceFields<D, M, Sc>,
    /// the CG iterate; holds the converged candidate at exit.
    pub iterate: BfaceFields<D, M, Sc>,
    /// the CG residual.
    pub residual: BfaceFields<D, M, Sc>,
    /// the CG search direction.
    pub direction: BfaceFields<D, M, Sc>,
    /// the system-operator image (I + dt/2 L*) direction.
    pub operator_direction: BfaceFields<D, M, Sc>,
    /// the accepted converged candidate B^1, copied from the iterate at convergence.
    pub candidate: BfaceFields<D, M, Sc>,
    /// the predicted midpoint gas internal energy density the adiabatic coefficient's sound speed
    /// reads; absent on an isothermal closure, whose coefficient reads the prescribed sound speed.
    pub gas_energy: Option<Field<Sc, D, M>>,
    /// the per-cell magnetic dissipation rate `qdot_c = (R J)_c . F_q,c` the slip cell pass
    /// produces: the predictor lifts `gas_energy` by `(dt/2) qdot^0`, and the commit deposits
    /// `dt qdot^{1/2}` into the total energy.
    pub dissipation: Field<Sc, D, M>,
    /// the dissipation rate of one body's shell alone, the per-body heat receipt's staging; the
    /// bodies' rates sum into `dissipation`.
    pub dissipation_body: Field<Sc, D, M>,
    /// face scratch for the inner product: the pointwise product of two Krylov vectors, reduced
    /// over the physical faces to the scalar the conjugate-gradient recurrence reads.
    pub product: BfaceFields<D, M, Sc>,
    /// the cell-centered out-of-plane companion of every Krylov vector on a 2.5D grid, where the
    /// operand's B_z lives at cell centers beside the in-plane faces and the solve is one block
    /// conjugate gradient on the mixed complex. absent on a fully gridded chart.
    pub z: Option<MagneticSlipCellComplex<D, M, Sc>>,
}

/// the cell-centered B_z members of the magnetic-slip solve's vectors, one per face group of the
/// workspace, so a mixed vector is a face group paired with its member here.
pub struct MagneticSlipCellComplex<
    const D: usize,
    M: MemoryStorage = DefaultMemory,
    Sc: Scalar + OrderedNumeric = f64,
> {
    pub input: Field<Sc, D, M>,
    pub rhs: Field<Sc, D, M>,
    pub iterate: Field<Sc, D, M>,
    pub residual: Field<Sc, D, M>,
    pub direction: Field<Sc, D, M>,
    pub operator_direction: Field<Sc, D, M>,
    pub candidate: Field<Sc, D, M>,
    pub product: Field<Sc, D, M>,
}

impl<const D: usize, const DOF: usize, M: MemoryStorage, Sc: Scalar + OrderedNumeric>
    MhdStaggeredFields<D, DOF, M, Sc>
{
    /// allocate the magnetic-slip cell-quadrature scratch `F_q` (three cell-centered
    /// components) if it is not already present. idempotent; called at `attach_bodies`
    /// when an immersed body runs `MagneticSpec::Slip`.
    pub fn alloc_slip_quadrature(&mut self, allocated: &Domain<D>) -> symbi_xpu::Result<()> {
        if self.slip_quadrature.is_none() {
            self.slip_quadrature = Some(BcellFields {
                b: array_field_zeros::<D, DOF, M, Cell, Sc>(allocated)?,
            });
        }
        Ok(())
    }

    /// allocate the implicit magnetic-slip midpoint workspace if it is not already present:
    /// face-vector scratch on the `bface` domains and cell scratch on the allocated domain.
    /// idempotent; called at `attach_bodies` for a slip body.
    pub fn alloc_magnetic_slip_workspace(
        &mut self,
        allocated: &Domain<D>,
        has_energy: bool,
    ) -> symbi_xpu::Result<()> {
        if self.magnetic_slip.is_some() {
            return Ok(());
        }
        let face_doms: Vec<Domain<D>> = (0..D).map(|d| self.bface.b[d].domain().clone()).collect();
        let face_group = |doms: &[Domain<D>]| -> symbi_xpu::Result<BfaceFields<D, M, Sc>> {
            let mut v = Vec::with_capacity(D);
            for dom in doms {
                v.push(Field::zeros(dom)?);
            }
            Ok(BfaceFields {
                b: v.try_into().unwrap_or_else(|_| unreachable!()),
            })
        };
        let cell_group = || -> symbi_xpu::Result<BcellFields<D, DOF, M, Sc>> {
            Ok(BcellFields {
                b: array_field_zeros::<D, DOF, M, Cell, Sc>(allocated)?,
            })
        };
        self.magnetic_slip = Some(MagneticSlipWorkspace {
            input: face_group(&face_doms)?,
            frozen_bcell: cell_group()?,
            quadrature: cell_group()?,
            rhs: face_group(&face_doms)?,
            iterate: face_group(&face_doms)?,
            residual: face_group(&face_doms)?,
            direction: face_group(&face_doms)?,
            operator_direction: face_group(&face_doms)?,
            candidate: face_group(&face_doms)?,
            gas_energy: if has_energy {
                Some(Field::zeros(allocated)?)
            } else {
                None
            },
            dissipation: Field::zeros(allocated)?,
            dissipation_body: Field::zeros(allocated)?,
            product: face_group(&face_doms)?,
            z: if D < DOF {
                Some(MagneticSlipCellComplex {
                    input: Field::zeros(allocated)?,
                    rhs: Field::zeros(allocated)?,
                    iterate: Field::zeros(allocated)?,
                    residual: Field::zeros(allocated)?,
                    direction: Field::zeros(allocated)?,
                    operator_direction: Field::zeros(allocated)?,
                    candidate: Field::zeros(allocated)?,
                    product: Field::zeros(allocated)?,
                })
            } else {
                None
            },
        });
        Ok(())
    }
}
