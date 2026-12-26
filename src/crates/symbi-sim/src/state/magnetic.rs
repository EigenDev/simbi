// =============================================================================
// magnetic.rs
//
// cell, face, and edge fields for constrained transport. grid dimension D
// counts flux directions and DOF counts magnetic components. snapshots
// retain the state needed for stage correction and whole-step replay.
//
// usage:
//   let normal_field = &mhd.bface[dir];
// =============================================================================

use symbi_algebra::{Domain, OrderedNumeric};
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_grid::centering::Cell;
use symbi_xpu::{DefaultMemory, MemoryStorage};

use super::{ConsFieldsGeneric, MagneticSlipWorkspace, array_field_zeros};

/// constrained transport method for edge E-field computation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CtMethod {
    /// CT-Contact (Gardiner & Stone 2005): upwind selection based on
    /// density flux sign. simple, moderate dissipation.
    Contact,
    /// UCT (Mignone & Del Zanna 2021, Eq. 30-33): upwind constrained
    /// transport using the master emf composition formula. the flux and
    /// diffusion coefficients are derived from whatever Riemann solver
    /// is selected (HLL coefficients from Eq. 32 for HLLE/HLLC, HLLD
    /// coefficients from Eq. 44-45 when HLLD is the base solver).
    Uct,
}

/// one cell-centered field per magnetic component. a planar MHD grid
/// can store three components (`N = 3`) on two axes (`D = 2`).
pub struct BcellFields<
    const D: usize,
    const N: usize,
    M: MemoryStorage = DefaultMemory,
    Sc: Scalar + OrderedNumeric = f64,
> {
    pub b: [Field<Sc, D, M>; N],
}

impl<const D: usize, const N: usize, M: MemoryStorage, Sc: Scalar + OrderedNumeric>
    std::ops::Index<usize> for BcellFields<D, N, M, Sc>
{
    type Output = Field<Sc, D, M>;
    #[inline]
    fn index(&self, dd: usize) -> &Self::Output {
        &self.b[dd]
    }
}

impl<const D: usize, const N: usize, M: MemoryStorage, Sc: Scalar + OrderedNumeric>
    std::ops::IndexMut<usize> for BcellFields<D, N, M, Sc>
{
    #[inline]
    fn index_mut(&mut self, dd: usize) -> &mut Self::Output {
        &mut self.b[dd]
    }
}

/// CT evolves the normal field on each face. `bface[dir]` stores the
/// faces perpendicular to axis `dir`.
pub struct BfaceFields<
    const D: usize,
    M: MemoryStorage = DefaultMemory,
    Sc: Scalar + OrderedNumeric = f64,
> {
    pub b: [Field<Sc, D, M>; D],
}

impl<const D: usize, M: MemoryStorage, Sc: Scalar + OrderedNumeric> std::ops::Index<usize>
    for BfaceFields<D, M, Sc>
{
    type Output = Field<Sc, D, M>;
    #[inline]
    fn index(&self, dd: usize) -> &Self::Output {
        &self.b[dd]
    }
}

impl<const D: usize, M: MemoryStorage, Sc: Scalar + OrderedNumeric> std::ops::IndexMut<usize>
    for BfaceFields<D, M, Sc>
{
    #[inline]
    fn index_mut(&mut self, dd: usize) -> &mut Self::Output {
        &mut self.b[dd]
    }
}

/// edge-centered electric field group: `efield[d]` lives on edges parallel
/// to axis d. transient; recomputed each stage from fluxes.
pub struct EfieldFields<
    const D: usize,
    M: MemoryStorage = DefaultMemory,
    Sc: Scalar + OrderedNumeric = f64,
> {
    pub e: [Field<Sc, D, M>; D],
}

impl<const D: usize, M: MemoryStorage, Sc: Scalar + OrderedNumeric> std::ops::Index<usize>
    for EfieldFields<D, M, Sc>
{
    type Output = Field<Sc, D, M>;
    #[inline]
    fn index(&self, dd: usize) -> &Self::Output {
        &self.e[dd]
    }
}

impl<const D: usize, M: MemoryStorage, Sc: Scalar + OrderedNumeric> std::ops::IndexMut<usize>
    for EfieldFields<D, M, Sc>
{
    #[inline]
    fn index_mut(&mut self, dd: usize) -> &mut Self::Output {
        &mut self.e[dd]
    }
}

/// per-axis B-flux group: `f[c]` is the c-th magnetic-component flux on an
/// axis-d face. the owning MhdStaggeredFields uses `[BfluxFields<D, M>; D]`,
/// indexed by axis-of-flux.
pub struct BfluxFields<
    const D: usize,
    const N: usize,
    M: MemoryStorage = DefaultMemory,
    Sc: Scalar + OrderedNumeric = f64,
> {
    pub f: [Field<Sc, D, M>; N],
}

impl<const D: usize, const N: usize, M: MemoryStorage, Sc: Scalar + OrderedNumeric>
    std::ops::Index<usize> for BfluxFields<D, N, M, Sc>
{
    type Output = Field<Sc, D, M>;
    #[inline]
    fn index(&self, dd: usize) -> &Self::Output {
        &self.f[dd]
    }
}

impl<const D: usize, const N: usize, M: MemoryStorage, Sc: Scalar + OrderedNumeric>
    std::ops::IndexMut<usize> for BfluxFields<D, N, M, Sc>
{
    #[inline]
    fn index_mut(&mut self, dd: usize) -> &mut Self::Output {
        &mut self.f[dd]
    }
}

/// the step-entry state an explicit step is replayed from after it is rejected: the gas
/// conserved state plus both representations of the magnetic field. rolling the face field
/// back exactly is what keeps `div(B) = 0` across a rejection — re-curling from a restored
/// `bface` reproduces the accepted-step history rather than accumulating the rejected curl.
pub struct MhdStepSnapshot<
    const D: usize,
    const DOF: usize,
    M: MemoryStorage = DefaultMemory,
    Sc: Scalar + OrderedNumeric = f64,
> {
    pub cons: ConsFieldsGeneric<D, DOF, M, Sc>,
    pub bcell: BcellFields<D, DOF, M, Sc>,
    pub bface: BfaceFields<D, M, Sc>,
}

/// the face and edge data of the poynting energy-flux transfer, which moves each face's energy
/// flux onto the corner electric field the constrained-transport curl integrates. present only on
/// a run that enables the transfer.
pub struct PoyntingTransferFields<
    const D: usize,
    const DOF: usize,
    M: MemoryStorage = DefaultMemory,
    Sc: Scalar + OrderedNumeric = f64,
> {
    /// the magnetic field each face's riemann fan resolves, per sweep axis and component: the
    /// upwind field where the fan lies to one side of the face, the fan average inside it
    pub face_mag: [BfluxFields<D, DOF, M, Sc>; D],
    /// the high-order `face_mag` the first-order redo splices back on the faces it keeps
    pub face_mag_ho: [BfluxFields<D, DOF, M, Sc>; D],
    /// the riemann energy flux of each face ahead of the transfer, per sweep axis
    pub face_nrg: [Field<Sc, D, M>; D],
    /// the stage's own edge field ahead of the RK2 average, saved at the high-order edge phase:
    /// the first-order redo rebuilds the transfer from it on the edges it keeps
    pub efield_own: EfieldFields<D, M, Sc>,
}

/// MHD field storage: cell-centered B + staggered CT fields.
/// the cell-centered B is used for reconstruction and flux computation.
/// the face-centered B is the CT "truth" (2D/3D only).
pub struct MhdStaggeredFields<
    const D: usize,
    const DOF: usize,
    M: MemoryStorage = DefaultMemory,
    Sc: Scalar + OrderedNumeric = f64,
> {
    /// the step-entry rollback state of every magnetized regime: its first-order correction
    /// rejects an attempt that leaves a cell outside the admissible set, and the driver replays
    /// the step from this state at a smaller timestep.
    pub step_snapshot: Option<MhdStepSnapshot<D, DOF, M, Sc>>,

    /// FOFC: the excision-vetoed admissibility mask of the source-replay tier —
    /// the anchor-failure flags with causally disconnected cells dropped,
    /// feeding the tier's reject/continue count. a distinct buffer keeps the
    /// masking kernel's input and output on separate allocations. present
    /// exactly where the tier runs (the curved backgrounds with an energy
    /// equation); rewritten on every firing substage.
    pub exterior_veto: Option<Field<Sc, D, M>>,

    /// cell-centered B: `bcell[c]` on the allocated domain (same as cons/prim), one
    /// per DOF vector component, in coordinate order. the component `axes[d]` of grid
    /// axis `d` is interpolated from `bface[d]` after CT. the (dof-d) components out of the
    /// grid have no face to stagger on and are carried/evolved cell-centered directly
    /// (1.5D / 2.5D MHD): on the cylindrical (r, z) plane, `axes = [0, 2]`, component 2
    /// follows the axial faces and component 1 is the cell-centered azimuthal field. at
    /// D=DOF this is the fully interpolated B.
    pub bcell: BcellFields<D, DOF, M, Sc>,

    /// RK2 snapshot of bcell at the start of a step (bcell^n). the godunov
    /// flux-evolves bcell as a conserved component (the gas scale/add steps
    /// include B); the RK2 combine needs bcell^n. the flux-predicted bcell is
    /// the b_old the magnetic-energy correction reads before CT overwrites bcell.
    pub bcell_n: BcellFields<D, DOF, M, Sc>,

    /// FOFC: the stage-input cell B (snapshot in `snapshot_stage`, alongside `u_stage`). the
    /// face-based CT redo restores `bcell <- bcell_stage` before re-running the stage from the
    /// spliced fluxes, so the recomputed edge EMF reads the stage-input B and the cell-B predictor
    /// combines from the correct base. only touched on a firing MHD substage.
    pub bcell_stage: BcellFields<D, DOF, M, Sc>,

    /// face-centered B: `bface[d]` on interior.extend(d, 0, 1) with +/-1 transverse
    /// halo on each axis tt != d (the MHD/RMHD face domains).
    /// this is the CT "truth" — evolved by discrete curl of E.
    /// only used in 2D/3D.
    pub bface: BfaceFields<D, M, Sc>,

    /// FOFC: snapshot of `bface` taken in `post_godunov` immediately ahead of the corrector/euler
    /// curl (bface still holds its step-start value there, so this is `bface^n`). the CT redo
    /// restores `bface <- bface_n` and re-applies the curl from the spliced edge EMF (HO off the
    /// fallback region, FO on it), so the curl is applied exactly once. used in 2D/3D, and touched
    /// on a firing substage.
    pub bface_n: BfaceFields<D, M, Sc>,

    /// the face field a stage's flux sweep reads as its normal B, transverse ghosts included,
    /// copied at the top of every stage: after the previous stage's halos and boundary ghosts
    /// are in place and before the stage's curl advances the live faces. the first-order redo
    /// binds its flux sweep's normal-B input here, so it reconstructs on the faces the
    /// high-order sweep read; by then the live interior faces hold the stage's curled values
    /// while their transverse ghosts still hold the stage-entry ones. a flux input only:
    /// `bface_n` remains the base the constrained-transport update integrates from, which at
    /// the RK2 corrector is the step-entry field and differs from this stage-entry one.
    /// written every stage, with no alias to another buffer.
    pub bface_stage: BfaceFields<D, M, Sc>,

    /// edge-centered E: `efield[d]` on edge_domain(d).
    /// transient — recomputed each stage from fluxes and prims.
    pub efield: EfieldFields<D, M, Sc>,

    /// saved E from RK2 stage 1 (for time-averaging).
    pub efield_n: EfieldFields<D, M, Sc>,

    /// FOFC: save of the high-order edge EMF (`= efield` at FOFC entry). the CT redo splices the
    /// edge EMF `edge_flag ? E_FO(Contact) : E_HO`, keeping the saved HO EMF here on edges touching no
    /// flagged cell so their face field is bit-unchanged (I5). only touched on a firing substage.
    pub efield_ho: EfieldFields<D, M, Sc>,

    /// B-field flux: `bflux[d]` is the per-axis BfluxFields group; `bflux[d][k]`
    /// is the k-th B-component flux at d-perpendicular faces.
    /// used in 1D to update B via flux divergence (no CT).
    /// in 2D/3D, the induction flux is used to compute E at faces.
    /// inner length DOF: each face carries all DOF B-component fluxes.
    pub bflux: [BfluxFields<D, DOF, M, Sc>; D],

    /// FOFC: the high-order induction flux save (mirror of the gas `flux_ho`). the face-based CT
    /// redo saves `bflux -> bflux_ho` before the first-order redo overwrites `bflux`, then splices
    /// FO-on-flagged faces from `bflux_ho` (HO) and the live `bflux` (FO) so the recomputed edge EMF
    /// and cell-B predictor are HO off the fallback region, FO on it. only touched on a firing
    /// MHD substage.
    pub bflux_ho: [BfluxFields<D, DOF, M, Sc>; D],

    /// per-face wave speeds from the Riemann solver.
    /// `wave_speed_l[d]` and `wave_speed_r[d]` store the left (negative) and
    /// right (positive) signal speeds at each face in direction d.
    /// alpha_plus = max(0, wave_speed_r), alpha_minus = -min(0, wave_speed_l).
    /// used by UCT-HLL emf averaging (Mignone & Del Zanna 2021, Eq. 32).
    pub wave_speed_l: [Field<Sc, D, M>; D],
    pub wave_speed_r: [Field<Sc, D, M>; D],

    /// per-face upwind transverse velocity from the Riemann solver.
    /// `v_upwind[dir][t]` stores the upwind-weighted transverse velocity
    /// component t at faces in direction dir (Eq. 29):
    ///   v_bar_t = (alpha^+ * v_t^L + alpha^- * v_t^R) / (alpha^+ + alpha^-)
    /// used by UCT-HLL emf construction (Eq. 33).
    pub v_upwind: [[Field<Sc, D, M>; D]; D],

    /// the magnetic-slip cell-quadrature vector F_q = A(B_q)(R J)_q: three cell-centered
    /// components on the allocated domain, the intermediate the tensor slip operator's cell
    /// pass writes and its edge pass scatters to the edge EMF. present only when an immersed
    /// body runs `MagneticSpec::Slip` (allocated at `attach_bodies`), so a non-slip MHD run
    /// carries no extra cell fields; a distinct allocation from `efield`/`bcell`, so the two
    /// passes never alias.
    pub slip_quadrature: Option<BcellFields<D, DOF, M, Sc>>,

    /// scratch for the implicit magnetic-slip midpoint solve, present only when a slip body runs.
    /// the solve is transactional: it reads the substep input, iterates in these buffers, and
    /// returns a converged candidate without mutating the production bface/bcell/cons.nrg.
    pub magnetic_slip: Option<MagneticSlipWorkspace<D, DOF, M, Sc>>,

    /// the poynting energy-flux transfer's face and edge data, present only when a run enables
    /// the transfer (allocated by `alloc_poynting`); every other MHD run carries its usual fields
    pub poynting: Option<PoyntingTransferFields<D, DOF, M, Sc>>,

    /// whether a call has written the staggered face field. set by a face seed of any single
    /// axis (`seed_face_with`, `seed_face`, `seed_face_indexed`; the builder's `seed_faces*`
    /// seed every axis), by a checkpoint restore that read every face dataset, and by the fill
    /// of a refined level from its parent's faces. one flag serves all axes: it records that
    /// such a call ran, and seeding the remaining axes stays with the caller. `evolve` and the
    /// grid march assert it before the first step, and the checkpoint writers store the face
    /// datasets when it is set.
    pub bface_initialized: std::sync::atomic::AtomicBool,
}

impl<const D: usize, const DOF: usize, M: MemoryStorage, Sc: Scalar + OrderedNumeric>
    MhdStaggeredFields<D, DOF, M, Sc>
{
    /// allocate MHD fields from the cell-centered domains.
    /// allocated_domain: full domain including ghost cells (for bcell, bflux).
    /// interior: interior domain (for bface, efield).
    /// `rejectable` allocates the step-entry rollback snapshot (see `step_snapshot`);
    /// `source_replay` the admissibility mask of the curved source-replay tier (see `exterior_veto`).
    pub fn zeros(
        allocated: &Domain<D>,
        interior: &Domain<D>,
        rejectable: bool,
        source_replay: bool,
    ) -> symbi_xpu::Result<Self> {
        // cell-centered B: same domain as cons/prim, DOF vector components.
        let bcell = BcellFields {
            b: array_field_zeros::<D, DOF, M, Cell, Sc>(allocated)?,
        };
        // RK2 snapshot of bcell (same domain).
        let bcell_n = BcellFields {
            b: array_field_zeros::<D, DOF, M, Cell, Sc>(allocated)?,
        };
        // FOFC stage-input cell-B snapshot (same domain).
        let bcell_stage = BcellFields {
            b: array_field_zeros::<D, DOF, M, Cell, Sc>(allocated)?,
        };

        // face-centered B: one extra in normal direction; for MHD the CT
        // stencil needs a transverse halo. +/-2 (not +/-1): the faithful UCT edge EMF
        // (Mignone & Del Zanna) PLM-reconstructs the staggered transverse field to
        // the edge, whose minmod slope reaches the second transverse neighbor. +/-1
        // suffices for bface->bcell + curl-of-E (which read 1 neighbor); the extra
        // layer is filled by the same owned->alloc ghost-fill driver and is harmless
        // to the narrower readers. on-disk checkpoint is interior-only, unaffected.
        let mut bface_vec: Vec<Field<Sc, D, M>> = Vec::with_capacity(D);
        let mut bface_n_vec: Vec<Field<Sc, D, M>> = Vec::with_capacity(D);
        let mut bface_stage_vec: Vec<Field<Sc, D, M>> = Vec::with_capacity(D);
        let mut face_doms: Vec<Domain<D>> = Vec::with_capacity(D);
        for dd in 0..D {
            let mut face_dom = interior.extend(dd, 0, 1);
            for tt in 0..D {
                if tt != dd {
                    face_dom = face_dom.extend(tt, -2, 2);
                }
            }
            bface_vec.push(Field::zeros(&face_dom)?);
            bface_n_vec.push(Field::zeros(&face_dom)?); // FOFC bface^n snapshot (same face domain)
            bface_stage_vec.push(Field::zeros(&face_dom)?);
            face_doms.push(face_dom);
        }
        let bface = BfaceFields {
            b: bface_vec.try_into().unwrap_or_else(|_| unreachable!()),
        };
        let bface_n = BfaceFields {
            b: bface_n_vec.try_into().unwrap_or_else(|_| unreachable!()),
        };
        let bface_stage = BfaceFields {
            b: bface_stage_vec
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
        };
        let step_snapshot = if rejectable {
            let mut snapshot_faces: Vec<Field<Sc, D, M>> = Vec::with_capacity(D);
            for face_dom in &face_doms {
                snapshot_faces.push(Field::zeros(face_dom)?);
            }
            Some(MhdStepSnapshot {
                cons: ConsFieldsGeneric::zeros_with_energy(allocated, true)?,
                bcell: BcellFields {
                    b: array_field_zeros::<D, DOF, M, Cell, Sc>(allocated)?,
                },
                bface: BfaceFields {
                    b: snapshot_faces.try_into().unwrap_or_else(|_| unreachable!()),
                },
            })
        } else {
            None
        };
        let exterior_veto = source_replay.then(|| Field::zeros(allocated)).transpose()?;

        // edge-centered E: extra in both transverse directions.
        // for D=2, all efield slots use the corner domain (extend in both
        // directions) because the only physical E-field is Ez at corners.
        let mut efield_vec: Vec<Field<Sc, D, M>> = Vec::with_capacity(D);
        let mut efield_n_vec: Vec<Field<Sc, D, M>> = Vec::with_capacity(D);
        let mut efield_ho_vec: Vec<Field<Sc, D, M>> = Vec::with_capacity(D);
        for dd in 0..D {
            let mut edge_dom = interior.clone();
            for ax in 0..D {
                if ax != dd || D == 2 {
                    edge_dom = edge_dom.extend(ax, 0, 1);
                }
            }
            efield_vec.push(Field::zeros(&edge_dom)?);
            efield_n_vec.push(Field::zeros(&edge_dom)?);
            efield_ho_vec.push(Field::zeros(&edge_dom)?); // FOFC ho-emf save (same edge domain)
        }
        let efield = EfieldFields {
            e: efield_vec.try_into().unwrap_or_else(|_| unreachable!()),
        };
        let efield_n = EfieldFields {
            e: efield_n_vec.try_into().unwrap_or_else(|_| unreachable!()),
        };
        let efield_ho = EfieldFields {
            e: efield_ho_vec.try_into().unwrap_or_else(|_| unreachable!()),
        };

        // B-field flux arrays: per-axis group, same domain as hydro flux[d];
        // inner length DOF (one flux field per B-component).
        let mut bflux_outer: Vec<BfluxFields<D, DOF, M, Sc>> = Vec::with_capacity(D);
        let mut bflux_ho_outer: Vec<BfluxFields<D, DOF, M, Sc>> = Vec::with_capacity(D);
        for _dd in 0..D {
            bflux_outer.push(BfluxFields {
                f: array_field_zeros::<D, DOF, M, Cell, Sc>(allocated)?,
            });
            // FOFC HO induction-flux save: same per-axis DOF-component layout as bflux.
            bflux_ho_outer.push(BfluxFields {
                f: array_field_zeros::<D, DOF, M, Cell, Sc>(allocated)?,
            });
        }
        let bflux = bflux_outer.try_into().unwrap_or_else(|_| unreachable!());
        let bflux_ho = bflux_ho_outer.try_into().unwrap_or_else(|_| unreachable!());

        // per-face wave speeds and upwind transverse velocities
        let wave_speed_l = array_field_zeros(allocated)?;
        let wave_speed_r = array_field_zeros(allocated)?;
        let mut v_upwind_outer = Vec::with_capacity(D);
        for _dd in 0..D {
            v_upwind_outer.push(array_field_zeros(allocated)?);
        }

        Ok(MhdStaggeredFields {
            step_snapshot,
            exterior_veto,
            bcell,
            bcell_n,
            bcell_stage,
            bface,
            bface_n,
            bface_stage,
            efield,
            efield_n,
            efield_ho,
            bflux,
            bflux_ho,
            wave_speed_l,
            wave_speed_r,
            v_upwind: v_upwind_outer.try_into().unwrap_or_else(|_| unreachable!()),
            // allocated on demand at attach_bodies when a slip body is present.
            slip_quadrature: None,
            magnetic_slip: None,
            poynting: None,
            bface_initialized: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// allocate the poynting energy-flux transfer's fields: the resolved face field and its
    /// high-order save on the flux domain of `bflux`, the riemann energy flux on the flux domain,
    /// and the own edge field on the `efield` edge domains. idempotent: a store that carries the
    /// fields keeps them as they are.
    pub fn alloc_poynting(&mut self, allocated: &Domain<D>) -> symbi_xpu::Result<()> {
        if self.poynting.is_some() {
            return Ok(());
        }
        let mut face_mag: Vec<BfluxFields<D, DOF, M, Sc>> = Vec::with_capacity(D);
        let mut face_mag_ho: Vec<BfluxFields<D, DOF, M, Sc>> = Vec::with_capacity(D);
        let mut face_nrg: Vec<Field<Sc, D, M>> = Vec::with_capacity(D);
        let mut efield_own: Vec<Field<Sc, D, M>> = Vec::with_capacity(D);
        for dd in 0..D {
            face_mag.push(BfluxFields {
                f: array_field_zeros::<D, DOF, M, Cell, Sc>(allocated)?,
            });
            face_mag_ho.push(BfluxFields {
                f: array_field_zeros::<D, DOF, M, Cell, Sc>(allocated)?,
            });
            face_nrg.push(Field::zeros(allocated)?);
            efield_own.push(Field::zeros(self.efield.e[dd].domain())?);
        }
        self.poynting = Some(PoyntingTransferFields {
            face_mag: face_mag.try_into().unwrap_or_else(|_| unreachable!()),
            face_mag_ho: face_mag_ho.try_into().unwrap_or_else(|_| unreachable!()),
            face_nrg: face_nrg.try_into().unwrap_or_else(|_| unreachable!()),
            efield_own: EfieldFields {
                e: efield_own.try_into().unwrap_or_else(|_| unreachable!()),
            },
        });
        Ok(())
    }

    /// allocate the step-entry rollback buffers once, matching the gas energy slot.
    pub fn alloc_step_snapshot(
        &mut self,
        allocated: &Domain<D>,
        has_energy: bool,
    ) -> symbi_xpu::Result<()> {
        if self.step_snapshot.is_some() {
            return Ok(());
        }
        let mut faces: Vec<Field<Sc, D, M>> = Vec::with_capacity(D);
        for d in 0..D {
            faces.push(Field::zeros(self.bface.b[d].domain())?);
        }
        self.step_snapshot = Some(MhdStepSnapshot {
            cons: ConsFieldsGeneric::zeros_with_energy(allocated, has_energy)?,
            bcell: BcellFields {
                b: array_field_zeros::<D, DOF, M, Cell, Sc>(allocated)?,
            },
            bface: BfaceFields {
                b: faces.try_into().unwrap_or_else(|_| unreachable!()),
            },
        });
        Ok(())
    }
}
