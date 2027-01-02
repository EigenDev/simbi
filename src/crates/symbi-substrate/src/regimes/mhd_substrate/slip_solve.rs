// =============================================================================
// slip_solve.rs
//
// solve the tiled magnetic slip system and commit its field increments.
//
// usage:
//   magnetic_slip_solve_tiles(stores, shape, dt, gamma, tol, max_iter, halo);
// =============================================================================

use super::face_algebra::{
    face_copy_all, field_copy_over, field_lincomb_over, interp_bcell, physical_faces,
    restore_bface, snapshot_bface, zero_efield,
};
use super::slip_operator::{
    apply_operator_tiles, mixed_copy_all, mixed_copy_interior, mixed_dot_tiles, mixed_lincomb,
    slip_cell_pass,
};
use super::{
    MagneticSlipSolveReceipt, Mixed, OwnHalo, SlipHalo, SlipHeat, SlipPass, SlipShape, ct_curl,
    slip_emf_tiles,
};
use crate::regimes::substrate_kernels::dispatch_fields_each;
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::KernelId;
use symbi_sim::state::FieldStore;
use symbi_xpu::MemorySpace;

/// the transactional implicit magnetic-slip midpoint solve over substep `dt`. reads the production
/// field B^0, forms the second-order explicit predictor B* = B^0 - dt/2 L(B^0) B^0, freezes
/// A* = A(B*), and solves the SPD system (I + dt/2 L*) B^1 = (I - dt/2 L*) B^0 by one block
/// conjugate gradient on the solve's complex: the staggered faces on a fully gridded chart, the
/// faces and the cell B_z on a 2.5D grid. it does not mutate production `bface`, `bcell`, or
/// `cons.nrg`: the converged candidate B^1 is left in the workspace for a separate commit. on
/// nonconvergence the candidate is not accepted. every field operation runs in the memory space
/// that holds the run; the recurrence reads scalars only. cartesian; other charts fail loudly.
pub fn magnetic_slip_solve<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
    gamma: f64,
    tol: f64,
    max_iter: usize,
) -> MagneticSlipSolveReceipt
where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    magnetic_slip_solve_tiles(
        &[sim],
        &SlipShape::of(sim),
        dt,
        gamma,
        tol,
        max_iter,
        &OwnHalo,
    )
}

/// the vectors of the slip workspace, each a face group with its cell B_z member on a 2.5D grid
#[derive(Clone, Copy)]
enum SlipVector {
    Input,
    Rhs,
    Iterate,
    Residual,
    Direction,
    OperatorDirection,
    Candidate,
    Product,
}

fn slip_vector<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    which: SlipVector,
) -> Mixed<'_, D, Mem, Sc>
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let ws = sim
        .fields
        .mhd
        .as_ref()
        .expect("MHD fields")
        .magnetic_slip
        .as_ref()
        .expect("magnetic-slip midpoint workspace (allocated at attach_bodies)");
    let zc = ws.z.as_ref();
    match which {
        SlipVector::Input => Mixed {
            faces: &ws.input,
            z: zc.map(|z| &z.input),
        },
        SlipVector::Rhs => Mixed {
            faces: &ws.rhs,
            z: zc.map(|z| &z.rhs),
        },
        SlipVector::Iterate => Mixed {
            faces: &ws.iterate,
            z: zc.map(|z| &z.iterate),
        },
        SlipVector::Residual => Mixed {
            faces: &ws.residual,
            z: zc.map(|z| &z.residual),
        },
        SlipVector::Direction => Mixed {
            faces: &ws.direction,
            z: zc.map(|z| &z.direction),
        },
        SlipVector::OperatorDirection => Mixed {
            faces: &ws.operator_direction,
            z: zc.map(|z| &z.operator_direction),
        },
        SlipVector::Candidate => Mixed {
            faces: &ws.candidate,
            z: zc.map(|z| &z.candidate),
        },
        SlipVector::Product => Mixed {
            faces: &ws.product,
            z: zc.map(|z| &z.product),
        },
    }
}

fn slip_mhd<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) -> &symbi_sim::state::MhdStaggeredFields<D, DOF, Mem, Sc>
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    sim.fields.mhd.as_ref().expect("MHD fields")
}

fn slip_workspace<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) -> &symbi_sim::state::MagneticSlipWorkspace<D, DOF, Mem, Sc>
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    sim.fields
        .mhd
        .as_ref()
        .expect("MHD fields")
        .magnetic_slip
        .as_ref()
        .expect("magnetic-slip midpoint workspace (allocated at attach_bodies)")
}

/// `magnetic_slip_solve` over the tiles of one level in lockstep: every field operation runs on
/// every store, the halos are regenerated and exchanged between the passes, and every inner product
/// adds the stores' exact partials, so the recurrence takes the whole level's step lengths and
/// stops at the whole level's residual
pub fn magnetic_slip_solve_tiles<const D: usize, const DOF: usize, Mem, Sc>(
    stores: &[&FieldStore<D, DOF, Mem, Sc>],
    shape: &SlipShape,
    dt: f64,
    gamma: f64,
    tol: f64,
    max_iter: usize,
    halo: &dyn SlipHalo<D, DOF, Mem, Sc>,
) -> MagneticSlipSolveReceipt
where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    for sim in stores {
        assert!(
            sim.geom.coords == symbi_geometry::Geometry::Cartesian
                && DOF == 3
                && (D == 3 || D == 2),
            "the implicit magnetic-slip solve is a cartesian operator on a 3D grid or a 2.5D x-y grid; \
             the {:?} chart in {D}D DOF {DOF} is not implemented",
            sim.geom.coords
        );
    }
    let (has_energy, mixed) = (shape.has_energy, shape.mixed);
    let dim = if D == 2 { "2d" } else { "3d" };
    let oop = D; // the out-of-plane cell component of a 2.5D grid
    let mhd = slip_mhd::<D, DOF, Mem, Sc>;
    let vectors = |which: SlipVector| -> Vec<Mixed<'_, D, Mem, Sc>> {
        stores.iter().map(|sim| slip_vector(*sim, which)).collect()
    };
    let each = |f: &dyn Fn(&FieldStore<D, DOF, Mem, Sc>)| {
        for sim in stores {
            f(*sim);
        }
    };

    halo.pass(0);
    // the substep input B^0: every stored face and, on a 2.5D grid, the cell B_z with its halo
    // regenerated so the current gather reads its wrapped image.
    each(&|sim| snapshot_bface(sim, &slip_workspace(sim).input));
    if mixed {
        let bz: Vec<&Field<Sc, D, Mem>> = stores.iter().map(|sim| &mhd(*sim).bcell[oop]).collect();
        halo.cells(stores, &bz);
        each(&|sim| {
            let z = slip_workspace(sim).z.as_ref().expect("2.5D member");
            field_copy_over(mhd(sim).bcell[oop].domain(), &mhd(sim).bcell[oop], &z.input);
        });
    }

    // predictor B* = B^0 - dt/2 L(B^0) B^0, A(B^0) nonlinear (bcell = interp(B^0), B_z^0).
    halo.faces(stores);
    each(&|sim| interp_bcell(sim));

    // the frozen coefficient's gas state on an adiabatic closure is an explicit midpoint
    // prediction: e_g^0 = E^0 - KE^0 - M_cell(B^0) is the entering gas internal energy, with the
    // kinetic energy of all three momentum components and M_cell over all three cell components;
    // the predictor A(B^0) reads it via `slip_ge`, and after the half-step it is lifted by the
    // predicted dissipative heat (dt/2) qdot^0 to the midpoint e_g*, so A* is frozen at the
    // midpoint gas state while the exact commit still reconciles the endpoint total energy. an
    // isothermal closure prescribes the sound speed, so the coefficient has no gas state to predict.
    if has_energy {
        each(&|sim| {
            slip_cell_pass(
                sim,
                &format!("slip_gas_energy_{dim}"),
                dt,
                &mhd(sim).bface.b,
                None,
                &slip_workspace(sim).dissipation,
            )
        });
    }

    each(&|sim| zero_efield(sim));
    // the 2.5D pass forms F_q^0 = A(B^0) R B^0, scatters its z-component to the corner EMF, and
    // advances the cell B_z to the predictor in place; the dissipation reads the faces (still B^0,
    // the curl not yet applied) and the saved B_z^0. the 3D pass forms F_q^0 = A(B^0) R J^0 into
    // slip_quadrature and qdot^0 into the workspace total.
    let passes: Vec<SlipPass<'_, D, Mem, Sc>> = stores
        .iter()
        .map(|sim| {
            let z = slip_workspace(*sim).z.as_ref();
            SlipPass {
                bz: z.map(|_| (&mhd(*sim).bcell[oop], &mhd(*sim).bcell[oop])),
                heat: Some(SlipHeat {
                    dt,
                    bface_source: &mhd(*sim).bface.b,
                    bz_source: z.map(|z| &z.input),
                }),
            }
        })
        .collect();
    slip_emf_tiles(
        stores,
        shape,
        gamma,
        if mixed { 0.5 * dt } else { 0.0 },
        &passes,
        false,
        halo,
    );
    each(&|sim| ct_curl::<D, DOF, Mem, Sc>(sim, 0.5 * dt)); // bface <- B*

    // e_g* = e_g^0 + (dt/2) qdot^0, frozen in `slip_ge` for the solve and the commit.
    each(&|sim| {
        let ws = slip_workspace(sim);
        if let Some(gas_energy) = ws.gas_energy.as_ref() {
            dispatch_fields_each::<Sc, Mem, D>(
                KernelId::FieldAxpyShift { ndim: D as u8 }.name(),
                &sim.geom.interior,
                &[&ws.dissipation],
                &[gas_energy],
                &[0i32; 3][..D],
                &[Sc::from_f64(0.5 * dt)],
            );
        }
    });
    // production in-plane bcell <- interp(B*) (bface holds B*): freeze A*, and capture the frozen
    // predictor cell field after the interpolation, so it is interp(B*) with B_z*.
    each(&|sim| {
        interp_bcell(sim);
        for d in 0..DOF {
            field_copy_over(
                &sim.geom.interior,
                &mhd(sim).bcell[d],
                &slip_workspace(sim).frozen_bcell.b[d],
            );
        }
    });

    // the Krylov vectors start as complete copies of B^0, so a closing face on a non-periodic
    // boundary and every halo carry the substep input through to the candidate untouched; the
    // recurrence then acts on the interior faces and cells alone.
    each(&|sim| {
        mixed_copy_all(
            slip_vector(sim, SlipVector::Input),
            slip_vector(sim, SlipVector::Iterate),
        );
        mixed_copy_all(
            slip_vector(sim, SlipVector::Input),
            slip_vector(sim, SlipVector::Rhs),
        );
    });

    // rhs = (I - dt/2 L*) B^0.
    apply_operator_tiles(
        stores,
        shape,
        gamma,
        &vectors(SlipVector::Input),
        &vectors(SlipVector::OperatorDirection),
        halo,
    );
    each(&|sim| {
        mixed_lincomb(
            sim,
            1.0,
            slip_vector(sim, SlipVector::Rhs),
            -0.5 * dt,
            slip_vector(sim, SlipVector::OperatorDirection),
        )
    });

    // conjugate gradient on (I + dt/2 L*) x = rhs over the mixed complex, from x_0 = B^0: the
    // initial residual is then rhs - (I + dt/2 L*) B^0 = -dt L* B^0, the operator's action already
    // in hand, so a force-free field starts converged and the candidate is the input bit for bit.
    // the convergence target is the residual relative to the right-hand side's norm.
    each(&|sim| {
        mixed_lincomb(
            sim,
            0.0,
            slip_vector(sim, SlipVector::Residual),
            -dt,
            slip_vector(sim, SlipVector::OperatorDirection),
        );
        mixed_copy_interior(
            sim,
            slip_vector(sim, SlipVector::Residual),
            slip_vector(sim, SlipVector::Direction),
        );
    });
    let dot = |a: SlipVector, b: SlipVector| {
        mixed_dot_tiles(
            stores,
            &vectors(a),
            &vectors(b),
            &vectors(SlipVector::Product),
            halo,
        )
    };
    let rhs_norm = dot(SlipVector::Rhs, SlipVector::Rhs).sqrt();
    let r0 = dot(SlipVector::Residual, SlipVector::Residual).sqrt();
    let target = tol * rhs_norm.max(1e-300);
    let mut rs = r0 * r0;
    let mut iterations = 0;
    let mut final_res = r0;
    for it in 0..max_iter {
        if final_res <= target {
            break;
        }
        halo.pass(u32::try_from(it + 1).expect("the iteration count fits the pass counter"));
        apply_operator_tiles(
            stores,
            shape,
            gamma,
            &vectors(SlipVector::Direction),
            &vectors(SlipVector::OperatorDirection),
            halo,
        );
        each(&|sim| {
            mixed_lincomb(
                sim,
                0.5 * dt,
                slip_vector(sim, SlipVector::OperatorDirection),
                1.0,
                slip_vector(sim, SlipVector::Direction),
            )
        });
        let alpha = rs / dot(SlipVector::Direction, SlipVector::OperatorDirection);
        each(&|sim| {
            mixed_lincomb(
                sim,
                1.0,
                slip_vector(sim, SlipVector::Iterate),
                alpha,
                slip_vector(sim, SlipVector::Direction),
            );
            mixed_lincomb(
                sim,
                1.0,
                slip_vector(sim, SlipVector::Residual),
                -alpha,
                slip_vector(sim, SlipVector::OperatorDirection),
            );
        });
        let rs_new = dot(SlipVector::Residual, SlipVector::Residual);
        final_res = rs_new.sqrt();
        iterations = it + 1;
        if final_res <= target {
            break;
        }
        let beta = rs_new / rs;
        each(&|sim| {
            mixed_lincomb(
                sim,
                beta,
                slip_vector(sim, SlipVector::Direction),
                1.0,
                slip_vector(sim, SlipVector::Residual),
            )
        });
        rs = rs_new;
    }
    let converged = final_res <= target;

    // restore production state: every stored face (and cell B_z) returns to B^0 and the in-plane
    // bcell is reinterpolated. the solve mutates neither bface, bcell, nor cons.nrg.
    each(&|sim| {
        if converged {
            mixed_copy_all(
                slip_vector(sim, SlipVector::Iterate),
                slip_vector(sim, SlipVector::Candidate),
            );
        }
        let ws = slip_workspace(sim);
        restore_bface(sim, &ws.input);
        if let Some(z) = ws.z.as_ref() {
            field_copy_over(z.input.domain(), &z.input, &mhd(sim).bcell[oop]);
        }
        interp_bcell(sim);
    });

    MagneticSlipSolveReceipt {
        iterations,
        initial_residual_norm: r0,
        final_residual_norm: final_res,
        requested_tolerance: tol,
        converged,
    }
}

/// commit a converged magnetic-slip candidate into the production state. the CT slip operator
/// dissipates face-Hodge magnetic energy `Q_h = -dM_face`; the per-cell midpoint dissipation
/// `q_c = dt (R J^{1/2})_c . F_q,c >= 0` sums to it, and every slip body books the heat its own
/// shell released as its slip-heat receipt. on an adiabatic closure the conserved state tracks the
/// cell-centred energy `M_cc`, and the change is deposited exactly through the face-to-cell defect
/// bridge, E_c += (M_cc^1 - M_cc^0) + q_c: on a 2.5D grid `M_cc` carries the interpolated in-plane
/// components and the cell B_z directly, `dM_cc = dM_xy,interp + (B_z^1)^2/2 - (B_z^0)^2/2`, the
/// defect living in the in-plane part alone; the gas internal energy then gains exactly `q_c` per
/// cell and the summed extended energy is invariant. on an isothermal closure the heat leaves the
/// system through the cooling bath, the receipt being its only record, so the face-Hodge magnetic
/// energy decreases by exactly the booked heat. finally set the physical field to the candidate
/// and reinterpolate bcell. cartesian, in the run's memory space.
pub fn magnetic_slip_commit<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
    gamma: f64,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    magnetic_slip_commit_tiles(&[sim], &SlipShape::of(sim), dt, gamma, &OwnHalo, true);
}

/// `magnetic_slip_commit` over the tiles of one level in lockstep. each body's heat adds the
/// stores' exact partials and rounds once; with `books` the first store books the whole level's
/// receipt, so a sum of the stores' body deltas holds it once
pub fn magnetic_slip_commit_tiles<const D: usize, const DOF: usize, Mem, Sc>(
    stores: &[&FieldStore<D, DOF, Mem, Sc>],
    shape: &SlipShape,
    dt: f64,
    gamma: f64,
    halo: &dyn SlipHalo<D, DOF, Mem, Sc>,
    books: bool,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let (has_energy, mixed) = (shape.has_energy, shape.mixed);
    let oop = D;
    let mhd = slip_mhd::<D, DOF, Mem, Sc>;
    let each = |f: &dyn Fn(&FieldStore<D, DOF, Mem, Sc>)| {
        for sim in stores {
            f(*sim);
        }
    };

    halo.pass(0);
    // B^{1/2} into ws.rhs; freeze bcell = B*; cell pass fills F_q = A(B*)(R B^{1/2}); qdot = R B . F_q.
    each(&|sim| {
        let ws = slip_workspace(sim);
        face_copy_all(&ws.candidate, &ws.rhs);
        for d in 0..D {
            field_lincomb_over(
                &physical_faces(&sim.geom.interior, d),
                0.5,
                &ws.rhs.b[d],
                0.5,
                &ws.input.b[d],
            );
        }
        if let Some(z) = ws.z.as_ref() {
            field_copy_over(z.candidate.domain(), &z.candidate, &z.rhs);
            field_lincomb_over(&sim.geom.interior, 0.5, &z.rhs, 0.5, &z.input);
        }
    });
    if mixed {
        let rhs: Vec<&Field<Sc, D, Mem>> = stores
            .iter()
            .map(|sim| &slip_workspace(*sim).z.as_ref().expect("2.5D member").rhs)
            .collect();
        halo.cells(stores, &rhs);
    }
    each(&|sim| {
        let ws = slip_workspace(sim);
        for d in 0..DOF {
            field_copy_over(
                &sim.geom.interior,
                &ws.frozen_bcell.b[d],
                &mhd(sim).bcell[d],
            );
        }
        restore_bface(sim, &ws.rhs);
    });
    halo.faces(stores);
    each(&|sim| zero_efield(sim));
    // on a 2.5D grid the B_z pass output lands in the scratch member; the commit reads F_q and the
    // dissipation alone here.
    let passes: Vec<SlipPass<'_, D, Mem, Sc>> = stores
        .iter()
        .map(|sim| {
            let z = slip_workspace(*sim).z.as_ref();
            SlipPass {
                bz: z.map(|z| (&z.rhs, &z.product)),
                heat: Some(SlipHeat {
                    dt,
                    bface_source: &mhd(*sim).bface.b,
                    bz_source: z.map(|z| &z.rhs),
                }),
            }
        })
        .collect();
    let sums = slip_emf_tiles(
        stores,
        shape,
        gamma,
        if mixed { dt } else { 0.0 },
        &passes,
        true,
        halo,
    );

    // the per-body heat receipt, Q_b = dt dV sum_c qdot_c^b, booked with the step's body deltas.
    if let (true, Some(first)) = (books, stores.first()) {
        if let Some(im) = first.immersed.as_ref() {
            let vol: f64 = first.geom.dx.iter().product();
            for (b, qdot_sum) in sums {
                let mut delta = symbi_ib::BodyDelta::<f64, D>::new(b);
                delta.slip_heat_delta = dt * vol * qdot_sum.value();
                im.diagnostics.accumulate(delta);
            }
        }
    }

    // set the physical field to the candidate B^1 (its periodic images regenerated) and
    // reinterpolate the in-plane bcell; on an adiabatic closure deposit E_c += dM_cc + dt qdot
    // with M_cc^0 read from the input.
    each(&|sim| restore_bface(sim, &slip_workspace(sim).candidate));
    halo.faces(stores);
    if mixed {
        each(&|sim| {
            let z = slip_workspace(sim).z.as_ref().expect("2.5D member");
            field_copy_over(z.candidate.domain(), &z.candidate, &mhd(sim).bcell[oop]);
        });
        let bz: Vec<&Field<Sc, D, Mem>> = stores.iter().map(|sim| &mhd(*sim).bcell[oop]).collect();
        halo.cells(stores, &bz);
    }
    each(&|sim| {
        interp_bcell(sim);
        if has_energy {
            let ws = slip_workspace(sim);
            match ws.z.as_ref() {
                Some(z) => slip_cell_pass(
                    sim,
                    "slip_commit_energy_2d",
                    dt,
                    &ws.input.b,
                    Some(&z.input),
                    &ws.dissipation,
                ),
                None => slip_cell_pass(
                    sim,
                    "slip_commit_energy_3d",
                    dt,
                    &ws.input.b,
                    None,
                    &ws.dissipation,
                ),
            }
        }
    });
}
