// =============================================================================
// slip_cells.rs
//
// evaluate magnetic slip in cells and interpolate to edges.
//
// usage:
//   slip_cells_3d(sim, gamma, heat, receipts);
// =============================================================================

use super::face_algebra::{field_copy_over, field_fill_over, field_lincomb_over};
use super::resistive::refuse_graded_axes;
use super::slip_operator::slip_cell_pass;
use super::{CtEdgeMap, SlipHeat};
use crate::regimes::substrate_kernels::{
    bind_by_manifest, body_scalar, ct_role, dispatch_fields_each, geom_scalar, scalars_for,
};
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_exec::engine::field_sum_exact;
use symbi_exec::exact_sum::ExactSum;
use symbi_grid::Field;
use symbi_ir::{CtCellCt, CtEdgeCt, CtFaceCt, CtScratch, FieldBind, ScalarRef};
use symbi_sim::state::FieldStore;
use symbi_xpu::MemorySpace;

/// the body-independent scalars of a scatter pass: the substep and the grid.
fn scatter_scalar<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
    name: &str,
    bind: &symbi_ir::ScalarBind,
) -> Sc
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    use symbi_ir::ScalarBind;
    Sc::from_f64(match bind {
        ScalarBind::Ref(ScalarRef::Dt) => dt,
        ScalarBind::Ref(other) => geom_scalar(
            &sim.geom.x_lo,
            &sim.geom.dx,
            &sim.geom.maps,
            &sim.geom.index_offset,
            *other,
        )
        .unwrap_or_else(|| panic!("{name}: unexpected scalar {other:?}")),
        o => panic!("{name}: unexpected scalar {o:?}"),
    })
}

/// accumulate each body's local heating before the next body reuses the
/// scratch. a receipt also needs the unrounded sum over the owned cells.
fn deposit_heat<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    workspace: &symbi_sim::state::MagneticSlipWorkspace<D, DOF, Mem, Sc>,
    body: usize,
    heat: SlipHeat<'_, D, Mem, Sc>,
    receipts: Option<&mut [(usize, ExactSum)]>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let kernel = match D {
        2 => "slip_dissipation_2d",
        3 => "slip_dissipation_3d",
        _ => unreachable!("magnetic slip requires a 2.5D or 3D grid"),
    };
    let rate = &workspace.dissipation_body;
    slip_cell_pass(sim, kernel, heat.dt, heat.bface_source, heat.bz_source, rate);
    let interior = &sim.geom.interior;
    field_lincomb_over(interior, 1.0, &workspace.dissipation, 1.0, rate);
    if let Some(receipts) = receipts {
        let (_, total) = receipts
            .iter_mut()
            .find(|(index, _)| *index == body)
            .expect("the level carries the store's slip bodies");
        total.merge(&field_sum_exact(rate, interior));
    }
}

/// the cell pass of the 3D slip operator: every slip body's F_q = A_b(B_q) R J summed into the
/// slip-quadrature scratch over the interior, and with a heat request each body's dissipation rate
/// staged and summed into the workspace total. receipts accumulate across stores.
pub(super) fn slip_cells_3d<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    gamma: f64,
    heat: Option<SlipHeat<'_, D, Mem, Sc>>,
    mut receipts: Option<&mut [(usize, ExactSum)]>,
) -> Option<()>
where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    use symbi_ir::{FieldRef, ScalarBind, StateComp, StateSlot};
    let Some(im) = sim.immersed.as_ref() else {
        return None;
    };
    let bodies = &im.bodies;
    let Some(slip_q) = sim
        .fields
        .mhd
        .as_ref()
        .and_then(|m| m.slip_quadrature.as_ref())
    else {
        return None;
    };
    refuse_graded_axes(sim, "the magnetic slip (MagneticSpec::Slip)");
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let ws = mhd
        .magnetic_slip
        .as_ref()
        .expect("magnetic-slip workspace (allocated at attach_bodies for a slip body)");
    let interior = &sim.geom.interior;
    let has_energy = sim.fields.cons.nrg_field().is_some();
    let cell_name = if has_energy {
        "body_slip_quadrature_3d"
    } else {
        "body_slip_quadrature_3d_iso"
    };
    for c in 0..3 {
        field_fill_over(interior, &ws.quadrature.b[c], 0.0);
    }
    if heat.is_some() {
        field_fill_over(interior, &ws.dissipation, 0.0);
    }
    let mut any = false;
    for b in 0..bodies.len() {
        let symbi_ib::MagneticSpec::Slip {
            diffusivity_ratio,
            shell_width,
            slip_length_ratio,
            field_regularization,
            placement,
        } = bodies.get(b).spec.magnetic
        else {
            continue;
        };
        any = true;
        assert!(
            sim.geom.coords == symbi_geometry::Geometry::Cartesian && D == 3 && DOF == 3,
            "MagneticSpec::Slip is a 3D cartesian operator (staggered gather/scatter on the full CT \
             complex); the {:?} chart in {D}D with DOF {DOF} needs its own pass, not yet built",
            sim.geom.coords
        );
        let resolve = |bind: &ScalarBind| -> Sc {
            Sc::from_f64(match bind {
                ScalarBind::Spec(s) if &**s == "c_drain" => 1.0,
                ScalarBind::Spec(s) if &**s == "slip_w" => shell_width,
                ScalarBind::Spec(s) if &**s == "slip_placement" => placement,
                ScalarBind::Spec(s) if &**s == "slip_ell_ratio" => slip_length_ratio,
                ScalarBind::Spec(s) if &**s == "slip_b0" => field_regularization,
                ScalarBind::Spec(s) if &**s == "slip_d_b" => diffusivity_ratio,
                ScalarBind::Ref(ScalarRef::Gamma) | ScalarBind::Ref(ScalarRef::Cs) => gamma,
                ScalarBind::Ref(ScalarRef::Body { idx: 0, field }) => {
                    body_scalar::<D>(Some(bodies), b as u8, *field)
                }
                ScalarBind::Ref(other) => geom_scalar(
                    &sim.geom.x_lo,
                    &sim.geom.dx,
                    &sim.geom.maps,
                    &sim.geom.index_offset,
                    *other,
                )
                .unwrap_or_else(|| panic!("body_slip_emf: unexpected scalar {other:?}")),
                o => panic!("body_slip_emf: unexpected scalar {o:?}"),
            })
        };

        // cell pass: this body's F_q into the slip-quadrature scratch, over the interior.
        let cell_scalars = scalars_for(cell_name, &resolve);
        let cell_slot = |bind: &FieldBind| -> &Field<Sc, D, Mem> {
            match ct_role(bind) {
                Some(CtScratch::Cell(CtCellCt::SlipQuadrature(c))) => &slip_q[c.index()],
                Some(CtScratch::Cell(CtCellCt::SlipGasEnergy)) => ws
                    .gas_energy
                    .as_ref()
                    .expect("adiabatic gas-energy staging"),
                Some(CtScratch::Face(CtFaceCt::BFaceComp(c))) => &mhd.bface[c.index()],
                _ => match bind {
                    FieldBind::Ref(FieldRef::BCell(c)) => &mhd.bcell[*c as usize],
                    FieldBind::Ref(FieldRef::State {
                        slot: StateSlot::Cons,
                        comp,
                    }) => match comp {
                        StateComp::Den => &sim.fields.cons.den,
                        StateComp::Mom(k) => &sim.fields.cons.mom[*k as usize],
                        StateComp::Nrg => sim.fields.cons.nrg_field().expect("adiabatic nrg"),
                        o => panic!("body_slip_emf cell: unexpected cons component {o:?}"),
                    },
                    FieldBind::Ref(FieldRef::IsoCs2) => {
                        sim.fields.cs2.as_ref().expect("isothermal closure field")
                    }
                    o => panic!("body_slip_emf cell: unknown manifest slot '{}'", o.name()),
                },
            }
        };
        let (inputs, outputs) = bind_by_manifest(cell_name, cell_slot);
        dispatch_fields_each::<Sc, Mem, D>(
            cell_name,
            interior,
            &inputs,
            &outputs,
            &[],
            &cell_scalars,
        );
        if let Some(heat) = heat {
            deposit_heat(sim, ws, b, heat, receipts.as_deref_mut());
        }
        for c in 0..3 {
            field_lincomb_over(interior, 1.0, &ws.quadrature.b[c], 1.0, &slip_q[c]);
        }
    }
    if !any {
        return None;
    }
    for c in 0..3 {
        field_copy_over(interior, &ws.quadrature.b[c], &slip_q[c]);
    }
    Some(())
}

/// the edge pass of the 3D slip operator: `efield[dir] += (R^* F)_dir` from the slip-quadrature
/// scratch, its halo regenerated
pub(super) fn slip_edges_3d<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    use symbi_ir::ScalarBind;
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let slip_q = mhd
        .slip_quadrature
        .as_ref()
        .expect("slip quadrature scratch");
    // edge pass: efield[dir] += (R^* F)_dir, one kernel per edge direction.
    for dir in 0..3 {
        let name = format!("body_slip_emf_3d_{dir}");
        let scalars = scalars_for(&name, |bind: &ScalarBind| {
            scatter_scalar(sim, 0.0, &name, bind)
        });
        let edge_slot = |bind: &FieldBind| -> &Field<Sc, D, Mem> {
            match ct_role(bind) {
                Some(CtScratch::Edge(CtEdgeCt::Emf)) => &mhd.efield[dir],
                Some(CtScratch::Cell(CtCellCt::SlipQuadrature(c))) => &slip_q[c.index()],
                _ => panic!(
                    "body_slip_emf edge: unknown manifest slot '{}'",
                    bind.name()
                ),
            }
        };
        let (inputs, outputs) = bind_by_manifest(&name, edge_slot);
        dispatch_fields_each::<Sc, Mem, D>(
            &name,
            mhd.efield[dir].domain(),
            &inputs,
            &outputs,
            &[],
            &scalars,
        );
    }
}

/// the cell pass of the 2.5D slip operator: every slip body's F_q = A_b(B_q) R B, the current from
/// the production faces and `bz_operand`, summed into the slip-quadrature scratch over the
/// interior, with a heat request each body's dissipation rate staged and summed into the workspace
/// total. receipts accumulate across stores.
pub(super) fn slip_cells_2p5d<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    gamma: f64,
    dt: f64,
    bz_operand: &Field<Sc, D, Mem>,
    heat: Option<SlipHeat<'_, D, Mem, Sc>>,
    mut receipts: Option<&mut [(usize, ExactSum)]>,
) -> Option<()>
where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    use symbi_ir::{FieldRef, ScalarBind, StateComp, StateSlot};
    let Some(im) = sim.immersed.as_ref() else {
        return None;
    };
    let bodies = &im.bodies;
    let Some(slip_q) = sim
        .fields
        .mhd
        .as_ref()
        .and_then(|m| m.slip_quadrature.as_ref())
    else {
        return None;
    };
    refuse_graded_axes(sim, "the magnetic slip (MagneticSpec::Slip)");
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let ws = mhd
        .magnetic_slip
        .as_ref()
        .expect("magnetic-slip workspace (allocated at attach_bodies for a slip body)");
    let interior = &sim.geom.interior;
    let has_energy = sim.fields.cons.nrg_field().is_some();
    let cell_name = if has_energy {
        "body_slip_quadrature_2d"
    } else {
        "body_slip_quadrature_2d_iso"
    };
    for c in 0..3 {
        field_fill_over(interior, &ws.quadrature.b[c], 0.0);
    }
    if heat.is_some() {
        field_fill_over(interior, &ws.dissipation, 0.0);
    }
    let mut any = false;
    for b in 0..bodies.len() {
        let symbi_ib::MagneticSpec::Slip {
            diffusivity_ratio,
            shell_width,
            slip_length_ratio,
            field_regularization,
            placement,
        } = bodies.get(b).spec.magnetic
        else {
            continue;
        };
        any = true;
        assert!(
            sim.geom.coords == symbi_geometry::Geometry::Cartesian && D == 2 && DOF == 3,
            "the 2.5D magnetic slip is a cartesian x-y operator with three vector components; the \
             {:?} chart in {D}D with DOF {DOF} has no such operator",
            sim.geom.coords
        );
        let resolve = |bind: &ScalarBind| -> Sc {
            Sc::from_f64(match bind {
                ScalarBind::Spec(s) if &**s == "c_drain" => 1.0,
                ScalarBind::Spec(s) if &**s == "slip_w" => shell_width,
                ScalarBind::Spec(s) if &**s == "slip_placement" => placement,
                ScalarBind::Spec(s) if &**s == "slip_ell_ratio" => slip_length_ratio,
                ScalarBind::Spec(s) if &**s == "slip_b0" => field_regularization,
                ScalarBind::Spec(s) if &**s == "slip_d_b" => diffusivity_ratio,
                ScalarBind::Ref(ScalarRef::Gamma) | ScalarBind::Ref(ScalarRef::Cs) => gamma,
                ScalarBind::Ref(ScalarRef::Dt) => dt,
                ScalarBind::Ref(ScalarRef::Body { idx: 0, field }) => {
                    body_scalar::<D>(Some(bodies), b as u8, *field)
                }
                ScalarBind::Ref(other) => geom_scalar(
                    &sim.geom.x_lo,
                    &sim.geom.dx,
                    &sim.geom.maps,
                    &sim.geom.index_offset,
                    *other,
                )
                .unwrap_or_else(|| panic!("body_slip_emf_2p5d: unexpected scalar {other:?}")),
                o => panic!("body_slip_emf_2p5d: unexpected scalar {o:?}"),
            })
        };

        // cell pass: this body's F_q over the interior, the current from the faces and the
        // operand's B_z.
        let cell_scalars = scalars_for(cell_name, &resolve);
        let cell_slot = |bind: &FieldBind| -> &Field<Sc, D, Mem> {
            match ct_role(bind) {
                Some(CtScratch::Cell(CtCellCt::SlipQuadrature(c))) => &slip_q[c.index()],
                Some(CtScratch::Cell(CtCellCt::SlipGasEnergy)) => ws
                    .gas_energy
                    .as_ref()
                    .expect("adiabatic gas-energy staging"),
                Some(CtScratch::Cell(CtCellCt::SlipOperandBz)) => bz_operand,
                Some(CtScratch::Face(CtFaceCt::BFaceComp(c))) => &mhd.bface[c.index()],
                _ => match bind {
                    FieldBind::Ref(FieldRef::BCell(c)) => &mhd.bcell[*c as usize],
                    FieldBind::Ref(FieldRef::State {
                        slot: StateSlot::Cons,
                        comp,
                    }) => match comp {
                        StateComp::Den => &sim.fields.cons.den,
                        StateComp::Mom(k) => &sim.fields.cons.mom[*k as usize],
                        StateComp::Nrg => sim.fields.cons.nrg_field().expect("adiabatic nrg"),
                        o => panic!("body_slip_emf_2p5d cell: unexpected cons component {o:?}"),
                    },
                    FieldBind::Ref(FieldRef::IsoCs2) => {
                        sim.fields.cs2.as_ref().expect("isothermal closure field")
                    }
                    o => panic!(
                        "body_slip_emf_2p5d cell: unknown manifest slot '{}'",
                        o.name()
                    ),
                },
            }
        };
        let (inputs, outputs) = bind_by_manifest(cell_name, cell_slot);
        dispatch_fields_each::<Sc, Mem, D>(
            cell_name,
            interior,
            &inputs,
            &outputs,
            &[],
            &cell_scalars,
        );
        if let Some(heat) = heat {
            deposit_heat(sim, ws, b, heat, receipts.as_deref_mut());
        }
        for c in 0..3 {
            field_lincomb_over(interior, 1.0, &ws.quadrature.b[c], 1.0, &slip_q[c]);
        }
    }
    if !any {
        return None;
    }
    for c in 0..3 {
        field_copy_over(interior, &ws.quadrature.b[c], &slip_q[c]);
    }
    Some(())
}

/// the edge and out-of-plane passes of the 2.5D slip operator from the slip-quadrature scratch, its
/// halo regenerated: the corner z-edge EMF, and `bz_out -= dt (D_x F_y - D_y F_x)`
pub(super) fn slip_edges_2p5d<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
    bz_out: &Field<Sc, D, Mem>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    use symbi_ir::ScalarBind;
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let slip_q = mhd
        .slip_quadrature
        .as_ref()
        .expect("slip quadrature scratch");
    let interior = &sim.geom.interior;
    // edge pass: the corner z-edge EMF the 2D CT curl consumes.
    let edge = CtEdgeMap::<D>::grid_ordered(&sim.geom.axes)
        .unwrap_or_else(|e| panic!("body_slip_emf_2p5d: {e}"));
    let edge_name = "body_slip_emf_2d";
    let edge_scalars = scalars_for(edge_name, |bind: &ScalarBind| {
        scatter_scalar(sim, dt, edge_name, bind)
    });
    let edge_slot = |bind: &FieldBind| -> &Field<Sc, D, Mem> {
        match ct_role(bind) {
            Some(CtScratch::Edge(CtEdgeCt::Emf)) => &mhd.efield[edge.slot],
            Some(CtScratch::Cell(CtCellCt::SlipQuadrature(c))) => &slip_q[c.index()],
            _ => panic!(
                "body_slip_emf_2p5d edge: unknown manifest slot '{}'",
                bind.name()
            ),
        }
    };
    let (inputs, outputs) = bind_by_manifest(edge_name, edge_slot);
    dispatch_fields_each::<Sc, Mem, D>(
        edge_name,
        mhd.efield[edge.slot].domain(),
        &inputs,
        &outputs,
        &[],
        &edge_scalars,
    );

    // out-of-plane pass: B_z -= dt (D_x F_y - D_y F_x) on the operand slot.
    let bz_name = "body_slip_bz_2d";
    let bz_scalars = scalars_for(bz_name, |bind: &ScalarBind| {
        scatter_scalar(sim, dt, bz_name, bind)
    });
    let bz_slot = |bind: &FieldBind| -> &Field<Sc, D, Mem> {
        match ct_role(bind) {
            Some(CtScratch::Cell(CtCellCt::SlipOperandBz)) => bz_out,
            Some(CtScratch::Cell(CtCellCt::SlipQuadrature(c))) => &slip_q[c.index()],
            _ => panic!(
                "body_slip_emf_2p5d bz: unknown manifest slot '{}'",
                bind.name()
            ),
        }
    };
    let (inputs, outputs) = bind_by_manifest(bz_name, bz_slot);
    dispatch_fields_each::<Sc, Mem, D>(bz_name, interior, &inputs, &outputs, &[], &bz_scalars);
}
