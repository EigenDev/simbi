// =============================================================================
// dye.rs
//
// transport a passive concentration with the Newtonian mass flux.
// usage:
//   flux(sim, pre);
//   update(sim, pre, dt, a0, ac);
// =============================================================================

use super::substrate_kernels::{
    ScalarBind, dispatch_named, geom_scalar, kernel_geom, motion_scalar, scalars_for,
};
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::ScalarRef;
use symbi_sim::state::FieldStore;
use symbi_xpu::MemoryStorage;

/// each cell divergence reads both bounding faces, including the outer high face.
pub(super) fn flux<
    const D: usize,
    const DOF: usize,
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    pre: &Field<Sc, D, Mem>,
) {
    if !sim.has_passive_scalar() {
        return;
    }
    for dd in 0..D {
        let mut band = sim.geom.interior.clone();
        band.spaces[dd].hi += 1;
        let name = format!("chi_flux_{dd}_{D}d");
        dispatch_named(sim, pre, None, dd, &name, &band, &[], &[]);
    }
}

/// the divergence uses the physical width of each cell at this stage.
pub(super) fn update<
    const D: usize,
    const DOF: usize,
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    pre: &Field<Sc, D, Mem>,
    dt: f64,
    a0: f64,
    ac: f64,
) {
    if !sim.has_passive_scalar() {
        return;
    }
    let (x_lo_k, dx_k) = kernel_geom(
        &sim.geom.x_lo,
        &sim.geom.dx,
        &sim.geom.maps,
        sim.geom.coords,
        sim.motion.a,
    );
    let name = format!("chi_godunov_{D}d");
    let scalars = scalars_for(&name, |bind| {
        let ScalarBind::Ref(sref) = bind else {
            panic!("chi_godunov: unexpected spec scalar {bind:?}");
        };
        Sc::from_f64(match *sref {
            ScalarRef::Dt => dt,
            ScalarRef::A0 => a0,
            ScalarRef::Ac => ac,
            other => motion_scalar(&sim.motion, sim.geom.coords, D, other)
                .or_else(|| {
                    geom_scalar(
                        &x_lo_k,
                        &dx_k,
                        &sim.geom.maps,
                        &sim.geom.index_offset,
                        other,
                    )
                })
                .unwrap_or_else(|| panic!("chi_godunov: unexpected scalar {other:?}")),
        })
    });
    dispatch_named(sim, pre, None, 0, &name, &sim.geom.interior, &[], &scalars);
    // the dye concentration recovery: prim.chi = cons.chi / den, against the
    // stage-final density (fofc has already spliced by this phase).
    let cname = format!("chi_c2p_{D}d");
    dispatch_named(sim, pre, None, 0, &cname, &sim.geom.interior, &[], &[]);
}
