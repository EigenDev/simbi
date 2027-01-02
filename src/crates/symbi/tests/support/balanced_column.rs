// =============================================================================
// balanced_column.rs
//
// discrete hydrostatic initial data shared by the host and device tests.
// usage:
//   let column = class_root_column(ncells);
// =============================================================================

use super::{
    Boundaries, BoundaryType, CFL, Cartesian, Density, G_OFFSET, GAMMA, GM, Hier, Hierarchy,
    IdealGas, K0, Kset, Mem, Newtonian, Pressure, Prim, ProlongOrder, RefinementRegion, Sim,
    hydrostatic,
};
use symbi::prelude::Solver;
use symbi_xpu::MemoryStorage;
#[path = "mechanical_column.rs"]
mod mechanical_column;

/// the root column in the mechanical balanced scheme's own discrete class (Kaeppeli &
/// Mishra, A&A 587, A94, 2016): densities are the isentropic profile at the root cell
/// centers, pressures follow the piecewise-constant-density segment sums of `-rho dphi`
/// on the root center/face ladder, marched inward from the outer wall where the
/// pressure only grows. this column is the discrete fixed point of balanced
/// reconstruction with a contact-resolving solver; the analytic isentrope sits O(h^2) off it and rings.
pub(super) fn class_root_column(ncells: usize) -> Vec<(f64, f64)> {
    mechanical_column::mechanical_column(
        ncells,
        |x| hydrostatic([x]).rho(),
        |x| -GM / (x + G_OFFSET),
        |rho| K0 * rho.powf(GAMMA),
    )
}

/// the class seed at global coordinate `x`. root cells take the class column; fine
/// cells take their parent segment's own continuation — density copied from the parent,
/// pressure on the parent's linear-in-phi segment — which lies in the fine lattice's
/// own discrete class because the density switches at a face the two lattices share,
/// so the whole two-level hierarchy is seeded on one consistent mechanical equilibrium.
fn class_seed(col: &[(f64, f64)], ncells: usize, x: f64, fine: bool) -> Prim<f64, 1> {
    let h = 1.0 / ncells as f64;
    let phi = |x: f64| -GM / (x + G_OFFSET);
    let j = ((x / h) as usize).min(ncells - 1);
    let (rho, pre_parent) = col[j];
    let pre = if fine {
        let xc = (j as f64 + 0.5) * h;
        pre_parent + rho * (phi(xc) - phi(x))
    } else {
        pre_parent
    };
    Prim::adiabatic(
        Density(rho),
        symbi_algebra::Tensor::new([0.0]),
        Pressure(pre),
    )
}

/// the 2-level hydrostatic seam seeded on the class column — the balanced gate's
/// builder. HLLC transmits the balanced pressure across a stationary contact.
pub(super) fn build_gravity_wb_class(
    regions: &[RefinementRegion<1>],
    ncells: usize,
    balanced: bool,
) -> Hier {
    let col = class_root_column(ncells);
    let coarse = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([ncells])
        .spacing([1.0 / ncells as f64])
        .boundaries(Boundaries::uniform(BoundaryType::Reflect))
        .cfl(CFL)
        .allocate()
        .expect("sim construction failed")
        .set_initial({
            let col = col.clone();
            move |x: [f64; 1]| class_seed(&col, ncells, x[0], false)
        })
        .build();
    // the plain control preserves its two-wave reference. both transfer
    // settings use the same contact-resolving solver in the balanced runs.
    let make = move |s: &Sim| {
        let solver = if balanced { Solver::Hllc } else { Solver::Hlle };
        Kset::new(GAMMA, CFL, &s.geom.allocated)
            .with_solver(solver)
            .unwrap()
            .well_balanced_reconstruction(balanced)
    };
    let ck = make(&coarse);
    let hier = Hierarchy::with_refinement(coarse, ck, regions, ProlongOrder::Ppm, make)
        .unwrap()
        .with_bodies(
            symbi_ib::BodyCollection::new().add(symbi_ib::Body::gravitational(
                0,
                symbi_algebra::Tensor::new([-G_OFFSET]),
                symbi_algebra::Tensor::zeros(),
                GM,
                1.0e-3,
                0.0,
            )),
        );
    for lvl in 1..hier.levels.len() {
        let col = col.clone();
        hier.levels[lvl]
            .state
            .seed_cells(move |x: [f64; 1]| class_seed(&col, ncells, x[0], true));
    }
    hier
}

/// the worst per-cell `K(x, t) / K(x, 0)` against the class seed, over every level. the
/// class column carries a per-cell adiabat, so the floor is each cell against its own
/// seed. the minimum measures the largest local deficit.
pub(super) fn worst_entropy_ratio_vs_class(
    hier: &Hier,
    col: &[(f64, f64)],
    ncells: usize,
) -> (f64, usize, f64) {
    let mut worst = f64::INFINITY;
    let mut worst_level = 0;
    let mut worst_x = f64::NAN;
    for (lvl, level) in hier.levels.iter().enumerate() {
        let st = &level.state;
        if Mem::IS_DEVICE_ACCESSIBLE {
            symbi::regimes::substrate_gpu::device_sync::<Mem>();
        }
        let rho = st.fields.prim.rho.view();
        let pre = st
            .fields
            .prim
            .pre
            .as_ref()
            .expect("adiabatic carries pressure")
            .view();
        for c in st.geom.interior.iter() {
            let r = *rho.at(c);
            assert!(r.is_finite() && r > 0.0 && pre.at(c).is_finite() && *pre.at(c) > 0.0);
            let x = st.geom.centroid([c[0] as isize])[0];
            let seed = class_seed(col, ncells, x, lvl > 0);
            let k_seed = seed.pre() / seed.rho().powf(GAMMA);
            let k = *pre.at(c) / r.powf(GAMMA) / k_seed;
            assert!(k.is_finite() && k > 0.0);
            if k < worst {
                worst = k;
                worst_level = lvl;
                worst_x = x;
            }
        }
    }
    assert!(worst.is_finite() && worst_x.is_finite());
    (worst, worst_level, worst_x)
}

#[test]
fn balanced_hlle_transports_mass_toward_the_outer_wall() {
    // the two-wave flux at equal pressure and zero speed points down
    // the density jump. the right wall has zero mass flux.
    let col = class_root_column(super::N);
    let sim = Sim::build(Newtonian, IdealGas { gamma: GAMMA }, Cartesian)
        .cells([super::N])
        .spacing([1.0 / super::N as f64])
        .boundaries(Boundaries::uniform(BoundaryType::Reflect))
        .cfl(CFL)
        .allocate()
        .unwrap()
        .set_initial({
            let col = col.clone();
            move |x: [f64; 1]| class_seed(&col, super::N, x[0], false)
        })
        .build();
    let kernels = Kset::new(GAMMA, CFL, &sim.geom.allocated)
        .with_solver(Solver::Hlle)
        .unwrap()
        .well_balanced_reconstruction(true);
    let mut column = Hierarchy::single(sim, kernels).with_bodies(
        symbi_ib::BodyCollection::new().add(symbi_ib::Body::gravitational(
            0,
            symbi_algebra::Tensor::new([-G_OFFSET]),
            symbi_algebra::Tensor::zeros(),
            GM,
            1.0e-3,
            0.0,
        )),
    );
    let last = super::N - 1;
    assert!(col[last - 1].0 > col[last].0);
    column.evolve_steps(1).unwrap();
    let root = &column.levels[0].state;
    assert_eq!(root.iteration, 1);
    if Mem::IS_DEVICE_ACCESSIBLE {
        symbi::regimes::substrate_gpu::device_sync::<Mem>();
    }
    let end = root.geom.interior.spaces[0].hi - 1;
    let wall = *root.fields.cons.den.view().at([end]);
    assert!(
        wall > col[last].0,
        "outer density {wall} at t={}",
        root.time
    );
    let initial: f64 = col.iter().map(|&(rho, _)| rho).sum();
    let after: f64 = root
        .geom
        .interior
        .iter()
        .map(|cell| *root.fields.cons.den.view().at(cell))
        .sum();
    assert!((after - initial).abs() <= 4. * super::N as f64 * f64::EPSILON * initial);
}
