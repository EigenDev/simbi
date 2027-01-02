// =============================================================================
// partitioned_tests_support.rs
//
// exercise the checkpoint contract for shared tiled fixtures.
//
// usage:
//   cargo test -p symbi-sim --lib checkpoint::
// =============================================================================

use super::{GlobalGrid, cell_datasets};
use crate::state::{Boundaries, BoundaryType, SimStateGeneric, Timestepping};

use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian_mhd::NewtonianMhd;
use symbi_xpu::{CpuSpace, HostMemory};

pub type Sim = SimStateGeneric<NewtonianMhd, 2, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
pub const NG: usize = 2;

/// the analytic value of field `tag` at global cell `g`: distinct per field and per cell.
pub fn value(tag: usize, g: [isize; 2]) -> f64 {
    1.0 + tag as f64 * 0.01 + 0.5 * g[0] as f64 + 0.125 * g[1] as f64
}

/// a blank 2.5D MHD tile whose interior starts at global index `offset` with `cells` cells,
/// on a log-spaced first axis.
pub fn blank(offset: [isize; 2], cells: [usize; 2]) -> Sim {
    let dx = [0.1, 0.25];
    let x_lo = [
        1.0 * 10f64.powf(0.05 * offset[0] as f64),
        offset[1] as f64 * dx[1],
    ];
    let mut sim = Sim::new(
        NewtonianMhd,
        IdealGas { gamma: 5.0 / 3.0 },
        Cartesian,
        cells,
        x_lo,
        dx,
        NG,
        Boundaries::uniform(BoundaryType::Outflow),
        0.4,
        Timestepping::Rk2,
        0,
    )
    .unwrap();
    sim.geom.set_maps([
        symbi_geometry::AxisMap::Log {
            start: x_lo[0],
            log_slope: 0.05,
        },
        symbi_geometry::AxisMap::Uniform {
            start: x_lo[1],
            dx: dx[1],
        },
    ]);
    sim
}

/// the distinct cell fields a state stores, each once: the cell-centered magnetic field
/// appears under both the primitive and the conserved bucket and carries one value.
pub fn unique_cell_fields(sim: &Sim) -> Vec<(String, &symbi_grid::Field<f64, 2, HostMemory>)> {
    let mut out: Vec<(String, &symbi_grid::Field<f64, 2, HostMemory>)> = Vec::new();
    for (_, name, field) in cell_datasets::<NewtonianMhd, 2, 3, HostMemory, _>(&sim.store) {
        if !out.iter().any(|(_, f)| std::ptr::eq(*f, field)) {
            out.push((name, field));
        }
    }
    out
}

/// `blank` with every cell and face field, halos included, set to the analytic function of
/// the global index, so tiles cut from one grid agree with the whole grid wherever both hold
/// a value.
pub fn tile(offset: [isize; 2], cells: [usize; 2]) -> Sim {
    let sim = blank(offset, cells);
    let int_lo = [
        sim.geom.interior.spaces[0].lo,
        sim.geom.interior.spaces[1].lo,
    ];
    let global = |c: [isize; 2]| [c[0] - int_lo[0] + offset[0], c[1] - int_lo[1] + offset[1]];
    for (tag, (_, field)) in unique_cell_fields(&sim).into_iter().enumerate() {
        let mut view = field.view_mut();
        for c in field.domain().iter() {
            view.set(c, value(tag, global(c)));
        }
    }
    let mhd = sim.fields.mhd.as_ref().unwrap();
    for d in 0..2 {
        let mut view = mhd.bface[d].view_mut();
        for c in mhd.bface[d].domain().iter() {
            view.set(c, value(100 + d, global(c)));
        }
    }
    mhd.bface_initialized
        .store(true, std::sync::atomic::Ordering::Relaxed);
    sim
}

/// every cell of the tile whose global index lies inside the file's cell box, and every face
/// of its owned face domain, against the analytic function.
pub fn assert_tile_matches_the_function(
    sim: &Sim,
    offset: [isize; 2],
    grid: &GlobalGrid<2>,
    label: &str,
) {
    let int_lo = [
        sim.geom.interior.spaces[0].lo,
        sim.geom.interior.spaces[1].lo,
    ];
    let global = |c: [isize; 2]| [c[0] - int_lo[0] + offset[0], c[1] - int_lo[1] + offset[1]];
    let ng = grid.ng as isize;
    let inside =
        |g: [isize; 2]| (0..2).all(|ax| g[ax] >= -ng && g[ax] < grid.cells[ax] as isize + ng);
    let mut checked = 0;
    for (tag, (name, field)) in unique_cell_fields(sim).into_iter().enumerate() {
        for c in field.domain().iter() {
            let g = global(c);
            if !inside(g) {
                continue;
            }
            let got = *field.view().at(c);
            assert_eq!(
                got.to_bits(),
                value(tag, g).to_bits(),
                "{label}: {name} at {c:?} (global {g:?}) = {got}"
            );
            checked += 1;
        }
    }
    let mhd = sim.fields.mhd.as_ref().unwrap();
    for d in 0..2 {
        for c in sim.geom.interior.extend(d, 0, 1).iter() {
            let got = *mhd.bface[d].view().at(c);
            assert_eq!(
                got.to_bits(),
                value(100 + d, global(c)).to_bits(),
                "{label}: B{} at {c:?}",
                d + 1
            );
            checked += 1;
        }
    }
    assert!(checked > 0, "{label}: nothing compared");
}

pub fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("symbi_partitioned_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}
