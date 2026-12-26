// =============================================================================
// tests.rs
//
// exercise the checkpoint contract for whole fields and mesh geometry.
//
// usage:
//   cargo test -p symbi-sim --lib checkpoint::
// =============================================================================

use super::metadata::regime_name;
use super::{
    Metadata, load_checkpoint, load_checkpoint_level, write_checkpoint, write_hierarchy_checkpoint,
};
use crate::state::{Boundaries, BoundaryType, SimState, Timestepping};
use symbi_io::{Hdf5Backend, IoBackend};

use symbi_geometry::Cartesian;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::newtonian::Newtonian;
use symbi_xpu::{CpuSpace, HostMemory};

type Sim = SimState<Newtonian, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;

// the regime slug a checkpoint records is the configuration vocabulary, so a restart parses
// it back into the enum the run was configured from.
#[test]
fn the_checkpoint_regime_slug_is_the_configuration_name() {
    assert_eq!(regime_name::<Newtonian, 3, f64>(&Newtonian), "newtonian");
    assert_eq!(
        regime_name::<symbi_hydro::newtonian_mhd::NewtonianMhd, 3, f64>(
            &symbi_hydro::newtonian_mhd::NewtonianMhd
        ),
        "nmhd"
    );
}

#[test]
fn mesh_centers_respect_the_interior_origin() {
    // a fine-level-like state: interior [8, 12)^3 on a global origin at -1.
    let interior_lo = [8isize; 3];
    let sim = Sim::new_at(
        Newtonian,
        IdealGas { gamma: 5.0 / 3.0 },
        Cartesian,
        interior_lo,
        [4; 3],
        [-1.0; 3],
        [0.125; 3],
        2,
        Boundaries::uniform(BoundaryType::Outflow),
        0.4,
        Timestepping::Rk2,
        0,
    )
    .unwrap();

    let dir = std::env::temp_dir().join("symbi_checkpoint_offset_origin");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("offset.h5");
    let path = path.to_str().unwrap();
    write_checkpoint(&sim, path, &Metadata::new()).unwrap();

    // the frozen v2.0 reader rebuilds cell centers from the geometry
    // description (global_cells + per-dim start/end), so verify that honors
    // the interior origin — reconstruct centers exactly as the reader does
    // (center_i = start + (i + 0.5) * (end - start) / n) and match centroid.
    let tree = Hdf5Backend.read(std::path::Path::new(path)).unwrap();
    let geometry = tree
        .find_group("level_0")
        .unwrap()
        .find_group("mesh")
        .unwrap()
        .find_group("geometry")
        .unwrap();
    for ax in 0..3 {
        let dim = geometry.find_group(&format!("dim_{ax}")).unwrap();
        let start = dim.find_attr("start").unwrap().as_f64("start").unwrap();
        let end = dim.find_attr("end").unwrap().as_f64("end").unwrap();
        let n = 4usize;
        let dx = (end - start) / n as f64;
        for ii in 0..n {
            let x = start + (ii as f64 + 0.5) * dx;
            let mut coord = [0isize; 3];
            coord[ax] = interior_lo[ax] + ii as isize;
            let expect = sim.geom.centroid(coord)[ax];
            assert!(
                (x - expect).abs() < 1e-14,
                "dim_{ax}[{ii}] reconstructs to {x} but the interior cell center is {expect}"
            );
        }
    }
}

#[test]
fn checkpoint_records_geometric_spacing_parameters() {
    let ratio = 0.9_f64;
    let cells = 8_usize;
    let width = (ratio - 1.0) / (ratio.powf(cells as f64) - 1.0);
    let maps = [
        symbi_geometry::AxisMap::Geometric {
            start: 0.0,
            width,
            ratio,
        },
        symbi_geometry::AxisMap::Uniform {
            start: 0.0,
            dx: 1.0,
        },
        symbi_geometry::AxisMap::Uniform {
            start: 0.0,
            dx: 1.0,
        },
    ];
    let mut sim = Sim::new(
        Newtonian,
        IdealGas { gamma: 5.0 / 3.0 },
        Cartesian,
        [cells, 1, 1],
        [0.0; 3],
        [1.0 / cells as f64, 1.0, 1.0],
        2,
        Boundaries::uniform(BoundaryType::Outflow),
        0.4,
        Timestepping::Rk2,
        0,
    )
    .unwrap();
    sim.geom.set_maps(maps);

    let dir = std::env::temp_dir().join("symbi_checkpoint_geometric_spacing");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("geometric.h5");
    write_checkpoint(&sim, path.to_str().unwrap(), &Metadata::new()).unwrap();

    let tree = Hdf5Backend.read(&path).unwrap();
    let dim = tree
        .find_group("level_0")
        .unwrap()
        .find_group("mesh")
        .unwrap()
        .find_group("geometry")
        .unwrap()
        .find_group("dim_2")
        .unwrap();
    assert_eq!(
        dim.find_attr("type").unwrap().as_str("type").unwrap(),
        "geometric"
    );
    assert!((dim.find_attr("ratio").unwrap().as_f64("ratio").unwrap() - ratio).abs() < 1.0e-14);
    assert!((dim.find_attr("start").unwrap().as_f64("start").unwrap()).abs() < 1.0e-14);
    assert!((dim.find_attr("end").unwrap().as_f64("end").unwrap() - 1.0).abs() < 1.0e-12);
}

#[test]
fn checkpoint_roundtrip_preserves_field_layout_2d() {
    // **restart round-trip gate**: write a checkpoint then load it; the conserved state must
    // come back identical. a non-square grid (5x3) seeded with an asymmetric pattern
    // (value = i + 100*j, distinct per field) makes any axis transpose between the gather
    // (`extract_field`) and scatter (`restore_field`) a loud failure — the bug that shipped
    // when the two walks used opposite axis orders (`0..D` vs `(0..D).rev()`).
    type Sim2 = SimState<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
    let build = || {
        Sim2::new_at(
            Newtonian,
            IdealGas { gamma: 5.0 / 3.0 },
            Cartesian,
            [0isize, 0],
            [5usize, 3],
            [0.0, 0.0],
            [0.2, 1.0 / 3.0],
            2,
            Boundaries::uniform(BoundaryType::Outflow),
            0.4,
            Timestepping::Rk2,
            0,
        )
        .unwrap()
    };

    let sim = build();
    let nrg = sim
        .fields
        .cons
        .nrg_field()
        .expect("Newtonian cons.nrg")
        .clone();
    for c in sim.geom.interior.iter() {
        let (i, j) = (c[0] as f64, c[1] as f64);
        sim.fields.cons.den.view_mut().set(c, 1.0 + i + 100.0 * j);
        sim.fields.cons.mom[0]
            .view_mut()
            .set(c, 10.0 + i + 100.0 * j);
        sim.fields.cons.mom[1]
            .view_mut()
            .set(c, 20.0 + i + 100.0 * j);
        nrg.view_mut().set(c, 30.0 + i + 100.0 * j);
    }

    let dir = std::env::temp_dir().join("symbi_checkpoint_roundtrip_2d");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("rt.h5");
    let path = path.to_str().unwrap();
    write_checkpoint(&sim, path, &Metadata::new()).unwrap();

    let mut loaded = build();
    load_checkpoint(&mut loaded, path).unwrap();

    let lnrg = loaded.fields.cons.nrg_field().unwrap();
    for c in sim.geom.interior.iter() {
        assert_eq!(
            *loaded.fields.cons.den.view().at(c),
            *sim.fields.cons.den.view().at(c),
            "cons.den transposed/garbled at {c:?}"
        );
        for k in 0..2 {
            assert_eq!(
                *loaded.fields.cons.mom[k].view().at(c),
                *sim.fields.cons.mom[k].view().at(c),
                "cons.mom_{k} transposed/garbled at {c:?}"
            );
        }
        assert_eq!(
            *lnrg.view().at(c),
            *nrg.view().at(c),
            "cons.nrg transposed/garbled at {c:?}"
        );
    }
}

#[test]
fn hierarchy_restart_restores_each_level_from_its_own_group() {
    type Sim1 = SimState<Newtonian, 1, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
    let build = || {
        Sim1::new_at(
            Newtonian,
            IdealGas { gamma: 5.0 / 3.0 },
            Cartesian,
            [0isize],
            [4usize],
            [0.0],
            [0.25],
            2,
            Boundaries::uniform(BoundaryType::Outflow),
            0.4,
            Timestepping::Rk2,
            0,
        )
        .unwrap()
    };
    let coarse = build();
    let fine = build();
    for coord in coarse.geom.interior.iter() {
        coarse.fields.cons.den.view_mut().set(coord, 2.0);
        fine.fields.cons.den.view_mut().set(coord, 7.0);
    }
    let dir = std::env::temp_dir().join("symbi_hierarchy_restart_levels");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("hierarchy.h5");
    let path = path.to_str().unwrap();
    write_hierarchy_checkpoint(&[&coarse, &fine], path, &Metadata::new()).unwrap();

    let mut loaded_coarse = build();
    let mut loaded_fine = build();
    load_checkpoint_level(&mut loaded_coarse, path, 0).unwrap();
    load_checkpoint_level(&mut loaded_fine, path, 1).unwrap();
    for coord in loaded_coarse.geom.interior.iter() {
        assert_eq!(*loaded_coarse.fields.cons.den.view().at(coord), 2.0);
        assert_eq!(*loaded_fine.fields.cons.den.view().at(coord), 7.0);
    }
}

#[test]
fn checkpoint_saves_full_allocated_field_including_ghosts() {
    // **truncation gate**: a cell-centered dataset must carry the full allocated extent
    // (interior + 2*ng) — otherwise a restart loses the halo the
    // next stencil reads before the first ghost-fill, and the reader's `halo_width` trim
    // would over-cut interior-only data. seed every allocated primitive cell (ghosts
    // included) and every interior conserved cell with a coord-unique value; assert (a) the
    // on-disk dataset volume is the padded volume, (b) every primitive cell, ghosts included,
    // and every interior conserved cell survive the write -> load round-trip byte-for-byte,
    // and (c) every conserved ghost holds the conserved state of its ghost primitives.
    type Sim2 = SimState<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
    let ng = 2usize;
    let build = || {
        Sim2::new_at(
            Newtonian,
            IdealGas { gamma: 5.0 / 3.0 },
            Cartesian,
            [0isize, 0],
            [5usize, 3],
            [0.0, 0.0],
            [0.2, 1.0 / 3.0],
            ng,
            Boundaries::uniform(BoundaryType::Outflow),
            0.4,
            Timestepping::Rk2,
            0,
        )
        .unwrap()
    };

    let sim = build();
    // a value unique per (coord) so a misplaced or dropped ghost is a loud failure.
    let seed = |c: [isize; 2]| 1000.0 + c[0] as f64 + 31.0 * c[1] as f64;
    let alloc = sim.fields.cons.den.domain().clone();
    let interior = sim.geom.interior.clone();
    let pre = sim
        .fields
        .prim
        .pre
        .as_ref()
        .expect("an adiabatic gas carries a pressure");
    for c in alloc.iter() {
        sim.fields.prim.rho.view_mut().set(c, seed(c));
        pre.view_mut().set(c, 2.0 * seed(c));
        if interior.contains(c) {
            sim.fields.cons.den.view_mut().set(c, 3.0 * seed(c));
        }
    }

    let dir = std::env::temp_dir().join("symbi_checkpoint_fullfield");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("full.h5");
    let path = path.to_str().unwrap();
    write_checkpoint(&sim, path, &Metadata::new()).unwrap();

    // (a) the den dataset must hold the padded volume (5+2*ng)x(3+2*ng).
    let tree = Hdf5Backend.read(std::path::Path::new(path)).unwrap();
    let den_ds = tree
        .find_group("level_0")
        .unwrap()
        .find_group("conserved")
        .unwrap()
        .find_dataset("den")
        .unwrap();
    let on_disk = den_ds.data.as_f64().unwrap().len();
    assert_eq!(
        on_disk,
        alloc.volume(),
        "den dataset holds {on_disk} cells but the allocated field has {} (interior would be 15)",
        alloc.volume()
    );

    // (b) every primitive cell and every interior conserved cell round-trip; (c) the conserved
    // ghosts carry the conserved state of the ghost primitives (at rest, density = rho).
    let mut loaded = build();
    load_checkpoint(&mut loaded, path).unwrap();
    let loaded_pre = loaded.fields.prim.pre.as_ref().unwrap();
    let mut ghost_checked = 0usize;
    for c in alloc.iter() {
        let ghost = !interior.contains(c);
        assert_eq!(
            *loaded.fields.prim.rho.view().at(c),
            seed(c),
            "prim.rho lost/garbled at {c:?} (ghost={ghost})"
        );
        assert_eq!(
            *loaded_pre.view().at(c),
            2.0 * seed(c),
            "prim.pre lost/garbled at {c:?} (ghost={ghost})"
        );
        let den = *loaded.fields.cons.den.view().at(c);
        if ghost {
            assert_eq!(
                den,
                seed(c),
                "cons.den at ghost {c:?} is not the conserved state of its primitives"
            );
            ghost_checked += 1;
        } else {
            assert_eq!(den, 3.0 * seed(c), "cons.den lost/garbled at {c:?}");
        }
    }
    assert!(
        ghost_checked > 0,
        "test seeded no ghosts — allocation has no halo"
    );
}

#[test]
fn isothermal_checkpoints_record_the_sound_speed() {
    // the isothermal eos closes with p = cs^2 rho and stores no pressure
    // dataset, so cs must travel in metadata for readers to reconstruct
    // pressure-dependent fields. energy regimes must not carry the attr:
    // their sound speed varies per cell and a constant would be a lie.
    use symbi_hydro::IsoNewtonian;
    use symbi_hydro::eos::Isothermal;

    type IsoSim = SimState<IsoNewtonian, 2, Cartesian, Isothermal<f64>, CpuSpace, HostMemory>;
    let iso = IsoSim::new_at(
        IsoNewtonian,
        Isothermal { cs: 0.75 },
        Cartesian,
        [0isize, 0],
        [4usize, 4],
        [0.0, 0.0],
        [0.25, 0.25],
        2,
        Boundaries::uniform(BoundaryType::Outflow),
        0.4,
        Timestepping::Rk2,
        0,
    )
    .unwrap();

    let dir = std::env::temp_dir().join("symbi_checkpoint_iso_cs");
    std::fs::create_dir_all(&dir).unwrap();
    let iso_path = dir.join("iso.h5");
    write_checkpoint(&iso, iso_path.to_str().unwrap(), &Metadata::new()).unwrap();
    let tree = Hdf5Backend.read(&iso_path).unwrap();
    let meta = tree.find_group("metadata").unwrap();
    let cs = meta
        .find_attr("sound_speed")
        .expect("isothermal metadata must carry sound_speed")
        .as_f64("sound_speed")
        .unwrap();
    assert_eq!(cs, 0.75);

    type AdiSim = SimState<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
    let adi = AdiSim::new_at(
        Newtonian,
        IdealGas { gamma: 5.0 / 3.0 },
        Cartesian,
        [0isize, 0],
        [4usize, 4],
        [0.0, 0.0],
        [0.25, 0.25],
        2,
        Boundaries::uniform(BoundaryType::Outflow),
        0.4,
        Timestepping::Rk2,
        0,
    )
    .unwrap();
    let adi_path = dir.join("adi.h5");
    write_checkpoint(&adi, adi_path.to_str().unwrap(), &Metadata::new()).unwrap();
    let tree = Hdf5Backend.read(&adi_path).unwrap();
    let meta = tree.find_group("metadata").unwrap();
    assert!(
        meta.find_attr("sound_speed").is_none(),
        "energy-regime metadata must not carry a constant sound_speed"
    );
}
