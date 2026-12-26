// =============================================================================
// initial_data.rs
//
// drain Python iterators and place primitive rows, magnetic faces, and passive scalars.
//
// usage:
//   use crate::initial_data::drain_prims;
// =============================================================================

use crate::config::Config;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symbi_seed::global_lin;
use symbi_seed::magnetic::staggered_shape;
use symbi_seed::rows::OwnedRows;

/// the passive-scalar generator as one flat cell-centered buffer in the prim order (None or an
/// empty generator: an undyed run)
pub(super) fn drain_dye(chi_field: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<f64>> {
    let mut vals = Vec::new();
    if let Some(chi_field) = chi_field.filter(|f| !f.is_none()) {
        for v in chi_field.try_iter()? {
            vals.push(v?.extract::<f64>()?);
        }
    }
    Ok(vals)
}

/// drain a python primitive-generator into a flat per-cell buffer. each yielded
/// tuple is a hydro primitive row `(rho, v1, .., vD, pre)` of length `2 + D`,
/// in axis-0-fastest order (x inner) — matching both the python generators and
/// the checkpoint write convention. kept arity-generic (a `Vec<f64>` per cell)
/// so one drain serves every dimension.
pub(super) fn drain_prims(prim_gen: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
    let mut buf = Vec::new();
    for item in prim_gen.try_iter()? {
        let row: Vec<f64> = item?.extract()?;
        buf.push(row);
    }
    Ok(buf)
}

/// the physical component each of the three magnetic generators of a configuration holds, in
/// generator order. the generator of grid axis `d` holds the component along that axis on the
/// faces across it, and the generators out of the grid hold the remaining components at the
/// cell centers in ascending order. on the cylindrical (r, z) plane the generators hold
/// (B_r, B_z, B_phi), the components (0, 2, 1) of the cell vector (B_r, B_phi, B_z); on every
/// other grid generator `k` holds component `k`
pub(super) fn magnetic_components<const D: usize>(cfg: &Config) -> [usize; 3] {
    let axes: [usize; D] = if cfg.coord_system == "cylindrical" {
        symbi_sim::state::cyl_plane_axes::<D>(cfg.cyl_plane)
    } else {
        std::array::from_fn(|axis| axis)
    };
    symbi_sim::state::magnetic_source_components(&axes)
}

#[cfg(test)]
mod magnetic_component_tests {
    use symbi_seed::magnetic::cell_field;
    use symbi_sim::state::{CylPlane, cyl_plane_axes, magnetic_source_components};

    /// the generators of the (r, z) plane, radial faces, axial faces and the cell-centered
    /// azimuthal field, land in the cell vector (B_r, B_phi, B_z); every other grid keeps the
    /// generator order
    #[test]
    fn the_axial_faces_of_the_rz_plane_are_the_third_cell_component() {
        let rz = magnetic_source_components(&cyl_plane_axes::<2>(CylPlane::Rz));
        assert_eq!(rz, [0, 2, 1]);
        assert_eq!(cell_field(rz, [1.0, 2.0, 3.0]), [1.0, 3.0, 2.0]);
        let rphi = magnetic_source_components(&cyl_plane_axes::<2>(CylPlane::RPhi));
        assert_eq!(rphi, [0, 1, 2]);
        assert_eq!(cell_field(rphi, [1.0, 2.0, 3.0]), [1.0, 2.0, 3.0]);
        for plane in [CylPlane::Rz, CylPlane::RPhi] {
            assert_eq!(
                magnetic_source_components(&cyl_plane_axes::<1>(plane)),
                [0, 1, 2]
            );
            assert_eq!(
                magnetic_source_components(&cyl_plane_axes::<3>(plane)),
                [0, 1, 2]
            );
        }
    }
}

/// the rows and, for a magnetized run, the magnetic points of the tiles in `boxes`, asked of
/// the config's cell callback and point callback by global index, and the points evaluated.
/// a face on the rim of a tile is asked by each tile it bounds
pub(super) fn evaluate_owned(
    cells: &Bound<'_, PyAny>,
    points: Option<&Bound<'_, PyAny>>,
    boxes: &[(usize, Vec<usize>, Vec<usize>)],
    poles: Option<PoleRing>,
) -> PyResult<(OwnedRows, usize)> {
    let mut held = OwnedRows::default();
    let mut points_evaluated = 0usize;
    for (flat, lo, shape) in boxes {
        if let Some(points) = points {
            let mut components = Vec::with_capacity(3);
            for component in 0..3 {
                let extent = staggered_shape(component, shape);
                let values: Vec<f64> = points
                    .call1((component, lo.clone(), extent.clone()))?
                    .extract()?;
                if values.len() != extent.iter().product::<usize>() {
                    return Err(PyValueError::new_err(format!(
                        "magnetic component {component} of tile {flat} came back as {} values; its points number {}",
                        values.len(),
                        extent.iter().product::<usize>()
                    )));
                }
                points_evaluated += values.len();
                components.push(values);
            }
            // a tile beside a pole asks for the whole ring of azimuthal faces at its radial
            // cells and derives its pole faces from it, as the whole grid's seed does
            if let Some(ring) = poles.filter(|_| lo.len() == 3) {
                let (at, m): ([usize; 3], [usize; 3]) = (
                    std::array::from_fn(|ax| lo[ax]),
                    std::array::from_fn(|ax| shape[ax]),
                );
                for side in (0..2).filter(|&side| ring.sides[side]) {
                    let beside = if side == 0 { 0 } else { ring.n_theta - 1 };
                    if (side == 0 && at[1] != 0) || (side == 1 && at[1] + m[1] != ring.n_theta) {
                        continue;
                    }
                    let around: Vec<f64> = points
                        .call1((
                            2usize,
                            vec![at[0], beside, 0],
                            vec![m[0], 1, ring.n_phi + 1],
                        ))?
                        .extract()?;
                    if around.len() != m[0] * (ring.n_phi + 1) {
                        return Err(PyValueError::new_err(format!(
                            "the azimuthal faces of the ring beside a pole of tile {flat} came back as {} values; its points number {}",
                            around.len(),
                            m[0] * (ring.n_phi + 1)
                        )));
                    }
                    points_evaluated += around.len();
                    seat_pole_rows(&ring, &mut components[1], at, m, side, &|ii, kk| {
                        around[ii + m[0] * kk]
                    });
                }
            }
            held.hold_magnetic(*flat, components);
        }
        let (width, rows): (usize, Vec<f64>) =
            cells.call1((lo.clone(), shape.clone()))?.extract()?;
        held.hold_rows(*flat, shape, width, rows)
            .map_err(PyValueError::new_err)?;
    }
    Ok((held, points_evaluated))
}

#[cfg(test)]
mod seeded_pole_row_tests {
    use super::{PoleRing, seat_pole_rows};
    use std::f64::consts::{PI, TAU};

    const N: [usize; 3] = [3, 4, 16];

    fn ring() -> PoleRing {
        PoleRing {
            sides: [true, true],
            n_theta: N[1],
            n_phi: N[2],
            phi_lo: 0.3,
            dphi: TAU / N[2] as f64,
        }
    }

    /// the uniform cartesian field (bx, by, bz) scaled by 1 + the radial cell, on the azimuthal
    /// face `kk` of the whole grid
    fn b_phi(field: [f64; 3], ii: usize, kk: usize) -> f64 {
        let phi = 0.3 + kk as f64 * TAU / N[2] as f64;
        (1.0 + ii as f64) * (-field[0] * phi.sin() + field[1] * phi.cos())
    }

    /// the pole rows of a transverse field are its polar component at theta = 0 and theta = pi,
    /// of opposite signs, and an axial field leaves them at zero
    #[test]
    fn the_seeded_pole_rows_are_the_polar_component_of_the_transverse_field() {
        for field in [
            [0.7, 0.0, 0.0],
            [0.0, -0.4, 0.0],
            [0.3, 0.5, 0.9],
            [0.0, 0.0, 1.0],
        ] {
            for side in 0..2 {
                let mut faces = vec![f64::NAN; N[0] * (N[1] + 1) * N[2]];
                seat_pole_rows(&ring(), &mut faces, [0; 3], N, side, &|ii, kk| {
                    b_phi(field, ii, kk)
                });
                let row = if side == 0 { 0 } else { N[1] };
                let mut largest = 0.0f64;
                for ii in 0..N[0] {
                    for kk in 0..N[2] {
                        let phi = 0.3 + (kk as f64 + 0.5) * TAU / N[2] as f64;
                        let theta = side as f64 * PI;
                        let want = (1.0 + ii as f64)
                            * theta.cos()
                            * (field[0] * phi.cos() + field[1] * phi.sin());
                        let got = faces[ii + N[0] * (row + (N[1] + 1) * kk)];
                        assert!(
                            (got - want).abs() < 1.0e-13,
                            "field {field:?} side {side} at ({ii}, {kk}): {got} against {want}"
                        );
                        largest = largest.max(got.abs());
                    }
                }
                let transverse = field[0] != 0.0 || field[1] != 0.0;
                assert_eq!(
                    largest > 0.1,
                    transverse,
                    "field {field:?} side {side}: largest pole face {largest}"
                );
                // every face off the pole row is left as it was
                assert_eq!(
                    faces.iter().filter(|v| v.is_nan()).count(),
                    N[0] * N[1] * N[2]
                );
            }
        }
    }

    /// a tile cut in radius and azimuth holds the whole grid's pole rows bit for bit
    #[test]
    fn a_tile_seeds_the_whole_grids_pole_rows() {
        let field = [0.3, 0.5, 0.9];
        let (lo, m) = ([1usize, 0, 5], [2usize, N[1], 7]);
        for side in 0..2 {
            let mut whole = vec![0.0; N[0] * (N[1] + 1) * N[2]];
            seat_pole_rows(&ring(), &mut whole, [0; 3], N, side, &|ii, kk| {
                b_phi(field, ii, kk)
            });
            let mut tile = vec![0.0; m[0] * (m[1] + 1) * m[2]];
            seat_pole_rows(&ring(), &mut tile, lo, m, side, &|ii, kk| {
                b_phi(field, lo[0] + ii, kk)
            });
            let row = if side == 0 { 0 } else { N[1] };
            for ii in 0..m[0] {
                for kk in 0..m[2] {
                    let (a, b) = (
                        tile[ii + m[0] * (row + (m[1] + 1) * kk)],
                        whole[lo[0] + ii + N[0] * (row + (N[1] + 1) * (lo[2] + kk))],
                    );
                    assert!(
                        a != 0.0 && a.to_bits() == b.to_bits(),
                        "side {side} at ({ii}, {kk}): tile {a} against whole {b}"
                    );
                }
            }
        }
    }
}

/// drain the `staggered_bfields` list (one face-field generator per axis: bx, by,
/// bz) into flat per-axis buffers. each generator yields face values in
/// axis-0-fastest order over its staggered (ni+dx)x(nj+dy)x(nk+dz) extent.
pub(super) fn drain_bfields(staggered: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
    let mut bufs = Vec::new();
    for axis_gen in staggered.try_iter()? {
        let axis_gen = axis_gen?;
        let mut buf = Vec::new();
        for v in axis_gen.try_iter()? {
            buf.push(v?.extract::<f64>()?);
        }
        bufs.push(buf);
    }
    Ok(bufs)
}

/// the ring of azimuthal faces the seeded pole faces of a spherical run follow from
#[derive(Clone, Copy)]
pub(super) struct PoleRing {
    /// whether the low and the high polar bound lie on the polar axis
    pub(super) sides: [bool; 2],
    pub(super) n_theta: usize,
    pub(super) n_phi: usize,
    pub(super) phi_lo: f64,
    pub(super) dphi: f64,
}

/// the pole ring of a magnetized run on a flat three-dimensional spherical grid holding the
/// full azimuth on equal cells, where a polar bound lies on the axis. the theta face on a pole
/// has zero area, and the run derives its field from the azimuthal faces of the ring beside it
/// (`symbi_sim::axis_ring`); the seed follows the same rule, so the cell field and the
/// conserved state built from the seeded faces hold the derived value
pub(super) fn pole_ring(cfg: &Config) -> Option<PoleRing> {
    let applies = cfg.regime.contains("mhd")
        && cfg.dims == 3
        && cfg.coord_system == "spherical"
        && cfg.spacetime == "minkowski"
        && cfg.x3_spacing == "linear";
    let span = cfg.dx[2] * cfg.n_cells[2] as f64;
    if !applies
        || cfg.n_cells[2] < 3
        || (span - std::f64::consts::TAU).abs() > 1.0e-9 * std::f64::consts::TAU
    {
        return None;
    }
    let on_axis = |theta: f64| theta.sin() * theta.sin() < 1.0e-18;
    let sides = [
        on_axis(cfg.x_lo[1]),
        on_axis(cfg.x_lo[1] + cfg.dx[1] * cfg.n_cells[1] as f64),
    ];
    (sides[0] || sides[1]).then_some(PoleRing {
        sides,
        n_theta: cfg.n_cells[1],
        n_phi: cfg.n_cells[2],
        phi_lo: cfg.x_lo[2],
        dphi: cfg.dx[2],
    })
}

/// write the pole faces on `side` of the theta component over a box of `m` cells whose first
/// cell is `lo` on the whole grid, axis 0 fastest: at each radial cell the transverse field of
/// the ring's azimuthal faces `b_phi(radial cell of the box, azimuthal face of the whole
/// grid)`, projected on the polar direction at the middle of each of the box's azimuthal cells
fn seat_pole_rows(
    ring: &PoleRing,
    theta_faces: &mut [f64],
    lo: [usize; 3],
    m: [usize; 3],
    side: usize,
    b_phi: &dyn Fn(usize, usize) -> f64,
) {
    let row = if side == 0 { 0 } else { m[1] };
    for ii in 0..m[0] {
        let faces: Vec<(f64, f64, f64)> = (0..ring.n_phi)
            .map(|kk| {
                (
                    ring.phi_lo + kk as f64 * ring.dphi,
                    ring.dphi,
                    b_phi(ii, kk),
                )
            })
            .collect();
        let transverse = symbi_sim::axis_ring::transverse_field(&faces);
        for kk in 0..m[2] {
            let phi = ring.phi_lo + ((lo[2] + kk) as f64 + 0.5) * ring.dphi;
            theta_faces[ii + m[0] * (row + (m[1] + 1) * kk)] =
                symbi_sim::axis_ring::pole_face_value(transverse, phi, side as u8);
        }
    }
}

/// the whole grid's seeded faces with their pole faces derived from the ring beside each pole
pub(super) fn seat_whole_pole_rows(cfg: &Config, bufs: &mut [Vec<f64>]) {
    let Some(ring) = pole_ring(cfg) else { return };
    if bufs.len() < 3 {
        return;
    }
    let n = cfg.n_cells;
    let (theta_faces, azimuthal) = {
        let (head, tail) = bufs.split_at_mut(2);
        (&mut head[1], &tail[0])
    };
    for side in (0..2).filter(|&side| ring.sides[side]) {
        let beside = if side == 0 { 0 } else { n[1] - 1 };
        seat_pole_rows(&ring, theta_faces, [0; 3], n, side, &|ii, kk| {
            azimuthal[ii + n[0] * (beside + n[1] * kk)]
        });
    }
}

/// the whole grid's dye holds one concentration for each interior cell of the root grid. every
/// builder passes its dye through here ahead of its first read of a cell's concentration, so a
/// generator of another length is refused with both counts. an empty buffer is the dye of an
/// undyed run, and of a worker that holds the concentrations of its own tiles
pub(super) fn check_whole_grid_dye(chi_ic: &[f64], root_cells: usize) -> Result<(), String> {
    if !chi_ic.is_empty() && chi_ic.len() != root_cells {
        return Err(format!(
            "passive_scalar yielded {} values for {root_cells} interior cells",
            chi_ic.len()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod whole_grid_dye_tests {
    use super::check_whole_grid_dye;

    #[test]
    fn a_dye_of_the_root_cells_count_passes_and_an_empty_buffer_is_undyed() {
        assert_eq!(check_whole_grid_dye(&[0.5; 12], 12), Ok(()));
        assert_eq!(check_whole_grid_dye(&[], 12), Ok(()));
    }

    #[test]
    fn a_dye_one_value_short_or_long_is_refused_with_both_counts() {
        for yielded in [11usize, 13] {
            let refusal = check_whole_grid_dye(&vec![0.5; yielded], 12)
                .expect_err("a dye of another count is refused");
            assert_eq!(
                refusal,
                format!("passive_scalar yielded {yielded} values for 12 interior cells")
            );
        }
    }
}

/// seed a tile's passive scalar from the concentrations `chi_ic` of a grid of `n` cells, axis 0
/// fastest: cell by cell, the tile's local cell maps to the grid's cell (`tile_lo` + local
/// offset) and the conserved dye is rho * chi, the concentration narrowed once to the field
/// element. the grid is the whole one, or the tile itself with `tile_lo` at zero.
pub(super) fn seed_tile_dye<
    const D: usize,
    const DOF: usize,
    Mem: symbi::symbi_xpu::MemorySpace,
    Sc: symbi_sim::checkpoint::FieldScalar,
>(
    store: &symbi_sim::state::FieldStore<D, DOF, Mem, Sc>,
    chi_ic: &[f64],
    tile_lo: [usize; D],
    n: [usize; D],
) {
    let ilo: [isize; D] = std::array::from_fn(|ax| store.geom.interior.spaces[ax].lo);
    let cons_chi = store.fields.cons.chi_field().expect("cons chi");
    let prim_chi = store.fields.prim.chi_field().expect("prim chi");
    for c in store.geom.interior.iter() {
        // the stored cell's interior index, counted from the tile's first interior cell
        let idx: [isize; D] = std::array::from_fn(|ax| c[ax] - ilo[ax]);
        let chi = Sc::from_f64(chi_ic[global_lin(&tile_lo, &idx, &n)]);
        let rho = *store.fields.cons.den.view().at(c);
        cons_chi.view_mut().set(c, rho * chi);
        prim_chi.view_mut().set(c, chi);
    }
}

/// drain the tracer-cohort generator (None = no cohort field): one label per interior cell in
/// the gas state's traversal order, each in 0..=65534 (65535 marks injected material)
pub(super) fn drain_cohort(cohort_field: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<u16>> {
    let Some(cohort_field) = cohort_field.filter(|field| !field.is_none()) else {
        return Ok(Vec::new());
    };
    let mut vals = Vec::new();
    for value in cohort_field.try_iter()? {
        let cohort = value?.extract::<i64>()?;
        vals.push(u16::try_from(cohort).map_err(|_| {
            PyValueError::new_err(format!(
                "tracer cohort {cohort} is outside the supported range 0..=65534"
            ))
        })?);
    }
    if vals.iter().any(|&cohort| cohort == u16::MAX) {
        return Err(PyValueError::new_err(
            "tracer cohort 65535 is reserved for injected material",
        ));
    }
    Ok(vals)
}
