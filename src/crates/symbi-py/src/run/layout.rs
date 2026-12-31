// =============================================================================
// layout.rs
//
// turn configured axes and refinement regions into grids, tiles and seams.
//
// usage:
//  let grid = whole_grid::<D>(cfg);
// =============================================================================

use symbi::prelude::{Boundaries, BoundaryType};
use symbi::sim::decomp::{Partition, Topology};
use symbi::sim::refinement::{ProlongOrder, RefinementRegion};
use symbi_geometry::MotionState;
use symbi_sim::placement::{PlacedTile, WholeGrid};

use crate::config::Config;
use crate::kernels::ghost_width;

/// build `Boundaries<D>` from the flat (lo, hi per axis) config list, defaulting
/// to outflow for any face the config didn't specify.
pub(crate) fn boundaries_nd<const D: usize>(bcs: &[BoundaryType]) -> Boundaries<D> {
    Boundaries(std::array::from_fn(|ax| {
        let lo = bcs.get(2 * ax).copied().unwrap_or(BoundaryType::Outflow);
        let hi = bcs.get(2 * ax + 1).copied().unwrap_or(lo);
        [lo, hi]
    }))
}

/// the polar seam a decomposed run carries, in process or launched: a spherical shell gridded
/// over a pole, or a cylinder holding the R = 0 axis, with the azimuth wrapping and cut into
/// tiles. the ghost band beyond such a pole is the interior half a turn away on other tiles, so
/// the schedule carries antipodal transfers for it and the pole faces of the tiles are cuts. an
/// uncut azimuth needs none: the tile's own half-turn fill covers the band. admission holds a
/// gridded azimuth under an axis face to a periodic full turn of even cell count, the domain the
/// half-turn maps onto itself. `slab(azimuth, i)` is the i-th azimuth tile's interior cell count.
pub(super) fn polar_seam<const D: usize>(
    coord_system: &str,
    phys: &Boundaries<D>,
    topology: &symbi::sim::decomp::Topology<D>,
    counts: [usize; D],
    slab: impl Fn(usize, usize) -> usize,
) -> Option<symbi::sim::decomp::PolarSeam> {
    if D != 3 {
        return None;
    }
    let (mirror, azimuth) = match coord_system {
        "spherical" => (1, 2),
        "cylindrical" => (0, 1),
        _ => return None,
    };
    let sides = [phys.lo(mirror) == BoundaryType::Axis, phys.hi(mirror) == BoundaryType::Axis];
    if !(sides[0] || sides[1]) || !topology.is_periodic(azimuth) || counts[azimuth] < 2 {
        return None;
    }
    Some(symbi::sim::decomp::PolarSeam {
        mirror,
        sides,
        azimuth,
        slabs: (0..counts[azimuth]).map(|i| slab(azimuth, i)).collect(),
    })
}

/// a tile's pole faces on a seam are cuts the antipodal transfers fill
pub(super) fn seam_faces_as_cuts<const D: usize>(
    mut bnd: Boundaries<D>,
    seam: Option<&symbi::sim::decomp::PolarSeam>,
) -> Boundaries<D> {
    if let Some(s) = seam {
        for side in 0..2 {
            if s.sides[side] && bnd.0[s.mirror][side] == BoundaryType::Axis {
                bnd.0[s.mirror][side] = BoundaryType::CoarseFine;
            }
        }
    }
    bnd
}

/// what a decomposed run may carry once an axis wraps. closing the domain seam with exchanged
/// legs moves the periodic law out of the tile faces and into the schedule. what still reads a
/// tile's own faces to learn it is refused rather than approximated.
pub(crate) fn wrap_capability(periodic: bool, wb_reconstruction: bool, has_bodies: bool) -> Result<(), String> {
    if !periodic {
        return Ok(());
    }
    if wb_reconstruction && has_bodies {
        return Err(
            "a periodic axis with an immersed body cannot use the balance-aware \
                    reconstruction: the periodic images sit at different body potentials, so \
                    the isentrope carried across the seam is a real state change. use outflow \
                    or reflect walls, or run the plain reconstruction."
                .to_string(),
        );
    }
    Ok(())
}

/// the whole grid a run decomposes: the configured cells, origin, spacing, coordinate maps and
/// declared boundaries every tile is placed on.
pub(crate) fn whole_grid<const D: usize>(cfg: &Config) -> WholeGrid<D> {
    WholeGrid {
        cells: std::array::from_fn(|ax| cfg.n_cells[ax]),
        origin: std::array::from_fn(|ax| cfg.x_lo[ax]),
        spacing: std::array::from_fn(|ax| cfg.dx[ax]),
        maps: axis_maps::<D>(cfg),
        boundaries: boundaries_nd::<D>(&cfg.boundaries),
    }
}

/// the halo topology on the run's chart: a wrapping axis the metric depends on carries distinct
/// end faces. the radius of a cylinder or a sphere and the polar angle vary face areas and edge
/// lengths along themselves; a curved spacetime varies them along every axis.
pub(super) fn chart_topology<const D: usize>(cfg: &Config, whole: &WholeGrid<D>, counts: [usize; D]) -> Topology<D> {
    let curved = cfg.spacetime != "minkowski";
    let distinct = std::array::from_fn(|ax| {
        curved
            || match cfg.coord_system.as_str() {
                "cylindrical" => ax == 0,
                "spherical" => ax <= 1,
                _ => false,
            }
    });
    whole.topology(counts).with_distinct_ends(distinct)
}

/// build `RefinementRegion<D>` boxes from the flat per-region [lo_0, hi_0, lo_1,
/// hi_1, ..] bound lists the python config supplies (2 entries per axis).
pub(crate) fn refinement_regions_nd<const D: usize>(
    regions: &[Vec<f64>],
) -> Result<Vec<RefinementRegion<D>>, String> {
    if regions.is_empty() {
        return Err("refinement_enabled but no refinement_regions provided".to_string());
    }
    let mut out = Vec::with_capacity(regions.len());
    for r in regions {
        if r.len() < 2 * D {
            return Err(format!(
                "refinement region needs {} bounds (lo,hi per axis), got {}",
                2 * D,
                r.len()
            ));
        }
        out.push(RefinementRegion {
            x_lo: std::array::from_fn(|ax| r[2 * ax]),
            x_hi: std::array::from_fn(|ax| r[2 * ax + 1]),
        });
    }
    Ok(out)
}

/// clip each global refinement region to one tile's physical extent, keeping only the regions that
/// genuinely overlap (more than about half a cell on every axis, so region_to_domain rounds to at
/// least one cell). a tile-local patch survives in exactly one tile; a patch spanning a cut is split
/// into the abutting tiles, each clipped to its own slab, and the per-tile hierarchies share the cut
/// on the fine level, exchanged by `evolve_hierarchy_decomposed`.
///
/// the tile's corners and cell widths are the whole grid's face positions at the tile's own cell
/// indices, so on a log radial axis the far corner sits where the tile's last cell ends. the
/// survival test compares each clipped extent against the tile's narrowest cell, the "narrower
/// than half a cell" rule expressed so it holds when the cells differ in size.
pub(super) fn clip_regions_to_tile<const D: usize>(
    regions: &[RefinementRegion<D>],
    grid: &WholeGrid<D>,
    tile: &PlacedTile<D>,
) -> Vec<(RefinementRegion<D>, RefinementRegion<D>)> {
    let (origin, hi) = (tile.lower(grid), tile.upper(grid));
    let min_w = tile.narrowest_cell(grid);
    // region k refines level k, whose cells are 2^-k of the root's: a tile keeps the regions down
    // to the first one it holds no cell of, so its levels are the run's first levels in order
    let mut out = Vec::new();
    for (k, r) in regions.iter().enumerate() {
        let lo: [f64; D] = std::array::from_fn(|a| r.x_lo[a].max(origin[a]));
        let up: [f64; D] = std::array::from_fn(|a| r.x_hi[a].min(hi[a]));
        let level_w = 0.5f64.powi(k as i32);
        if !(0..D).all(|a| up[a] - lo[a] > 0.5 * min_w[a] * level_w) {
            break;
        }
        out.push((RefinementRegion { x_lo: lo, x_hi: up }, *r));
    }
    out
}

/// the coarse->fine prolongation order: degree above the reach of the evolution kernel
/// (plm -> ppm, ppm -> quartic), so refinement boundaries never drop a spatial order. pcm runs
/// the plm kernel at a zero slope and carries its reach, so it takes the plm prolongation.
pub(super) fn prolong_order_for(reconstruction: &str) -> ProlongOrder {
    match reconstruction {
        "ppm" => ProlongOrder::Quartic,
        _ => ProlongOrder::Ppm,
    }
}

/// the mesh-motion state from the config: static, homologous expansion (linear,
/// `a += a_dot*dt`, a_ddot = 0), or uniform cartesian translation. `scale_a0` /
/// `scale_adot` are the python scale-factor callables already evaluated at
/// start_time (the rust model integrates a from a constant rate).
pub(super) fn motion_state(cfg: &Config) -> MotionState<f64> {
    if !cfg.mesh_motion {
        MotionState::static_mesh()
    } else if cfg.is_homologous {
        MotionState::homologous(cfg.scale_a0, cfg.scale_adot)
    } else {
        // uniform translation keeps a = 1; a_dot is the translation velocity.
        MotionState::uniform(1.0, cfg.scale_adot)
    }
}

/// the tile partition for a decomposed run: the config's explicit per-axis cuts when
/// given, the balanced longest-axis heuristic otherwise. an explicit partition must
/// yield exactly `n_gpus` tiles, since each tile binds one device, and every partition
/// must carry the declared boundaries: an axis periodic on one face only stays uncut.
pub(crate) fn tile_partition<const D: usize>(n: [usize; D], cfg: &Config) -> Result<Partition<D>, String> {
    let partition = if cfg.decompose.is_empty() {
        Partition::auto(n, cfg.n_gpus)?
    } else {
        if cfg.decompose.len() != D {
            return Err(format!(
                "decompose carries {} axis cut lists for a {D}-dimensional run",
                cfg.decompose.len()
            ));
        }
        let cuts: [Vec<usize>; D] = std::array::from_fn(|ax| cfg.decompose[ax].clone());
        let partition = Partition::explicit(n, cuts)?;
        if partition.n_tiles() != cfg.n_gpus {
            return Err(format!(
                "decompose yields {} tiles for {} gpus; each tile binds one device",
                partition.n_tiles(),
                cfg.n_gpus
            ));
        }
        partition
    };
    // the declared boundaries the cuts must carry
    whole_grid::<D>(cfg).admits_cuts(partition.counts())?;
    // a tile's halo fills from the tiles beside it, so every tile spans at least the halo width
    let ng = ghost_width(cfg);
    let counts = partition.counts();
    for ax in 0..D {
        for k in 0..counts[ax] {
            let mut tc = [0; D];
            tc[ax] = k;
            let width = partition.tile_extents(tc)[ax].1;
            if width < ng {
                return Err(format!(
                    "tile {k} along axis {ax} spans {width} cell(s), fewer than the {ng}-cell halo the \
                     tiles beside it fill; place the cuts so every tile spans at least {ng} cells"
                ));
            }
        }
    }
    Ok(partition)
}

pub(crate) fn axis_maps<const D: usize>(cfg: &Config) -> Option<[symbi_geometry::AxisMap; D]> {
    use symbi_geometry::AxisMap;
    let spacings = [&cfg.x1_spacing, &cfg.x2_spacing, &cfg.x3_spacing];
    let ratios = [
        cfg.x1_spacing_ratio,
        cfg.x2_spacing_ratio,
        cfg.x3_spacing_ratio,
    ];
    if spacings[..D]
        .iter()
        .all(|spacing| spacing.eq_ignore_ascii_case("linear"))
    {
        return None;
    }
    Some(std::array::from_fn(|ax| {
        let spacing = spacings[ax];
        let start = cfg.x_lo[ax];
        let n = cfg.n_cells[ax] as f64;
        if spacing.eq_ignore_ascii_case("linear") {
            return AxisMap::Uniform {
                start,
                dx: cfg.dx[ax],
            };
        }
        if spacing.eq_ignore_ascii_case("log") {
            assert!(
                start > 0.0 && n > 0.0,
                "log spacing on x{} requires positive bounds",
                ax + 1
            );
            let end = start + cfg.dx[ax] * n;
            return AxisMap::Log {
                start,
                log_slope: (end / start).log10() / n,
            };
        }
        assert!(
            spacing.eq_ignore_ascii_case("geometric"),
            "unsupported x{} cell spacing '{}'",
            ax + 1,
            spacing
        );
        let ratio = ratios[ax];
        assert!(
            ratio.is_finite() && ratio > 0.0,
            "x{}_spacing_ratio must be positive and finite",
            ax + 1
        );
        let extent = cfg.dx[ax] * n;
        let width = if (ratio - 1.0).abs() < 1.0e-12 {
            cfg.dx[ax]
        } else {
            extent * (ratio - 1.0) / (ratio.powf(n) - 1.0)
        };
        AxisMap::Geometric {
            start,
            width,
            ratio,
        }
    }))
}

/// the global grid a decomposed run's tiles partition: the run's cell counts, origin, spacing
/// and coordinate maps, with the tiles' halo width.
pub(super) fn decomposed_grid<const D: usize>(cfg: &Config, ng: usize) -> symbi_sim::checkpoint::GlobalGrid<D> {
    symbi_sim::checkpoint::GlobalGrid {
        cells: std::array::from_fn(|ax| cfg.n_cells[ax]),
        interior_lo: [0; D],
        ng,
        x_lo: std::array::from_fn(|ax| cfg.x_lo[ax]),
        dx: std::array::from_fn(|ax| cfg.dx[ax]),
        maps: axis_maps::<D>(cfg),
    }
}

/// each tile's global interior offset per axis, in the partition's flat tile order
pub(super) fn tile_offsets<const D: usize>(partition: &Partition<D>) -> Vec<[isize; D]> {
    let counts = partition.counts();
    (0..partition.n_tiles())
        .map(|flat| {
            let tc = symbi::sim::decomp::unflatten(flat, counts);
            let ext = partition.tile_extents(tc);
            std::array::from_fn(|ax| ext[ax].0 as isize)
        })
        .collect()
}

/// the first periodic axis cut into tiles whose domain face the launch's refined patch reaches,
/// short of a patch spanning the whole axis: that patch has no face along it and its level, its
/// staggered faces included, wraps across the tiles as the root does
pub(crate) fn patch_on_periodic_face<const D: usize>(cfg: &Config) -> Result<Option<usize>, String> {
    let whole = whole_grid::<D>(cfg);
    let patch = launch_patch::<D>(cfg)?;
    let n: [usize; D] = std::array::from_fn(|ax| cfg.n_cells[ax]);
    let counts = tile_partition(n, cfg)?.counts();
    Ok((0..D).find(|&ax| {
        let spans = patch[ax].0 == 0 && patch[ax].1 >= cfg.n_cells[ax];
        whole.periodic(ax) && counts[ax] > 1 && (patch[ax].0 == 0 || patch[ax].1 >= cfg.n_cells[ax]) && !spans
    }))
}

/// the refined root patch of the launch's one region in root cells per axis, snapped as the
/// hierarchy snaps a region to its parent's cells
pub(super) fn launch_patch<const D: usize>(cfg: &Config) -> Result<[(usize, usize); D], String> {
    let regions = refinement_regions_nd::<D>(&cfg.refinement_regions)?;
    let r = &regions[0];
    let cell = |x: f64, ax: usize| ((x - cfg.x_lo[ax]) / cfg.dx[ax]).round();
    Ok(std::array::from_fn(|ax| (cell(r.x_lo[ax], ax) as usize, cell(r.x_hi[ax], ax) as usize)))
}

/// every refined level's patch in its parent's cells: the level-1 patch in root cells, then each
/// deeper patch from its parent patch's origin. region `k` refines level `k`, whose cells split the
/// root cells by `2^k`
pub(super) fn nested_patches<const D: usize>(cfg: &Config) -> Result<Vec<[(usize, usize); D]>, String> {
    let regions = refinement_regions_nd::<D>(&cfg.refinement_regions)?;
    let mut patches = Vec::with_capacity(regions.len());
    for (level, region) in regions.iter().enumerate() {
        let scale = 1usize.checked_shl(level as u32).ok_or("refinement depth exceeds the cell index range")?;
        let mut patch = [(0, 0); D];
        for (axis, extent) in patch.iter_mut().enumerate() {
            let cell = |x: f64| ((x - cfg.x_lo[axis]) / cfg.dx[axis] * scale as f64).round() as usize;
            let origin = if level == 0 { 0 } else { cell(regions[level - 1].x_lo[axis]) };
            let offset = |x| cell(x).checked_sub(origin).ok_or_else(|| {
                format!("refinement region {level} extends below its parent on axis {axis}")
            });
            *extent = (offset(region.x_lo[axis])?, offset(region.x_hi[axis])?);
        }
        patches.push(patch);
    }
    Ok(patches)
}

#[cfg(test)]
mod tile_clip_tests {
    use super::{PlacedTile, RefinementRegion, WholeGrid, clip_regions_to_tile};
    use symbi::sim::state::{Boundaries, BoundaryType};
    use symbi_geometry::AxisMap;

    // the clip reads the tile's far corner from the whole grid's faces. on a log radial axis the
    // cells widen outward, so a linear estimate `origin + cells * innermost width` falls well short
    // of where the tile's last cell ends and would drop a region that really overlaps the tile.
    // this region sits in that gap: inside the true extent, outside the linear estimate.
    #[test]
    fn log_tile_clipping_keeps_a_region_the_linear_extent_would_drop() {
        let (m, start) = (16usize, 1.5_f64);
        let slope = (400.0_f64 / start).log10() / 64.0;
        let map = AxisMap::Log { start, log_slope: slope };
        let uniform = AxisMap::Uniform { start: 0.0, dx: 1.0 };
        let grid = WholeGrid {
            cells: [64, 1, 1],
            origin: [start, 0.0, 0.0],
            spacing: [map.face(1) - map.face(0), 1.0, 1.0],
            maps: Some([map, uniform, uniform]),
            boundaries: Boundaries::uniform(BoundaryType::Outflow),
        };
        // the second tile of four along the radius
        let tile = PlacedTile { offset: [m, 0, 0], cells: [m, 1, 1], boundaries: Boundaries::uniform(BoundaryType::Outflow) };
        let (lo, true_hi) = (map.face(m as isize), map.face(2 * m as isize));
        let linear_hi = lo + m as f64 * (map.face(m as isize + 1) - lo);
        assert!(linear_hi < true_hi, "setup is vacuous: the linear extent {linear_hi} must fall short of {true_hi}");
        let r = RefinementRegion { x_lo: [0.5 * (linear_hi + true_hi), 0.0, 0.0], x_hi: [true_hi, 1.0, 1.0] };
        let kept = clip_regions_to_tile::<3>(&[r], &grid, &tile);
        assert_eq!(kept.len(), 1, "the clip dropped a region that overlaps the tile (true hi {true_hi}, linear hi {linear_hi})");
        assert_eq!(kept[0].0.x_hi[0], true_hi, "the clipped region ends at the tile's far face");
    }
}

#[cfg(test)]
mod tests {
    use super::wrap_capability;
    use symbi::sim::decomp::Topology;

    // the seam exists exactly when an axis face meets a wrapping azimuth cut into tiles, and
    // carries each azimuth tile's width
    #[test]
    fn a_polar_seam_needs_an_axis_face_on_a_wrapping_cut_azimuth() {
        use super::polar_seam;
        use symbi::sim::state::{Boundaries, BoundaryType::{Axis, Outflow, Periodic}};
        let pole = Boundaries([[Outflow, Outflow], [Axis, Axis], [Periodic, Periodic]]);
        let wrapping = Topology::wrapping([false, false, true]);
        let seam = polar_seam::<3>("spherical", &pole, &wrapping, [1, 1, 3], |_, i| [6, 4, 2][i]).expect("the seam");
        assert_eq!((seam.mirror, seam.azimuth, seam.sides, seam.slabs.clone()), (1, 2, [true, true], vec![6, 4, 2]));
        let open = Topology::wrapping([false, false, false]);
        assert!(polar_seam::<3>("spherical", &pole, &open, [1, 1, 3], |_, _| 4).is_none(), "the azimuth must wrap");
        assert!(polar_seam::<3>("spherical", &pole, &wrapping, [2, 1, 1], |_, _| 12).is_none(), "an uncut azimuth needs none");
        let walls = Boundaries([[Outflow, Outflow], [Outflow, Outflow], [Periodic, Periodic]]);
        assert!(polar_seam::<3>("spherical", &walls, &wrapping, [1, 1, 3], |_, _| 4).is_none(), "the pole must be an axis face");
    }

    // a run with no periodic face carries whatever it declares; the refusal is about the wrap.
    #[test]
    fn an_open_grid_carries_everything() {
        assert!(wrap_capability(false, true, true).is_ok());
    }

    // the balance-aware reconstruction reads a body potential across the seam, which the wrap
    // cannot make sound, so it is refused by name. each half alone is carried.
    #[test]
    fn a_wrapping_grid_refuses_what_it_cannot_carry() {
        assert!(wrap_capability(true, false, false).is_ok());
        assert!(wrap_capability(true, true, false).is_ok(), "balancing alone is fine");
        assert!(wrap_capability(true, false, true).is_ok(), "a body alone is fine");

        let bodies = wrap_capability(true, true, true).unwrap_err();
        assert!(bodies.contains("body potentials"), "{bodies}");
    }
}
