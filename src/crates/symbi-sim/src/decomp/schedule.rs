// =============================================================================
// schedule.rs
//
// derive tile neighbors and clipped exchange regions from cuts, periodicity and polar
// seams.
//
// usage:
//   let schedule = Schedule::derive(counts, reach, &topology);
// =============================================================================

use super::exchange::ghost_strip;
use super::{flatten, unflatten};
use crate::atlas::FieldLayout;
use crate::state::{Boundaries, BoundaryType, FieldStore};
use symbi_algebra::{Domain, Side};
use symbi_xpu::MemorySpace;

/// which axes wrap. a periodic axis's first and last tiles are neighbors, so the schedule
/// carries a leg across that seam like any other; an open axis leaves its end tiles to the
/// physical boundary fill. `distinct_ends` marks a wrapping axis the metric depends on (a
/// radius, a polar angle): its first and last faces have different areas and edge lengths, so
/// the CT curl gives them different values from the same edge EMFs and each tile keeps its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Topology<const D: usize> {
    periodic: [bool; D],
    distinct_ends: [bool; D],
}

impl<const D: usize> Topology<D> {
    /// every axis open: the first and last tiles carry physical boundaries.
    pub fn open() -> Self {
        Self::wrapping([false; D])
    }

    /// the axes marked true wrap their end tiles onto each other; their end faces coincide.
    pub fn wrapping(periodic: [bool; D]) -> Self {
        Self {
            periodic,
            distinct_ends: [false; D],
        }
    }

    /// the axes marked true carry distinct first and last faces across their wrap.
    pub fn with_distinct_ends(self, distinct_ends: [bool; D]) -> Self {
        Self {
            distinct_ends,
            ..self
        }
    }

    pub fn is_periodic(&self, axis: usize) -> bool {
        self.periodic[axis]
    }

    /// the last face of the axis and its first face are one interface.
    pub fn ends_coincide(&self, axis: usize) -> bool {
        !self.distinct_ends[axis]
    }
}

/// one same-level halo transfer across a cut: the `hi` tile's first `reach` interior cells
/// fill the `lo` tile's hi ghosts, and the `lo` tile's last `reach` interior cells fill the
/// `hi` tile's lo ghosts, both along `axis`. `clip[b]` marks, per side of a transverse axis,
/// a ghost extent cut back to the interior: a side that a later axis's leg fills, which is what
/// carries a corner value to its diagonal neighbor through that later leg instead of over a
/// diagonal transfer. a side with no later leg keeps its ghosts in the strip, so the corner
/// beyond an outer face carries the neighbor's own fill of that face. tile indices are flat
/// over the tile grid (`flatten`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Leg<const D: usize> {
    pub axis: usize,
    pub lo: usize,
    pub hi: usize,
    pub clip: [[bool; 2]; D],
}

/// a polar axis face on a chart whose azimuth is gridded and cut into tiles. the ghost band
/// beyond the pole of a tile is the interior half a period away in the azimuth, which lives on
/// other tiles, so the schedule carries antipodal legs for it: `mirror` is the polar axis
/// (theta on a sphere, R on a cylinder), `sides` which of its faces are the axis, `azimuth`
/// the rotated axis, and `slabs` the interior cell count of every azimuth tile in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolarSeam {
    pub mirror: usize,
    pub sides: [bool; 2],
    pub azimuth: usize,
    pub slabs: Vec<usize>,
}

/// one antipodal transfer: `len` azimuth cells of the `src` tile's interior, starting `src_lo`
/// cells into its interior, fill the `dst` tile's ghost band beyond the pole on `side`,
/// starting `dst_lo` cells into the destination's interior. the mirrored rows are moved one at
/// a time, since the mirror reverses their order. an explicit cut whose half-turn image
/// straddles tiles yields several legs into the same band.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolarLeg<const D: usize> {
    pub side: Side,
    pub dst: usize,
    pub src: usize,
    pub dst_lo: isize,
    pub src_lo: isize,
    pub len: isize,
    pub clip: [[bool; 2]; D],
}

/// the ordered halo transfers a tile grid implies. derived once from the partition's tile
/// counts, the stencil reach, and the boundary topology; the exchange functions walk the legs
/// and move bytes, so neighbor discovery and pass ordering live in exactly one place and a
/// transport sees a leg at a time.
#[derive(Debug, Clone)]
pub struct Schedule<const D: usize> {
    counts: [usize; D],
    reach: usize,
    topology: Topology<D>,
    legs: Vec<Leg<D>>,
    seam: Option<PolarSeam>,
    polar: Vec<PolarLeg<D>>,
}

impl<const D: usize> Schedule<D> {
    /// axes in order, every adjacent tile pair along the current axis, plus the wrap pair on
    /// a periodic axis carrying more than one tile. an axis whose legs have run already holds
    /// valid ghosts, so a later axis keeps its full transverse extent there and the corner
    /// values ride along; an axis still to come is clipped back to the interior. `counts` is
    /// the partition's tile grid and `reach` the halo width the stencil declares.
    pub fn derive(counts: [usize; D], reach: usize, topology: &Topology<D>) -> Self {
        Self::derive_with_seam(counts, reach, topology, None)
    }

    /// `derive` plus the antipodal legs of a polar seam whose azimuth is cut. the legs of a
    /// pole tile run in its mirror axis's pass, after that axis's ordinary legs, so the axes
    /// still to come clip to the interior and carry the band's corners afterwards. a seam whose
    /// azimuth is uncut adds nothing: the tile's own half-turn fill covers it.
    pub fn derive_with_seam(
        counts: [usize; D],
        reach: usize,
        topology: &Topology<D>,
        seam: Option<PolarSeam>,
    ) -> Self {
        let total: usize = counts.iter().product();
        let mut legs = Vec::new();
        let mut polar = Vec::new();
        let mut processed = [false; D];
        // the sides of a transverse axis `b` that a later leg fills for the tile at `tc`: a cut
        // side (a tile beyond it, or the wrap of a periodic axis). the exchange of `axis` clips
        // its strip to the interior on those sides and keeps the ghosts on the others.
        let later_sides = |axis: usize, processed: &[bool; D], tc: [usize; D]| -> [[bool; 2]; D] {
            std::array::from_fn(|b| {
                if b == axis || processed[b] || counts[b] < 2 {
                    return [false; 2];
                }
                let wraps = topology.is_periodic(b);
                [tc[b] > 0 || wraps, tc[b] + 1 < counts[b] || wraps]
            })
        };
        for axis in 0..D {
            if let Some(seam) = seam.as_ref().filter(|s| s.mirror == axis) {
                polar.extend(polar_legs(counts, seam, |tc| {
                    later_sides(axis, &processed, tc)
                }));
            }
            for flat in 0..total {
                let tc = unflatten(flat, counts);
                let clip = later_sides(axis, &processed, tc);
                let wraps = tc[axis] + 1 == counts[axis];
                // a single tile on a periodic axis wraps onto itself, which its own boundary
                // fill already does; a cut periodic axis needs the end-to-end leg.
                if wraps && !(topology.is_periodic(axis) && counts[axis] > 1) {
                    continue;
                }
                let mut tc_hi = tc;
                tc_hi[axis] = if wraps { 0 } else { tc[axis] + 1 };
                legs.push(Leg {
                    axis,
                    lo: flat,
                    hi: flatten(tc_hi, counts),
                    clip,
                });
            }
            processed[axis] = true;
        }
        Self {
            counts,
            reach,
            topology: *topology,
            legs,
            seam,
            polar,
        }
    }

    /// the antipodal legs of the polar seam, in the order they run.
    pub fn polar_legs(&self) -> &[PolarLeg<D>] {
        &self.polar
    }

    /// the polar seam the schedule carries antipodal legs for.
    pub fn seam(&self) -> Option<&PolarSeam> {
        self.seam.as_ref()
    }

    /// every (tile, side) whose ghost band beyond the pole is filled by antipodal legs, once
    /// each; the band's odd components are negated after the legs land.
    pub fn polar_bands(&self) -> Vec<(usize, Side)> {
        let mut bands: Vec<(usize, Side)> = Vec::new();
        for leg in &self.polar {
            if !bands.contains(&(leg.dst, leg.side)) {
                bands.push((leg.dst, leg.side));
            }
        }
        bands
    }

    /// the schedule for a tile grid whose end tiles carry physical boundaries.
    pub fn open(counts: [usize; D], reach: usize) -> Self {
        Self::derive(counts, reach, &Topology::open())
    }

    pub fn legs(&self) -> &[Leg<D>] {
        &self.legs
    }

    pub fn reach(&self) -> usize {
        self.reach
    }

    pub fn counts(&self) -> [usize; D] {
        self.counts
    }

    /// whether the tile grid closes into a ring along `axis`. this is the domain's own law,
    /// which a tile's boundaries no longer carry: on a wrapping axis the two faces at the
    /// domain seam are declared as cuts, since the schedule's legs fill them.
    pub fn wraps(&self, axis: usize) -> bool {
        self.topology.is_periodic(axis)
    }

    pub fn n_tiles(&self) -> usize {
        self.counts.iter().product()
    }
}

/// the antipodal legs of one polar seam: for every tile on a declared pole face, the half-turn
/// image of its azimuth slab, split at the period's wrap and at every source tile boundary.
/// offsets are interior-relative cell indices on the azimuth axis.
fn polar_legs<const D: usize>(
    counts: [usize; D],
    seam: &PolarSeam,
    clip_of: impl Fn([usize; D]) -> [[bool; 2]; D],
) -> Vec<PolarLeg<D>> {
    let az = seam.azimuth;
    assert_eq!(
        seam.slabs.len(),
        counts[az],
        "one azimuth slab per azimuth tile"
    );
    if counts[az] < 2 {
        return Vec::new();
    }
    let n: usize = seam.slabs.iter().sum();
    assert!(
        n % 2 == 0,
        "a polar half-turn needs an even azimuth cell count, got {n}"
    );
    let half = n / 2;
    let offsets: Vec<usize> = seam
        .slabs
        .iter()
        .scan(0usize, |acc, &w| {
            let start = *acc;
            *acc += w;
            Some(start)
        })
        .collect();
    let total: usize = counts.iter().product();
    let mut legs = Vec::new();
    for (side_index, side) in [(0usize, Side::Lo), (1usize, Side::Hi)] {
        if !seam.sides[side_index] {
            continue;
        }
        for flat in 0..total {
            let tc = unflatten(flat, counts);
            let on_pole = if side == Side::Lo {
                tc[seam.mirror] == 0
            } else {
                tc[seam.mirror] + 1 == counts[seam.mirror]
            };
            if !on_pole {
                continue;
            }
            let clip = clip_of(tc);
            let (g0, w) = (offsets[tc[az]], seam.slabs[tc[az]]);
            // the destination slab [g0, g0 + w) reads the source [g0 + half, g0 + w + half)
            // modulo n: at most two unwrapped pieces, each intersected with every azimuth tile.
            let pieces = {
                let (a, b) = (g0 + half, g0 + w + half);
                if b <= n {
                    vec![(a, b, 0isize)]
                } else if a >= n {
                    vec![(a - n, b - n, 0isize)]
                } else {
                    vec![(a, n, 0isize), (0, b - n, (n - a) as isize)]
                }
            };
            for (a, b, dst_shift) in pieces {
                for (s_index, (&s_off, &s_w)) in offsets.iter().zip(&seam.slabs).enumerate() {
                    let lo = a.max(s_off);
                    let hi = b.min(s_off + s_w);
                    if lo >= hi {
                        continue;
                    }
                    let mut sc = tc;
                    sc[az] = s_index;
                    legs.push(PolarLeg {
                        side,
                        dst: flat,
                        src: flatten(sc, counts),
                        dst_lo: (lo - a) as isize + dst_shift,
                        src_lo: (lo - s_off) as isize,
                        len: (hi - lo) as isize,
                        clip,
                    });
                }
            }
        }
    }
    legs
}

/// the schedule a tile grid implies under `topology`, taking the halo width from the tiles
/// themselves. a wrapping axis needs every one of its tile faces declared `CoarseFine`,
/// including the two at the domain seam: a face declared periodic is refilled from its own
/// tile's opposite interior after the exchange, which is the whole domain only on an uncut
/// axis, and that refill would land on top of the wrap leg's cells.
pub fn schedule_of_tiles<
    const D: usize,
    const DOF: usize,
    M: MemorySpace,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
>(
    tiles: &[&FieldStore<D, DOF, M, Sc>],
    counts: [usize; D],
    topology: &Topology<D>,
) -> Schedule<D> {
    for ax in 0..D {
        debug_assert!(
            !(topology.is_periodic(ax)
                && counts[ax] > 1
                && tiles[0].boundaries.lo(ax) == BoundaryType::Periodic),
            "axis {ax} wraps across a cut, so its seam faces are exchanged rather than \
             filled: declare them CoarseFine"
        );
    }
    Schedule::derive(counts, tiles[0].geom.ng, topology)
}

/// a periodic face on a tile refills its ghosts from that tile's own opposite interior, which
/// is the far side of the domain only on an uncut axis. on a cut axis the domain seam is closed
/// by the schedule's end-to-end legs and its two faces are cuts, so a tile declaring a periodic
/// face there is refused before the march begins.
pub fn assert_cut_axes_declare_cuts<'a, const D: usize>(
    boundaries: impl IntoIterator<Item = &'a Boundaries<D>>,
    counts: [usize; D],
) {
    for bnd in boundaries {
        for ax in (0..D).filter(|&ax| counts[ax] > 1) {
            assert!(
                bnd.lo(ax) != BoundaryType::Periodic && bnd.hi(ax) != BoundaryType::Periodic,
                "axis {ax} is cut into {} tiles and a tile declares a periodic face on it; the \
                 domain seam of a cut axis is a cut filled by the schedule's wrap legs",
                counts[ax]
            );
        }
    }
}

/// the four regions a leg moves: the `lo` tile's hi-ghost strip with the `hi`-tile source that
/// fills it, and the `hi` tile's lo-ghost strip with the `lo`-tile source that fills it. every
/// index comes from the field layouts' own spans, so unequal tiles need no special case.
pub(crate) struct LegRegions<const D: usize> {
    pub(crate) lo_ghost: Domain<D>,
    pub(crate) hi_src: Domain<D>,
    pub(crate) hi_ghost: Domain<D>,
    pub(crate) lo_src: Domain<D>,
}

/// the regions of `leg` for one field, given that field's layout on the two tiles and the
/// width `h` it exchanges on the leg's axis: the cell halo for a cell field, the field's own
/// transverse halo for a face field. the clipped axes come back to the field's interior,
/// which on a face field's own axis is one face longer than the cells.
pub(crate) fn leg_regions<const D: usize>(
    lo: &FieldLayout<D>,
    hi: &FieldLayout<D>,
    leg: &Leg<D>,
    h: usize,
) -> LegRegions<D> {
    let h = h as isize;
    let axis = leg.axis;
    let i_hi_lo = lo.interior[axis].hi; // one past lo's last interior cell
    let i_lo_hi = hi.interior[axis].lo; // hi's first interior cell
    let lo_ghost = ghost_strip(lo, axis, Side::Hi, &leg.clip, h);
    let hi_ghost = ghost_strip(hi, axis, Side::Lo, &leg.clip, h);
    LegRegions {
        hi_src: lo_ghost.slab(axis, (i_lo_hi, i_lo_hi + h)),
        lo_src: hi_ghost.slab(axis, (i_hi_lo - h, i_hi_lo)),
        lo_ghost,
        hi_ghost,
    }
}
