// =============================================================================
// widths.rs
//
// compute physical mesh widths and signal limits.
//
// usage:
//   cargo check -p symbi-substrate
// =============================================================================

use super::{FieldStore, MemorySpace, OrderedNumeric, Scalar};

/// the per-coordinate metric scale factor `h` (in f64): the
/// physical width along an axis is `h * coordinate_width`. cartesian = 1; spherical theta = r,
/// phi = r*sin(theta); cylindrical phi = r.
#[inline]
fn host_scale_factor(coords: symbi_geometry::Geometry, ci: usize, pos: &[f64; 3]) -> f64 {
    use symbi_geometry::Geometry::*;
    match (coords, ci) {
        (Cartesian, _) => 1.0,
        (Spherical, 1) => pos[0],
        (Spherical, 2) => pos[0] * pos[1].sin(),
        (Spherical, _) => 1.0,
        (Cylindrical, 1) => pos[0],
        (Cylindrical, _) => 1.0,
    }
}

/// the max inverse physical cell width over the interior, `max_{cell, axis} 1/(h_a * dx_a)` (i.e. the
/// reciprocal of the smallest physical cell). the diagonal-metric scale factors are extremized at the
/// coordinate boundaries (min r, pole-closest theta), so the smallest physical cell sits at a domain
/// corner — evaluate the `2^D` corner cells, O(1). the resistive diffusion crosses physical widths, so
/// a curvilinear grid (small r / near the poles) is stiffer than its coordinate spacing suggests;
/// Cartesian falls through to `1/dx` (h = 1).
pub(crate) fn max_inv_physical_width<const D: usize>(
    geom: &symbi_sim::state::PartitionGeometry<D>,
) -> f64 {
    corner_physical_widths(geom).into_iter().map(|width| 1.0 / width).fold(0.0, f64::max)
}

/// the narrowest physical cell width over the interior, `min_{cell, axis} h_a * dx_a`: the length
/// an explicit diffusion step crosses. a cartesian grid returns its narrowest coordinate width,
/// the (r, phi) disk the narrower of dr and its innermost arc, an (r, z) plane the narrower of
/// dr and dz
pub(crate) fn min_physical_width<const D: usize>(
    geom: &symbi_sim::state::PartitionGeometry<D>,
) -> f64 {
    corner_physical_widths(geom).into_iter().fold(f64::INFINITY, f64::min)
}

/// the physical width `h_a * dx_a` of each axis in each of the `2^D` corner cells of the interior,
/// where the scale factors of a diagonal metric take their extremes
fn corner_physical_widths<const D: usize>(
    geom: &symbi_sim::state::PartitionGeometry<D>,
) -> Vec<f64> {
    let mut widths = Vec::with_capacity(D << D);
    for corner in 0..(1usize << D) {
        let coord: [isize; D] = std::array::from_fn(|d| {
            let s = &geom.interior.spaces[d];
            if (corner >> d) & 1 == 0 {
                s.lo
            } else {
                s.hi - 1
            }
        });
        // physical cell-center per coordinate axis (for the scale factors), mirroring driven_inflow_lambda.
        let mut pos = [0.0f64; 3];
        for d in 0..D {
            let c = match &geom.maps {
                Some(m) => m[d].center(coord[d] + geom.index_offset[d]),
                None => geom.x_lo[d] + ((coord[d] + geom.index_offset[d]) as f64 + 0.5) * geom.dx[d],
            };
            pos[geom.axes[d]] = c;
        }
        for d in 0..D {
            let h = host_scale_factor(geom.coords, geom.axes[d], &pos);
            widths.push(h * geom.cell_width(coord, d));
        }
    }
    widths
}

/// refuse a Neumann or Robin face by name. the magnetized regimes carry no gradient-wall registry,
/// and the standard fill skips these faces, so such a face would leave its ghost band unwritten.
pub(super) fn refuse_gradient_faces<const D: usize>(boundaries: &symbi_sim::state::Boundaries<D>) {
    for axis in 0..D {
        for (side, bt) in [(0, boundaries.lo(axis)), (1, boundaries.hi(axis))] {
            if matches!(bt, symbi_sim::state::BoundaryType::Neumann(_) | symbi_sim::state::BoundaryType::Robin(_)) {
                panic!("gradient boundary on axis {axis} side {side}: magnetized regimes accept no Neumann or Robin faces");
            }
        }
    }
}

/// the relativistic driven-inflow CFL bound: `max` over the interior cells adjacent to every
/// driven boundary face of `1 / (h_d * width_d)` (the inverse physical cell width, the steepest
/// per-axis). a relativistic signal travels at most `c = 1`, so this is the `lambda` a wind
/// injected at that face imposes — invisible to the interior-only wave-speed map. returns 0 when
/// there are no driven faces (the `max` is then a no-op).
pub(super) fn driven_inflow_lambda<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) -> f64
where
    Sc: Scalar + OrderedNumeric,
    Mem: MemorySpace,
{
    let geom = &sim.geom;
    let mut max_inv_w = 0.0f64;
    for a in 0..D {
        for side in 0..2 {
            let bt = if side == 0 {
                sim.boundaries.lo(a)
            } else {
                sim.boundaries.hi(a)
            };
            if !matches!(bt, symbi_sim::state::BoundaryType::Driven(_)) {
                continue;
            }
            let s = if side == 0 {
                symbi_algebra::Side::Lo
            } else {
                symbi_algebra::Side::Hi
            };
            for coord in geom.interior.boundary(a, s, 1).iter() {
                // physical cell-center per coordinate axis (for the scale factors).
                let mut pos = [0.0f64; 3];
                for d in 0..D {
                    let c = match &geom.maps {
                        Some(m) => m[d].center(coord[d] + geom.index_offset[d]),
                        None => geom.x_lo[d] + ((coord[d] + geom.index_offset[d]) as f64 + 0.5) * geom.dx[d],
                    };
                    pos[geom.axes[d]] = c;
                }
                let mut inv_w = 0.0f64;
                for d in 0..D {
                    let h = host_scale_factor(geom.coords, geom.axes[d], &pos);
                    let iw = 1.0 / (h * geom.cell_width(coord, d));
                    if iw > inv_w {
                        inv_w = iw;
                    }
                }
                if inv_w > max_inv_w {
                    max_inv_w = inv_w;
                }
            }
        }
    }
    max_inv_w
}
