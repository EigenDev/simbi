// =============================================================================
// geometry.rs
//
// the physical coordinates of a partition, including its offset in the
// whole mesh, coordinate maps, and mapping from grid axes to vector slots.
//
// usage:
//   let center = geom.centroid(index);
//   let face = geom.face_coord(index, dir);
// =============================================================================

use symbi_algebra::{Domain, OrderedNumeric};
use symbi_carrier::Scalar;
use symbi_geometry::Metric;
use symbi_hydro::regime::Regime;
use symbi_xpu::{ExecutionSpace, MemoryStorage};

use super::SimStateGeneric;

/// domain topology for one partition.
pub struct PartitionGeometry<const D: usize> {
    /// cell widths per axis (uniform grid approximation).
    pub dx: [f64; D],

    /// physical coordinate lower bounds.
    pub x_lo: [f64; D],

    /// full allocated domain (interior + ghost).
    pub allocated: Domain<D>,

    /// interior domain (owned cells, no ghosts).
    pub interior: Domain<D>,

    /// ghost zone width.
    pub ng: usize,

    /// the coordinate system (from the metric `M::geometry()`) — drives curvilinear
    /// kernel selection (`_sph` / `_cyl` suffix) and the geometric source terms.
    pub coords: symbi_geometry::Geometry,

    /// the spacetime background (from the metric `M::spacetime()`) — orthogonal to `coords`:
    /// `Minkowski` for every flat run, a curved variant (Schwarzschild, ...) for GR. drives the
    /// lapse / sqrt(gamma) densitization selector in the kernel; flat -> no-op.
    pub spacetime: symbi_geometry::Spacetime,

    /// the curved-spacetime runtime scalar params (from `M::spacetime_scalars()`), `(wire-name,
    /// value)` — e.g. `[("schwarzschild_mass", M)]`. empty for flat. the godunov dispatch resolves
    /// the kernel's spacetime scalars (the lapse `schwarzschild_mass`) against this by name.
    pub spacetime_scalars: Vec<(String, f64)>,

    /// grid axis -> coordinate index map. identity for cartesian / spherical / 3D, where grid
    /// axis d is coordinate d. the ambiguous case is the cylindrical 2D plane, where MHD
    /// carries a 3-vector B on a 2-axis grid (DOF > ndim) and DOF alone leaves the two physical
    /// planes indistinguishable: r-z axisymmetric (`[0, 2]`, out-of-plane phi) vs r-phi
    /// disk (`[0, 1]`, out-of-plane z). this records which plane, set at construction (default
    /// r-z for back-compat) and overridable via [`SimStateGeneric::with_cyl_plane`]. the MHD
    /// constrained-transport seam (`StaggerComplex` edges, the metric curl, the kernel-name
    /// suffix) reads it. a gas storing one velocity component a grid axis reads it too: the plane
    /// selects the geometry of its second sweep, a length dz on r-z and an arc r dphi on r-phi.
    pub axes: [usize; D],

    /// whether the plane of a cylindrical 2D grid was declared at construction
    /// ([`SimStateGeneric::with_cyl_plane`]). a gas of two velocity components on such a grid
    /// has two meanings, (v_r, v_z) and (v_r, v_phi), and its kernels run for a declared plane.
    pub plane_declared: bool,

    /// per-axis coordinate maps. when Some, overrides dx/x_lo for
    /// non-uniform grids (logarithmic radial spacing, etc.).
    pub maps: Option<[symbi_geometry::AxisMap; D]>,

    /// the index of local cell 0 on the whole grid, per axis. a tile of a decomposed grid
    /// carries the grid's own origin, spacing and maps and this offset, so every position it
    /// evaluates, on the host and in the kernels, is the whole grid's bitwise. zero on an
    /// undivided grid.
    pub index_offset: [isize; D],
    /// the whole grid's interior on each axis, as the half-open range of `local index +
    /// index_offset` its cells span; `None` on an undivided grid, whose own interior is the whole.
    /// a tile reads the whole grid's extent from it where a bound depends on the grid's extreme
    /// position (the slowest orbit of an alpha disk).
    pub whole_span: Option<[(isize, isize); D]>,
}

impl<const D: usize> PartitionGeometry<D> {
    /// the interior range on `axis` in the `local index + index_offset` frame: the whole grid's
    /// on a tile that records it, the store's own otherwise
    pub fn whole_interior(&self, axis: usize) -> (isize, isize) {
        self.whole_span.map(|span| span[axis]).unwrap_or_else(|| {
            let sp = &self.interior.spaces[axis];
            (
                sp.lo + self.index_offset[axis],
                sp.hi + self.index_offset[axis],
            )
        })
    }
}

/// the cylindrical 2D plane an MHD sim grids — the one place the grid-axis set is ambiguous
/// (both planes carry a 3-vector B, so DOF reads the same on each). `RZ` = axisymmetric (r, z),
/// out-of-plane swirl phi; `RPhi` = the disk (r, phi), out-of-plane vertical z.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CylPlane {
    Rz,
    RPhi,
}

/// the coordinate each grid axis of a cylindrical grid runs along: (r, z) is `[0, 2]` and
/// (r, phi) is `[0, 1]` on a plane; a line and a three-axis grid run along the coordinates in
/// order
pub fn cyl_plane_axes<const D: usize>(plane: CylPlane) -> [usize; D] {
    match plane {
        CylPlane::Rz if D == 2 => std::array::from_fn(|d| if d == 0 { 0 } else { 2 }),
        _ => std::array::from_fn(|d| d),
    }
}

/// the physical component each of the three magnetic sources of an initial state holds, in
/// source order, on a grid whose axes run along the coordinates `axes`. source `d` of a grid
/// axis holds the component `axes[d]` on the faces across that axis; the sources after them
/// hold the components out of the grid at the cell centers, in ascending order. the cell
/// vector is in coordinate order, so on the cylindrical (r, z) plane, `axes = [0, 2]`, the
/// sources (B_r, B_z, B_phi) are the components (0, 2, 1)
pub fn magnetic_source_components<const D: usize>(axes: &[usize; D]) -> [usize; 3] {
    let mut components = [0usize; 3];
    let mut ungridded = (0..3).filter(|component| !axes.contains(component));
    for (source, component) in components.iter_mut().enumerate() {
        *component = if source < D {
            axes[source]
        } else {
            ungridded
                .next()
                .expect("three components over three sources")
        };
    }
    components
}

/// the default grid-axis -> coordinate map: identity everywhere except the cylindrical 2D grid,
/// which defaults to r-z (`[0, 2]`) — the established axisymmetric convention (back-compat).
pub fn default_grid_axes<const D: usize>(coords: symbi_geometry::Geometry) -> [usize; D] {
    match coords {
        symbi_geometry::Geometry::Cylindrical if D == 2 => {
            std::array::from_fn(|d| if d == 0 { 0 } else { 2 })
        }
        _ => std::array::from_fn(|d| d),
    }
}

pub fn axis_name(ax: usize) -> &'static str {
    match ax {
        0 => "i",
        1 => "j",
        2 => "k",
        _ => panic!("axis out of range"),
    }
}

/// staggering of a single axis: a quantity sampled at the lower cell face (the
/// index plane `coord[ax]`) or at the cell center (`coord[ax] + 1/2`). the per-axis
/// choice is what distinguishes a cell-centered field, a face-normal
/// field (`bface[d]`: Face on `d`, Center elsewhere), and an edge field — see
/// [`PartitionGeometry::stagger_coord`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loc {
    /// the lower cell face on this axis (index plane, no half-cell shift).
    Face,
    /// the cell center on this axis (half-cell shift).
    Center,
}

impl<const D: usize> PartitionGeometry<D> {
    /// physical centroid of a cell (every axis at [`Loc::Center`]).
    #[inline]
    pub fn centroid(&self, coord: [isize; D]) -> [f64; D] {
        self.stagger_coord(coord, [Loc::Center; D])
    }

    /// physical position of a staggered quantity: per axis, [`Loc::Face`] samples the
    /// lower cell face and [`Loc::Center`] the cell center. this is the single source
    /// of the half-cell offset — every staggered IC reads its coordinates here, with no
    /// hand-written `coord*dx` vs `(coord+0.5)*dx` (the Orszag-Tang point-symmetry
    /// bug class). honors non-uniform maps (Face -> map.face, Center -> map.center).
    #[inline]
    pub fn stagger_coord(&self, coord: [isize; D], loc: [Loc; D]) -> [f64; D] {
        std::array::from_fn(|ax| {
            let i = coord[ax] + self.index_offset[ax];
            match (self.maps.as_ref(), loc[ax]) {
                (maps, Loc::Face) => crate::placement::face_position(
                    self.x_lo[ax],
                    self.dx[ax],
                    maps.map(|m| &m[ax]),
                    i,
                ),
                (Some(maps), Loc::Center) => maps[ax].center(i),
                (None, Loc::Center) => self.x_lo[ax] + (i as f64 + 0.5) * self.dx[ax],
            }
        })
    }

    /// physical position of `bface[dir]`: on the lower-`dir` face, cell-centered in the
    /// transverse axes — the canonical staggering of a face-normal B-field.
    #[inline]
    pub fn face_coord(&self, coord: [isize; D], dir: usize) -> [f64; D] {
        self.stagger_coord(
            coord,
            std::array::from_fn(|ax| if ax == dir { Loc::Face } else { Loc::Center }),
        )
    }

    /// physical position of a cell center — the index->coordinate bridge an IC closure wants.
    /// map-aware (non-uniform grids) via `stagger_coord`. `[x_lo + (i+1/2)*dx]` on a uniform grid.
    #[inline]
    pub fn cell_coord(&self, coord: [isize; D]) -> [f64; D] {
        self.stagger_coord(coord, std::array::from_fn(|_| Loc::Center))
    }

    /// the point at which a cell-sampled declared expression (a user source, a census, a driven
    /// boundary) reads its coordinates `x_k`: per grid axis `d`, the first moment of the cell
    /// over that axis's coordinate `axes[d]` under the chart's volume element, between the cell's
    /// faces, `volume_weighted_centroid(coords, axes[d], lo, hi)`. spherical r takes
    /// (3/4)(r_hi^4 - r_lo^4)/(r_hi^3 - r_lo^3), spherical theta the sin-weighted moment,
    /// cylindrical R (2/3)(R_hi^3 - R_lo^3)/(R_hi^2 - R_lo^2), and every other axis the
    /// arithmetic midpoint of its faces, on uniform and mapped axes alike. these are chart
    /// coordinates, the ones the compiled kernels bind from `cell_geometry_gv`. initialization,
    /// face-located quantities, the metric's sampling point and body or excision geometry keep
    /// their own points.
    pub fn expression_point(&self, coord: [isize; D]) -> [f64; D] {
        std::array::from_fn(|d| {
            let lo = self.face_coord(coord, d)[d];
            let mut upper = coord;
            upper[d] += 1;
            let hi = self.face_coord(upper, d)[d];
            symbi_geometry::volume_weighted_centroid(self.coords, self.axes[d], lo, hi)
        })
    }

    /// the local index of the cell containing `x` on axis `ax`: the whole grid's containing cell
    /// less this tile's index offset, the inverse of `stagger_coord`
    #[inline]
    pub fn cell_at(&self, ax: usize, x: f64) -> isize {
        let whole = match self.maps.as_ref() {
            Some(maps) => maps[ax].index_at(x),
            None => ((x - self.x_lo[ax]) / self.dx[ax]).floor() as isize,
        };
        whole - self.index_offset[ax]
    }

    /// cell width along axis ax at a given index.
    #[inline]
    pub fn cell_width(&self, coord: [isize; D], ax: usize) -> f64 {
        if let Some(ref maps) = self.maps {
            maps[ax].width(coord[ax] + self.index_offset[ax])
        } else {
            self.dx[ax]
        }
    }

    /// set per-axis coordinate maps for non-uniform grids.
    pub fn set_maps(&mut self, maps: [symbi_geometry::AxisMap; D]) {
        self.maps = Some(maps);
    }

    /// create a BlockGeometry that uses these maps (if set).
    pub fn block_geometry<M: symbi_geometry::Metric<f64, D> + Copy>(
        &self,
        metric: M,
    ) -> symbi_geometry::BlockGeometry<M, f64, D> {
        self.block_geometry_at(metric)
    }

    /// measure cell volumes and areas in the scalar type used by the flux register.
    pub fn block_geometry_at<Sc: Scalar, M: Metric<Sc, D> + Copy>(
        &self,
        metric: M,
    ) -> symbi_geometry::BlockGeometry<M, Sc, D> {
        // the grid's real coordinate roles, so the cell volume knows which coordinates are
        // unresolved: a cylindrical (R, z) plane leaves phi ungridded, an (R, phi) disk leaves z.
        let axes: [usize; D] = std::array::from_fn(|d| self.axes[d]);
        // evaluated at the whole-grid index, so a tile placed by index offset measures the whole
        // grid's cells
        let block = if let Some(maps) = self.maps {
            symbi_geometry::BlockGeometry::with_maps(metric, maps, axes)
        } else {
            symbi_geometry::BlockGeometry::uniform(
                metric,
                self.x_lo.map(Sc::from_f64),
                self.dx.map(Sc::from_f64),
                axes,
            )
        };
        block.with_index_offset(self.index_offset)
    }
}

impl<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>
    SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D>,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy>,
    S: ExecutionSpace,
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    /// select the cylindrical 2D MHD plane (r-z axisymmetric vs r-phi disk) — the grid-axis set
    /// the constrained-transport seam reads. only meaningful for a Cylindrical D==2 sim; a no-op
    /// otherwise (the axis set is unambiguous identity / `[0,2]` default). r-z is the default, so
    /// call this with `RPhi` to grid the disk plane (out-of-plane vertical B_z). set it ahead of
    /// seeding / evolving (it picks which `_cyl_rz` / `_cyl_rphi` kernels dispatch).
    pub fn with_cyl_plane(mut self, plane: CylPlane) -> Self {
        if self.geom.coords == symbi_geometry::Geometry::Cylindrical && D == 2 {
            self.geom.axes = cyl_plane_axes::<D>(plane);
            self.geom.plane_declared = true;
        }
        self
    }

    /// attach per-axis non-uniform coordinate maps (log-radial spacing). the host geometry
    /// (centroids/faces/widths) honors the maps directly, and the curvilinear kernel dispatch
    /// reads them to select the `_logr` variant and pass the log decade-slope as the dx parameter.
    pub fn with_maps(mut self, maps: [symbi_geometry::AxisMap; D]) -> Self {
        self.geom.set_maps(maps);
        self
    }
}

#[cfg(test)]
mod tests {
    use crate::state::{Boundaries, BoundaryType, Loc, SimState, Timestepping};
    use symbi_geometry::Cartesian;
    use symbi_hydro::eos::IdealGas;
    use symbi_hydro::newtonian::Newtonian;
    use symbi_xpu::{CpuSpace, HostMemory};

    #[test]
    fn centroid_2d() {
        let sim = SimState::<Newtonian, 2, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
            Newtonian,
            IdealGas { gamma: 1.4 },
            Cartesian,
            [100, 100],
            [0.0, 0.0],
            [0.01, 0.01],
            2,
            Boundaries::uniform(BoundaryType::Outflow),
            0.4,
            Timestepping::Euler,
            0,
        )
        .unwrap();

        let c = sim.geom.centroid([0, 0]);
        assert!((c[0] - 0.005).abs() < 1e-14);
        assert!((c[1] - 0.005).abs() < 1e-14);

        let c = sim.geom.centroid([50, 50]);
        assert!((c[0] - 0.505).abs() < 1e-14);
        assert!((c[1] - 0.505).abs() < 1e-14);
    }

    #[test]
    fn stagger_coord_face_vs_center() {
        // distinct per-axis spacing so an axis mix-up is caught.
        let sim = SimState::<Newtonian, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::new(
            Newtonian,
            IdealGas { gamma: 1.4 },
            Cartesian,
            [8, 8, 8],
            [0.0, 0.0, 0.0],
            [0.1, 0.2, 0.4],
            2,
            Boundaries::uniform(BoundaryType::Outflow),
            0.4,
            Timestepping::Euler,
            0,
        )
        .unwrap();
        let g = &sim.geom;
        let approx = |a: f64, b: f64| (a - b).abs() < 1e-14;

        // bface[0]: on the x-face (i*dx, exact), cell-centered in y/z.
        let f0 = g.face_coord([2, 3, 4], 0);
        assert!(approx(f0[0], 0.20) && approx(f0[1], 0.70) && approx(f0[2], 1.80));
        // bface[1]: cell-centered in x, on the y-face (j*dy), centered in z.
        let f1 = g.face_coord([2, 3, 4], 1);
        assert!(approx(f1[0], 0.25) && approx(f1[1], 0.60) && approx(f1[2], 1.80));

        // face_coord(dir) is exactly half a cell below centroid on `dir`, equal elsewhere.
        let cc = g.centroid([2, 3, 4]);
        assert!(approx(cc[0] - f0[0], 0.5 * 0.1) && approx(cc[1], f0[1]) && approx(cc[2], f0[2]));

        // general stagger: an edge (Face, Face, Center) is the lower x/y edge, centered in z.
        let e = g.stagger_coord([2, 3, 4], [Loc::Face, Loc::Face, Loc::Center]);
        assert!(approx(e[0], 0.20) && approx(e[1], 0.60) && approx(e[2], 1.80));
        // all-Center reproduces the centroid.
        let ctr = g.stagger_coord([2, 3, 4], [Loc::Center; 3]);
        assert!(approx(ctr[0], cc[0]) && approx(ctr[1], cc[1]) && approx(ctr[2], cc[2]));
    }
}

/// the name a configuration and a checkpoint give the spacetime
pub fn spacetime_name(s: symbi_geometry::Spacetime) -> &'static str {
    match s {
        symbi_geometry::Spacetime::Minkowski => "minkowski",
        symbi_geometry::Spacetime::SchwarzschildKS => "schwarzschild_ks",
        symbi_geometry::Spacetime::KerrKS => "kerr_ks",
    }
}
