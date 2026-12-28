// =============================================================================
// builder.rs
//
// construct a simulation from its regime, grid, and initial data. the
// builder type tracks which cells and magnetic faces still need values.
//
// usage:
//   let sim = SimState::build(regime, eos, metric)
//       .cells([nx]).bounds([lo], [hi]).allocate()?.set_initial(ic).build();
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_geometry::Metric;
use symbi_hydro::energy::EnergyModel;
use symbi_hydro::eos::Eos;
use symbi_hydro::regime::Regime;
use symbi_hydro::state::{ConsG, SeedableCons};
use symbi_xpu::{ExecutionSpace, MemorySpace, MemoryStorage};

use super::{Boundaries, BoundaryType, CylPlane, SimStateGeneric, Timestepping};

/// the grid and initial data for a [`SimStateGeneric`]. allocation requires cell
/// counts and either spacing or bounds. a seeded builder yields the simulation.
pub struct SimBuilder<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc, St = NeedsGrid>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D>,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    regime: R,
    eos: E,
    metric: M,
    n_cells: Option<[usize; D]>,
    x_lo: [f64; D],
    dx: Option<[f64; D]>,
    bounds_hi: Option<[f64; D]>,
    ng: usize,
    boundaries: Boundaries<D>,
    cfl: f64,
    timestepping: Timestepping,
    device_id: i64,
    cyl_plane: Option<CylPlane>,
    /// the index of local cell 0 on the whole grid, per axis; see
    /// [`super::PartitionGeometry::index_offset`].
    index_offset: [isize; D],
    /// per-axis non-uniform coordinate maps (e.g. log-radial spacing). `None` -> the uniform
    /// `x_lo + i*dx` grid.
    coord_maps: Option<[symbi_geometry::AxisMap; D]>,
    /// the partially-built sim, present once `allocate` has run (states `NeedsCells` / `Ready`).
    /// `None` in the `NeedsGrid` config phase.
    sim: Option<SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>>,
    _marker: std::marker::PhantomData<(S, Mem, Sc, St)>,
}

/// the grid is being configured. [`SimBuilder::allocate`] moves the
/// builder to [`NeedsCells`]. seeding the cells and any required magnetic
/// faces moves it to [`Ready`].
pub struct NeedsGrid;
/// grid allocated, conserved fields not yet seeded.
pub struct NeedsCells;
/// fully seeded (cells, and for MHD the staggered faces) — ready to `build()`.
pub struct Ready;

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
    /// start with two ghost cells, outflow boundaries, CFL 0.1, RK2 and device zero.
    pub fn build(regime: R, eos: E, metric: M) -> SimBuilder<R, D, DOF, M, E, S, Mem, Sc>
    where
        Mem: MemorySpace,
    {
        SimBuilder {
            regime,
            eos,
            metric,
            n_cells: None,
            x_lo: [0.0; D],
            dx: None,
            bounds_hi: None,
            ng: 2,
            boundaries: Boundaries::uniform(BoundaryType::Outflow),
            cfl: 0.1,
            timestepping: Timestepping::Rk2,
            device_id: 0,
            cyl_plane: None,
            index_offset: [0; D],
            coord_maps: None,
            sim: None,
            _marker: std::marker::PhantomData,
        }
    }
}

impl<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>
    SimBuilder<R, D, DOF, M, E, S, Mem, Sc, NeedsGrid>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D>,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    /// the grid resolution (interior cell count per axis). required.
    pub fn cells(mut self, n: [usize; D]) -> Self {
        self.n_cells = Some(n);
        self
    }
    /// the physical origin (coordinate of index 0). default `[0; D]`.
    pub fn origin(mut self, x_lo: [f64; D]) -> Self {
        self.x_lo = x_lo;
        self
    }
    /// place this grid as a tile of a larger one: local cell 0 sits at `offset` on the whole
    /// grid, and the origin, spacing and maps given are the whole grid's. every position the
    /// tile evaluates is then the whole grid's bitwise.
    pub fn index_offset(mut self, offset: [isize; D]) -> Self {
        self.index_offset = offset;
        self
    }
    /// place this grid as `tile` of `grid`: its cells, the whole grid's origin, spacing and maps,
    /// the index offset of its first cell, and the boundaries its faces carry.
    pub fn placed(
        self,
        grid: &crate::placement::WholeGrid<D>,
        tile: &crate::placement::PlacedTile<D>,
    ) -> Self {
        self.cells(tile.cells)
            .origin(grid.origin)
            .spacing(grid.spacing)
            .coord_maps(grid.maps)
            .index_offset(tile.index_offset())
            .boundaries(tile.boundaries.clone())
    }
    /// the cell widths directly. mutually exclusive with [`Self::bounds`] (last one wins).
    pub fn spacing(mut self, dx: [f64; D]) -> Self {
        self.dx = Some(dx);
        self.bounds_hi = None;
        self
    }
    /// per-axis coordinate maps for a non-uniform grid (log-radial spacing). `None` keeps the
    /// uniform grid. when set, the curvilinear kernel selects its `_logr` variant and reads the
    /// log decade-slope as the per-axis dx parameter (the host geometry honors the maps directly).
    pub fn coord_maps(mut self, maps: Option<[symbi_geometry::AxisMap; D]>) -> Self {
        self.coord_maps = maps;
        self
    }
    /// the physical box `[lo, hi]` per axis — `dx` is derived as `(hi - lo) / cells` at `finish`
    /// (so call `cells` too). the ergonomic common case: the domain is known and the spacing is derived.
    pub fn bounds(mut self, lo: [f64; D], hi: [f64; D]) -> Self {
        self.x_lo = lo;
        self.bounds_hi = Some(hi);
        self.dx = None;
        self
    }
    /// ghost-zone width. default 2.
    pub fn ghosts(mut self, ng: usize) -> Self {
        self.ng = ng;
        self
    }
    /// the per-axis boundary conditions. accepts `Boundaries<D>` or a bare `BoundaryType` (uniform)
    /// via `Into`. `Boundaries::per_axis([..]).axis(..)` for non-uniform (e.g., periodic-z, outflow-r).
    pub fn boundaries(mut self, bc: impl Into<Boundaries<D>>) -> Self {
        self.boundaries = bc.into();
        self
    }
    /// the CFL number. default 0.1. the step is this fraction of the shortest signal crossing of
    /// a cell over the axes, dt = cfl / max over cells and axes of (|lambda_d| / dx_d), so it bounds
    /// the largest directional courant number. the update advances every axis in the same stage,
    /// and the sum over the axes of |lambda_d| dt / dx_d reaches D times this number on equal cell
    /// widths. the cell-to-cell alternating mode of uniform gas at rest is neutral at a sum of 1
    /// under euler and RK2 and of 1.256 under RK3, so the default holds the sum at 0.3 on equal
    /// widths in three dimensions, inside the neutral sum of every integrator.
    pub fn cfl(mut self, cfl: f64) -> Self {
        self.cfl = cfl;
        self
    }
    /// the time integrator. default RK2.
    pub fn timestepping(mut self, t: Timestepping) -> Self {
        self.timestepping = t;
        self
    }
    /// the CUDA device id (unused on CPU). default 0.
    pub fn device(mut self, id: i64) -> Self {
        self.device_id = id;
        self
    }
    /// select the cylindrical 2D MHD plane (r-z vs r-phi disk) — see [`SimStateGeneric::with_cyl_plane`].
    pub fn cyl_plane(mut self, plane: CylPlane) -> Self {
        self.cyl_plane = Some(plane);
        self
    }

    /// allocate an unseeded simulation using the configured spacing or bounds.
    /// this entry requires cell counts and spacing or bounds. for checked grid
    /// validation, coordinate maps, and typed seeding, use [`Self::allocate`].
    pub fn finish(self) -> symbi_xpu::Result<SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>> {
        let n = self.n_cells.expect("SimBuilder: .cells([..]) is required");
        let dx = self.dx.unwrap_or_else(|| {
            let hi = self
                .bounds_hi
                .expect("SimBuilder: set the spacing via .spacing([..]) or .bounds(lo, hi)");
            std::array::from_fn(|d| (hi[d] - self.x_lo[d]) / n[d] as f64)
        });
        let sim = SimStateGeneric::new(
            self.regime,
            self.eos,
            self.metric,
            n,
            self.x_lo,
            dx,
            self.ng,
            self.boundaries,
            self.cfl,
            self.timestepping,
            self.device_id,
        )?;
        let mut sim = match self.cyl_plane {
            Some(p) => sim.with_cyl_plane(p),
            None => sim,
        };
        sim.geom.index_offset = self.index_offset;
        Ok(sim)
    }

    /// validate the grid config, then allocate the sim's fields — the typestate gate from the
    /// config phase (`NeedsGrid`) into the seeding phase (`NeedsCells`). errors ahead of any
    /// allocation if `cells` is unset, both `spacing` and `bounds` are missing, or any of
    /// cells / spacing / cfl is non-positive. on success the partially-built sim is carried in
    /// the returned `NeedsCells` builder (cyl-plane applied), ready for `set_initial` / `seed_faces`.
    pub fn allocate(
        self,
    ) -> Result<SimBuilder<R, D, DOF, M, E, S, Mem, Sc, NeedsCells>, ConfigError>
    where
        E: Copy,
        M: Copy,
    {
        let n = self.n_cells.ok_or(ConfigError::MissingCells)?;
        let dx = match self.dx {
            Some(dx) => dx,
            None => {
                let hi = self.bounds_hi.ok_or(ConfigError::MissingSpacing)?;
                std::array::from_fn(|d| (hi[d] - self.x_lo[d]) / n[d] as f64)
            }
        };
        for d in 0..D {
            if n[d] == 0 {
                return Err(ConfigError::NonPositive {
                    field: "cells",
                    value: 0.0,
                });
            }
            if !(dx[d] > 0.0) {
                return Err(ConfigError::NonPositive {
                    field: "spacing",
                    value: dx[d],
                });
            }
        }
        if !(self.cfl > 0.0) {
            return Err(ConfigError::NonPositive {
                field: "cfl",
                value: self.cfl,
            });
        }
        self.timestepping
            .validate_for(R::SPEC, super::CtGrid::of::<D, Sc, Mem>(&self.metric, &self.eos))?;
        let sim = SimStateGeneric::new(
            self.regime,
            self.eos,
            self.metric,
            n,
            self.x_lo,
            dx,
            self.ng,
            self.boundaries,
            self.cfl,
            self.timestepping,
            self.device_id,
        )
        .map_err(ConfigError::Alloc)?;
        let sim = match self.cyl_plane {
            Some(p) => sim.with_cyl_plane(p),
            None => sim,
        };
        let sim = match self.coord_maps {
            Some(maps) => sim.with_maps(maps),
            None => sim,
        };
        let mut sim = sim;
        sim.geom.index_offset = self.index_offset;
        Ok(SimBuilder {
            regime: self.regime,
            eos: self.eos,
            metric: self.metric,
            n_cells: self.n_cells,
            x_lo: self.x_lo,
            dx: Some(dx),
            bounds_hi: self.bounds_hi,
            ng: self.ng,
            boundaries: self.boundaries,
            cfl: self.cfl,
            timestepping: self.timestepping,
            device_id: self.device_id,
            cyl_plane: self.cyl_plane,
            index_offset: self.index_offset,
            coord_maps: self.coord_maps,
            sim: Some(sim),
            _marker: std::marker::PhantomData,
        })
    }
}

// =============================================================================
// typestate seeding phase: NeedsCells -> (NeedsCells) -> Ready.
//
// the builder owns the allocated sim from here. `set_initial` seeds the cell-centered state via
// the `seed_cells` / `seed_cell` internals; for MHD it leaves the staggered
// faces owed (still NeedsCells) until `seed_faces` sets them (and the bface_initialized flag).
// `build()` is reachable at Ready alone, so every built sim carries seeded cells (and, for MHD,
// seeded faces).
// =============================================================================

/// the typestate `set_initial` lands in, keyed on the regime's conserved state: pure hydro
/// (`ConsG`) is fully seeded -> `Ready`; MHD (`MhdConsG`) still owes the staggered faces ->
/// `NeedsCells`. one `set_initial` method routes through this associated state, which keeps the
/// two cases from colliding as duplicate inherent definitions. impl'd on the two concrete cons
/// types, so the impls are disjoint and coherence holds. the empty `Magnetic`/`NonMagnetic`
/// markers (symbi-hydro) carry the same hydro-vs-mhd distinction for the `seed_faces` gating.
pub trait AfterSetInitial {
    type State;
}
impl<Sc: Scalar, const N: usize, En: EnergyModel> AfterSetInitial for ConsG<Sc, N, En> {
    type State = Ready;
}
impl<Sc: Scalar, const N: usize, En: EnergyModel> AfterSetInitial
    for symbi_hydro::mhd_state::MhdConsG<Sc, N, En>
{
    type State = NeedsCells;
}

impl<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc, St>
    SimBuilder<R, D, DOF, M, E, S, Mem, Sc, St>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D>,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    /// rebuild the builder in a new typestate, carrying every field through unchanged. the single
    /// state-transition seam — a pure phantom retag, allocation-free.
    fn retag<St2>(self) -> SimBuilder<R, D, DOF, M, E, S, Mem, Sc, St2> {
        SimBuilder {
            regime: self.regime,
            eos: self.eos,
            metric: self.metric,
            n_cells: self.n_cells,
            x_lo: self.x_lo,
            dx: self.dx,
            bounds_hi: self.bounds_hi,
            ng: self.ng,
            boundaries: self.boundaries,
            cfl: self.cfl,
            timestepping: self.timestepping,
            device_id: self.device_id,
            cyl_plane: self.cyl_plane,
            index_offset: self.index_offset,
            coord_maps: self.coord_maps,
            sim: self.sim,
            _marker: std::marker::PhantomData,
        }
    }
}

// cell seeding (any regime): set_initial routes to Ready (hydro) or NeedsCells (MHD) via the
// AfterSetInitial associated state. one method, so the definitions stay disjoint.
impl<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>
    SimBuilder<R, D, DOF, M, E, S, Mem, Sc, NeedsCells>
where
    R: Regime<Sc, D> + Regime<Sc, DOF>,
    M: Metric<Sc, D> + Metric<Sc, DOF>,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, DOF>>::Energy>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    <R as Regime<Sc, DOF>>::Cons: SeedableCons<Sc, DOF> + AfterSetInitial,
{
    /// seed every interior cell from a primitive closure over the cell center coordinate. routes to
    /// `Ready` (pure hydro — fully seeded) or `NeedsCells` (MHD — faces still owed) via the
    /// `AfterSetInitial` associated state. routes through `SimStateGeneric::seed_cells`.
    pub fn set_initial(
        self,
        prim_at: impl Fn([f64; D]) -> <R as Regime<Sc, DOF>>::Prim,
    ) -> SimBuilder<
        R,
        D,
        DOF,
        M,
        E,
        S,
        Mem,
        Sc,
        <<R as Regime<Sc, DOF>>::Cons as AfterSetInitial>::State,
    > {
        self.sim
            .as_ref()
            .expect("NeedsCells builder carries an allocated sim")
            .seed_cells(prim_at);
        self.retag()
    }

    /// seed every interior cell from a closure over its (index, center-coordinate) — for index-based
    /// ICs (e.g., kh-noise). same state routing as `set_initial`.
    pub fn set_initial_indexed(
        self,
        prim_at: impl Fn([isize; D], [f64; D]) -> <R as Regime<Sc, DOF>>::Prim,
    ) -> SimBuilder<
        R,
        D,
        DOF,
        M,
        E,
        S,
        Mem,
        Sc,
        <<R as Regime<Sc, DOF>>::Cons as AfterSetInitial>::State,
    > {
        {
            let sim = self
                .sim
                .as_ref()
                .expect("NeedsCells builder carries an allocated sim");
            for c in sim.geom.interior.iter() {
                let x = sim.geom.cell_coord(c);
                sim.seed_cell(c, &prim_at(c, x));
            }
        }
        self.retag()
    }
}

// MHD face seeding (Cons: Magnetic): seed_faces / seed_faces_uniform set the staggered faces (+
// the bface_initialized flag) and reach Ready. distinct method names from set_initial — no clash.
impl<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>
    SimBuilder<R, D, DOF, M, E, S, Mem, Sc, NeedsCells>
where
    R: Regime<Sc, D, Energy = <R as Regime<Sc, DOF>>::Energy> + Regime<Sc, DOF>,
    M: Metric<Sc, D>,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, DOF>>::Energy>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
    <R as Regime<Sc, DOF>>::Cons: SeedableCons<Sc, DOF> + symbi_hydro::state::Magnetic,
{
    /// seed the staggered face-normal B `bface[d]` from a closure over the face's physical position,
    /// for every axis d, then reach `Ready`. sets `bface_initialized` (via `seed_face_with`), so the
    /// CT has its divergence-free ground truth.
    pub fn seed_faces(
        self,
        f: impl Fn(usize, [f64; D]) -> Sc,
    ) -> SimBuilder<R, D, DOF, M, E, S, Mem, Sc, Ready> {
        {
            let sim = self
                .sim
                .as_ref()
                .expect("NeedsCells builder carries an allocated sim");
            for d in 0..D {
                sim.seed_face_with(d, |x| f(d, x));
            }
        }
        self.retag()
    }

    /// seed each face-normal B `bface[d]` to a uniform value `b0[d]` (the common case — a uniform
    /// field threading the domain), then reach `Ready`.
    pub fn seed_faces_uniform(self, b0: [Sc; D]) -> SimBuilder<R, D, DOF, M, E, S, Mem, Sc, Ready> {
        {
            let sim = self
                .sim
                .as_ref()
                .expect("NeedsCells builder carries an allocated sim");
            for d in 0..D {
                sim.seed_face(d, b0[d]);
            }
        }
        self.retag()
    }

    /// seed every staggered face `bface[d]` from a per-axis flat buffer (`faces[d]` feeds axis
    /// `d`, axis-0-fastest over the interior face domain), then reach `Ready` — the array analog
    /// of [`Self::seed_faces`] for the python `staggered_bfields` generators.
    pub fn seed_faces_indexed(
        self,
        faces: &[Vec<Sc>],
    ) -> SimBuilder<R, D, DOF, M, E, S, Mem, Sc, Ready> {
        {
            let sim = self
                .sim
                .as_ref()
                .expect("NeedsCells builder carries an allocated sim");
            for d in 0..D {
                sim.seed_face_indexed(d, &faces[d]);
            }
        }
        self.retag()
    }
}

// build() is reachable at Ready alone: the conserved fields (and, for MHD, the staggered faces) are
// guaranteed seeded by the typestate.
impl<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>
    SimBuilder<R, D, DOF, M, E, S, Mem, Sc, Ready>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D>,
    E: Eos<Sc>,
    S: ExecutionSpace,
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    /// take the fully-seeded simulation.
    pub fn build(self) -> SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc> {
        self.sim
            .expect("Ready builder carries an allocated, seeded sim")
    }
}

/// errors in the grid or solver configuration supplied to the builder.
#[derive(Debug)]
pub enum ConfigError {
    /// `.cells([..])` is missing.
    MissingCells,
    /// `.spacing([..])` and `.bounds(lo, hi)` are both missing; one of them is required.
    MissingSpacing,
    /// a grid scalar (cells / spacing / cfl) was non-positive.
    NonPositive { field: &'static str, value: f64 },
    /// the requested magnetic grid lies outside the SSP-RK3 domain.
    Rk3ConstrainedTransport,
    /// the requested Riemann solver is invalid for the regime family (see [`crate::substrate_seam::Solver::valid_for`]).
    SolverRegimeMismatch {
        solver: crate::substrate_seam::Solver,
        regime: crate::substrate_seam::RegimeKind,
    },
    /// the underlying xpu field allocation failed.
    Alloc(symbi_xpu::XpuError),
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConfigError::MissingCells => write!(f, "config: .cells([..]) is required"),
            ConfigError::MissingSpacing => {
                write!(
                    f,
                    "config: set the spacing via .spacing([..]) or .bounds(lo, hi)"
                )
            }
            ConfigError::NonPositive { field, value } => {
                write!(f, "config: {field} must be positive (got {value:e})")
            }
            ConfigError::Rk3ConstrainedTransport => f.write_str(
                "config: MHD constrained transport supports Euler and RK2. RK3 requires unrefined 2D or 3D Cartesian MHD on CPU. RMHD also requires Poynting energy transport with ideal gas gamma = 4/3, PLM and HLLE or HLLD.",
            ),
            ConfigError::SolverRegimeMismatch { solver, regime } => {
                write!(
                    f,
                    "config: solver {solver:?} is invalid for regime {regime:?}"
                )
            }
            ConfigError::Alloc(e) => write!(f, "config: field allocation failed: {e}"),
        }
    }
}

impl std::error::Error for ConfigError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::CtGrid;
    use symbi_geometry::Cartesian;
    use symbi_hydro::{Newtonian, Rmhd, eos::IdealGas};
    use symbi_xpu::{CpuSpace, HostMemory};

    type Plane<R, Sc> = SimStateGeneric<R, 2, 3, Cartesian, IdealGas<Sc>, CpuSpace, HostMemory, Sc>;

    fn check_ct_scheme<Sc: Scalar + OrderedNumeric>(gamma: Sc, scheme: Timestepping) {
        let grid = || {
            Plane::<Rmhd, Sc>::build(Rmhd, IdealGas { gamma }, Cartesian)
                .cells([8, 8])
                .spacing([1.0; 2])
                .timestepping(scheme)
        };
        if scheme == Timestepping::Rk3 {
            let err = grid().allocate().err().expect("RK3 reached a CT grid");
            let raw = grid().finish().err().expect("RK3 reached an unseeded CT grid");
            assert!(matches!(err, ConfigError::Rk3ConstrainedTransport));
            assert_eq!(raw.detail, err.to_string());
        } else {
            grid().allocate().expect("supported CT scheme");
            grid().finish().expect("supported unseeded CT scheme");
        }
    }

    #[test]
    fn rk3_admission_distinguishes_magnetized_and_unmagnetized_regimes() {
        use symbi_hydro::{
            ISO_MHD_SPEC, ISO_NEWTONIAN_SPEC, NEWTONIAN_MHD_SPEC, NEWTONIAN_SPEC, RHD_SPEC, RMHD_SPEC,
        };

        let grid = CtGrid::of::<2, f64, HostMemory>(&Cartesian, &IdealGas { gamma: 1.4 });
        for regime in [&NEWTONIAN_MHD_SPEC, &ISO_MHD_SPEC, &RMHD_SPEC] {
            assert!(Timestepping::Euler.validate_for(regime, grid).is_ok());
            assert!(Timestepping::Rk2.validate_for(regime, grid).is_ok());
            assert_eq!(Timestepping::Rk3.validate_for(regime, grid).is_ok(), !regime.is_relativistic);
            let transfer = CtGrid { poynting_energy_flux: true, ..grid };
            assert!(Timestepping::Rk3.validate_for(regime, transfer).is_ok());
            for outside in [
                CtGrid { dimensions: 1, ..transfer },
                CtGrid { flat_cartesian: false, ..transfer },
                CtGrid { device: true, ..transfer },
                CtGrid { refined: true, ..transfer },
            ] {
                assert!(matches!(
                    Timestepping::Rk3.validate_for(regime, outside),
                    Err(ConfigError::Rk3ConstrainedTransport)
                ));
            }
        }
        for regime in [&NEWTONIAN_SPEC, &ISO_NEWTONIAN_SPEC, &RHD_SPEC] {
            assert!(Timestepping::Rk3.validate_for(regime, grid).is_ok());
        }
    }

    #[test]
    fn relativistic_rk3_allocates_the_required_transfer_at_grid_creation() {
        let grid = || {
            Plane::<Rmhd, f64>::build(Rmhd, IdealGas { gamma: 4.0 / 3.0 }, Cartesian)
                .cells([8, 8])
                .spacing([1.0; 2])
                .timestepping(Timestepping::Rk3)
        };
        let sim = grid().finish().expect("RMHD RK3");
        assert!(sim.fields.mhd.as_ref().unwrap().poynting.is_some());
        grid().allocate().expect("seedable RMHD RK3");
        let gamma = 4.0_f32 / 3.0;
        let sim = Plane::<Rmhd, f32>::build(Rmhd, IdealGas { gamma }, Cartesian)
            .cells([8, 8])
            .spacing([1.0; 2])
            .timestepping(Timestepping::Rk3)
            .finish()
            .expect("single-precision RMHD RK3");
        assert!(sim.fields.mhd.as_ref().unwrap().poynting.is_some());
        check_ct_scheme(gamma.next_up(), Timestepping::Rk3);
        check_ct_scheme(f64::from(gamma), Timestepping::Rk3);
    }

    #[test]
    fn rk3_requires_a_supported_magnetic_stage_history() {
        for scheme in [Timestepping::Euler, Timestepping::Rk2, Timestepping::Rk3] {
            check_ct_scheme(1.4_f32, scheme);
            check_ct_scheme(1.4_f64, scheme);
            Plane::<Newtonian, f64>::build(Newtonian, IdealGas { gamma: 1.4 }, Cartesian)
                .cells([8, 8])
                .spacing([1.0; 2])
                .timestepping(scheme)
                .allocate()
                .expect("hydrodynamics supports all three schemes");
        }
    }
}
