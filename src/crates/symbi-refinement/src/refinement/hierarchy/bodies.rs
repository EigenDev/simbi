// =============================================================================
// bodies.rs
//
// couple immersed bodies to the hierarchy and reduce accretion and reaction across
// levels.
//
// usage:
//   hierarchy.finest_body_feedback(dt);
// =============================================================================

use super::Hierarchy;
use symbi_algebra::OrderedNumeric;
use symbi_geometry::Metric;
use symbi_hydro::Scalar;
use symbi_hydro::regime::Regime;
use symbi_sim::driver::{evolve_bodies, prof};
use symbi_sim::substrate_seam::KernelSet;
use symbi_xpu::{ExecutionSpace, MemorySpace};

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc: Scalar + OrderedNumeric>
    Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>
where
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    /// attach an immersed body collection to every level: the finest level
    /// carries the full collection (the sink and the accretion diagnostics
    /// have a single owner — the resolution truth), every coarser level a
    /// gravity-only proxy of each body (same mass / softening / motion, sink
    /// disabled), so the drain acts on the finest cells alone and the
    /// restriction then sets the covered coarse cells. body motion advances
    /// once per root step on the finest and is synced outward. the sink region
    /// lies inside the finest level — asserted every step as the bodies move.
    pub fn with_bodies(self, bodies: symbi_ib::BodyCollection<f64, NDIM>) -> Self {
        self.try_with_bodies(bodies)
            .unwrap_or_else(|message| panic!("{message}"))
    }

    /// `with_bodies` returning the containment violation as an error instead of panicking, for
    /// a caller that reports it as a configuration fault.
    pub fn try_with_bodies(
        mut self,
        bodies: symbi_ib::BodyCollection<f64, NDIM>,
    ) -> Result<Self, String> {
        let n = self.levels.len();
        for ll in 0..n {
            let coll = if ll + 1 == n {
                bodies.clone()
            } else {
                gravity_only(&bodies)
            };
            self.levels[ll].state.attach_bodies(coll);
        }
        // a magnetic-slip sink makes the root step a transaction over every level: a rejected
        // attempt replays each level from its step entry, so each carries the rollback snapshot.
        if self.finest_has_magnetic_slip() {
            for ll in 0..self.levels.len() {
                let allocated = self.levels[ll].state.geom.allocated.clone();
                let has_energy = self.levels[ll].state.fields.cons.nrg_field().is_some();
                if let Some(mhd) = self.levels[ll].state.fields.mhd.as_mut() {
                    mhd.alloc_step_snapshot(&allocated, has_energy)
                        .expect("magnetic-slip step-entry rollback snapshot allocation");
                }
            }
        }
        if let Some(message) = self.sink_containment_violation() {
            return Err(message);
        }
        Ok(self)
    }

    /// attach per-body immersed-boundary shapes to every level. rigid walls remain active on
    /// uncovered coarse cells when a body crosses a coarse-fine boundary, so every level must
    /// evaluate the same shape. `None` entries keep the analytic sphere.
    pub fn attach_body_shapes(&mut self, shapes: Vec<Option<symbi_ib::sdf::SdfExpr<f64, 3>>>) {
        for level in &mut self.levels {
            level.state.attach_body_shapes(shapes.clone());
        }
    }

    /// every accreting body's sink sphere must lie inside the finest level's
    /// interior — a sink straddling a coarse-fine boundary corrupts the mass
    /// accounting the refluxing protects.
    fn assert_sinks_inside_finest(&self) {
        self.assert_sinks_inside_finest_clipped();
    }

    /// the sink containment invariant, clipped to this hierarchy's root: the part of the
    /// sink sphere overlapping the root interior lies inside the finest level — on a
    /// decomposed tile the sphere may span cuts (each owning tile drains its own cells),
    /// so the constraint binds exactly the tiles the sphere touches. a 1-level hierarchy
    /// is a single grid with no coarse-fine boundary to straddle; the decomposed driver
    /// separately forbids sphere overlap on an unrefined tile of a refined run (refluxing
    /// protects drains inside refined regions).
    pub fn assert_sinks_inside_finest_clipped(&self) {
        if let Some(message) = self.sink_containment_violation() {
            panic!("{message}");
        }
    }

    /// the first sink whose support sphere leaves the finest level, described; `None` when
    /// every sink is contained or the hierarchy has a single level.
    pub fn sink_containment_violation(&self) -> Option<String> {
        if self.levels.len() < 2 {
            return None;
        }
        let root = &self.levels[0].state;
        let finest = &self.levels[self.levels.len() - 1].state;
        let im = finest.immersed.as_ref()?;
        let rg = &root.geom;
        let fg = &finest.geom;
        let dx_fine = fg.dx[0];
        // a staggered-field hierarchy contains the sphere the operators act on: the drain mask
        // and the slip shell to their f64 support, plus the stencil reach, so no drained or
        // slipped cell lies within reach of a coarse-fine ghost. a hydrodynamic hierarchy keeps
        // the accretion sphere as its containment.
        let strict = finest.fields.mhd.is_some();
        let mut violation: Option<String> = None;
        im.bodies.visit_accretion(|body| {
            if violation.is_some() {
                return;
            }
            let racc: f64 = if strict {
                sink_support_radius(body, dx_fine)
            } else {
                body.accretion_radius().unwrap_or(0.0)
            };
            // sphere-box overlap against the root interior, per axis.
            let mut clip_lo = [0.0f64; NDIM];
            let mut clip_hi = [0.0f64; NDIM];
            let mut overlaps = true;
            for ax in 0..NDIM {
                let rlo = rg.x_lo[ax] + (rg.interior.spaces[ax].lo + rg.index_offset[ax]) as f64 * rg.dx[ax];
                let rhi = rg.x_lo[ax] + (rg.interior.spaces[ax].hi + rg.index_offset[ax]) as f64 * rg.dx[ax];
                let p: f64 = body.position[ax];
                clip_lo[ax] = (p - racc).max(rlo);
                clip_hi[ax] = (p + racc).min(rhi);
                overlaps &= clip_lo[ax] < clip_hi[ax];
            }
            if !overlaps {
                return;
            }
            for ax in 0..NDIM {
                let flo = fg.x_lo[ax] + (fg.interior.spaces[ax].lo + fg.index_offset[ax]) as f64 * fg.dx[ax];
                let fhi = fg.x_lo[ax] + (fg.interior.spaces[ax].hi + fg.index_offset[ax]) as f64 * fg.dx[ax];
                if !(clip_lo[ax] >= flo && clip_hi[ax] <= fhi) {
                    violation = Some(format!(
                        "refinement x decomposition: body {} sink support sphere (radius {racc:.4}: the \
                         accretion sphere, the drain mask and slip shell to their f64 support, and the \
                         stencil reach) clip [{:.4}, {:.4}] leaves this tile's finest level \
                         [{flo:.4}, {fhi:.4}] on axis {ax}",
                        body.idx,
                        clip_lo[ax],
                        clip_hi[ax]
                    ));
                    return;
                }
            }
        });
        violation
    }

    /// true when any accretion sphere overlaps this hierarchy's root interior — the
    /// decomposed driver's guard input: on a refined run, draining is confined to tiles
    /// carrying a fine patch, since reflux protection covers the fine regions alone.
    pub fn accretion_overlaps_root(&self) -> bool {
        let root = &self.levels[0].state;
        let Some(im) = root.immersed.as_ref() else {
            return false;
        };
        let rg = &root.geom;
        let mut hit = false;
        im.bodies.visit_accretion(|body| {
            let racc: f64 = body.accretion_radius().unwrap_or(0.0);
            let mut overlaps = true;
            for ax in 0..NDIM {
                let rlo = rg.x_lo[ax]
                    + (rg.interior.spaces[ax].lo + rg.index_offset[ax]) as f64 * rg.dx[ax];
                let rhi = rg.x_lo[ax]
                    + (rg.interior.spaces[ax].hi + rg.index_offset[ax]) as f64 * rg.dx[ax];
                let p: f64 = body.position[ax];
                overlaps &= (p - racc).max(rlo) < (p + racc).min(rhi);
            }
            hit |= overlaps;
        });
        hit
    }

    /// the local half of the decomposed body step: reduce this tile's finest-level
    /// backward feedback (force/torque/accreted mass receipts) into its diagnostics
    /// accumulator. the caller consolidates the partials across tiles and applies the
    /// identical global delta everywhere via `apply_global_body_deltas`.
    pub fn finest_body_feedback(&mut self, dt: f64) {
        // the body couples to the run's finest level, which the tiles holding it partition; a
        // tile short of that level holds none of the cells the single hierarchy reduces, and its
        // coarser gas, covered there by the finer levels, adds nothing to the reaction
        if !self.levels[0].state.has_bodies() || self.levels.len() < self.run_levels() {
            return;
        }
        let fi = self.levels.len() - 1;
        let finest = &mut self.levels[fi];
        let needs_fb = finest
            .state
            .immersed
            .as_ref()
            .is_some_and(|im| im.bodies.needs_feedback());
        if needs_fb {
            prof("body_feedback", || {
                finest.kernels.body_feedback(&finest.state, dt)
            });
        }
    }

    /// drain this tile's finest-level body-delta partials (the exact diagnostics), resetting the
    /// accumulator. empty when the tile carries no bodies.
    pub fn take_body_deltas(&mut self) -> Vec<symbi_ib::ExactBodyDelta<NDIM>> {
        let fi = self.levels.len() - 1;
        let Some(im) = self.levels[fi].state.immersed.as_mut() else {
            return Vec::new();
        };
        let deltas = im.diagnostics.exact_totals();
        im.diagnostics.reset();
        deltas
    }

    /// the global half of the decomposed body step: apply the cross-tile-summed deltas +
    /// the prescribed orbit advance to this tile's finest bodies (identical input on every
    /// tile -> identical body state, the lockstep contract), record the global per-step
    /// exchange in the history, sync the advanced positions/velocities to the coarser
    /// levels, and re-check the clipped sink containment.
    pub fn apply_global_body_deltas(
        &mut self,
        deltas: &[symbi_ib::BodyDelta<f64, NDIM>],
        dt: f64,
        time: f64,
    ) {
        if let Err(message) = self.try_apply_global_body_deltas(deltas, dt, time) {
            panic!("{message}");
        }
    }

    /// `apply_global_body_deltas` returning the clipped sink-containment violation as an error,
    /// for a caller that ends its session by name instead of panicking
    pub fn try_apply_global_body_deltas(
        &mut self,
        deltas: &[symbi_ib::BodyDelta<f64, NDIM>],
        dt: f64,
        time: f64,
    ) -> Result<(), String> {
        if !self.levels[0].state.has_bodies() {
            return Ok(());
        }
        let fi = self.levels.len() - 1;
        {
            let finest = &mut self.levels[fi].state;
            let im = finest.immersed.as_mut().unwrap();
            symbi_ib::apply_body_deltas(&mut im.bodies, deltas, dt);
            im.history.push(time, dt, deltas);
        }
        let truth: Vec<_> = {
            let bodies = &self.levels[fi].state.immersed.as_ref().unwrap().bodies;
            (0..bodies.len())
                .map(|bb| (bodies.get(bb).position, bodies.get(bb).velocity))
                .collect()
        };
        for ll in 0..fi {
            if let Some(im) = self.levels[ll].state.immersed.as_mut() {
                for (bb, (pos, vel)) in truth.iter().enumerate() {
                    let body = im.bodies.get_mut(bb);
                    body.position = *pos;
                    body.velocity = *vel;
                }
            }
        }
        match self.sink_containment_violation() {
            Some(message) => Err(message),
            None => Ok(()),
        }
    }

    /// body feedback + motion at the tail of an accepted root step: the finest level owns the
    /// sink and the diagnostics; the (prescribed) motion advances there once at the root dt,
    /// then positions and velocities sync outward so every level's gravity sees the same bodies.
    pub fn root_body_step(&mut self, dt: f64) {
        if !self.levels[0].state.has_bodies() {
            return;
        }
        let fi = self.levels.len() - 1;
        let finest = &mut self.levels[fi];
        // the backward feedback reduction (force/torque/accreted-mass) is only
        // needed for bodies whose dynamics consume it — two-way-coupled or
        // accreting. a one-way fixed gravitational mass skips the entire pass.
        let needs_fb = finest
            .state
            .immersed
            .as_ref()
            .is_some_and(|im| im.bodies.needs_feedback());
        if needs_fb {
            // the backward reduction sweeps the full domain (~11 outputs per
            // body: force/torque/mass/energy) — a real per-step cost, instrumented
            // so the profile accounts for it explicitly.
            prof("body_feedback", || {
                finest.kernels.body_feedback(&finest.state, dt)
            });
        }
        finest.state.dt = dt;
        prof("body_motion", || evolve_bodies(&mut finest.state));

        let truth: Vec<_> = {
            let bodies = &self.levels[fi].state.immersed.as_ref().unwrap().bodies;
            (0..bodies.len())
                .map(|bb| (bodies.get(bb).position, bodies.get(bb).velocity))
                .collect()
        };
        for ll in 0..fi {
            if let Some(im) = self.levels[ll].state.immersed.as_mut() {
                for (bb, (pos, vel)) in truth.iter().enumerate() {
                    let body = im.bodies.get_mut(bb);
                    body.position = *pos;
                    body.velocity = *vel;
                }
            }
        }
        self.assert_sinks_inside_finest();
    }
}

/// the coarser-level proxy of each body: the same mass, softening, and motion, with accretion
/// and every magnetic coupling removed, so the finest level alone drains, dissipates, or slips
/// the field. rigid surfaces remain active because a body may cross a coarse-fine boundary and
/// must act on uncovered coarse cells.
fn gravity_only<const D: usize>(
    bodies: &symbi_ib::BodyCollection<f64, D>,
) -> symbi_ib::BodyCollection<f64, D> {
    let mut coll = bodies.clone();
    coll.visit_all_mut(|body| {
        if let symbi_ib::BodyKind::BlackHole { softening, .. } = body.kind {
            body.kind = symbi_ib::BodyKind::Gravitational { softening };
        }
        body.spec.magnetic = symbi_ib::MagneticSpec::None;
    });
    coll
}

/// the outer radius of a sink's operator support on a grid of spacing `dx`: the accretion sphere
/// plus the width over which its drain mask `chi(phi, dx)` stays nonzero in f64, or, for a
/// magnetic-slip body, the shell `4 chi (1 - chi)` of width w centered `placement` widths off the
/// surface, whichever reaches farther, plus the three-cell reach of the current gather, the edge
/// scatter, and the curl. beyond this radius every kernel of the drain and the slip writes an
/// exact zero.
fn sink_support_radius<const D: usize>(body: &symbi_ib::Body<f64, D>, dx: f64) -> f64 {
    let racc: f64 = body.accretion_radius().unwrap_or(0.0);
    let widths = symbi_ib::sdf::mask_support_widths();
    let drain = racc + widths * dx;
    let slip = match body.spec.magnetic {
        symbi_ib::MagneticSpec::Slip {
            shell_width,
            placement,
            ..
        } => racc + placement * shell_width + widths * shell_width,
        _ => racc,
    };
    drain.max(slip) + 3.0 * dx
}
