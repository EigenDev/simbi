// =============================================================================
// sampling.rs
//
// collect census values from fields and tiles.
//
// usage:
//   cargo check -p symbi-sim
// =============================================================================

use super::{
    CENSUS_FIELD, Cadence, CensusEvaluator, CensusPartial, ReductionOp, RegisteredCensus,
    resolve_census_param,
};

/// the per-cell artifacts a census sample reduces over: one field per accumulator, plus the
/// destination bucket of every cell.
///
/// double precision independent of the simulation's own carrier. an extensive accumulator is a sum
/// over every cell of a bin, so on a few million cells a single-precision running sum outgrows the
/// terms still being added to it and absorbs the whole tail — a total that is smooth, positive and
/// wrong in its third digit. the artifacts are the census's own, so widening them here costs one
/// buffer per accumulator and settles the question for every backend.
pub struct CensusFields<const D: usize, Mem: symbi_xpu::MemoryStorage> {
    pub values: Vec<symbi_grid::Field<f64, D, Mem>>,
    pub segment: symbi_grid::Field<f64, D, Mem>,
    /// geometry/coverage stamp of a reusable, geometry-only segment field. `None` means the next
    /// sample must produce the segment along with its values.
    pub segment_stamp: std::sync::Mutex<Option<u64>>,
    /// the fields the census map reads on a store of narrower fields, widened to f64: one buffer
    /// per read field, allocated at the first sample and rewritten by every later one. empty on a
    /// store of f64 fields, whose own buffers the map binds
    pub widened_inputs: std::sync::Mutex<Vec<symbi_grid::Field<f64, D, Mem>>>,
}

impl<const D: usize, const DOF: usize, Mem: symbi_xpu::MemorySpace, Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric> crate::state::FieldStore<D, DOF, Mem, Sc> {
    /// commit one sample per registration, tagged with the level that produced it: each partial
    /// rounded once; a registration whose partial is `None` was not due and records nothing
    pub fn record_census(&mut self, time: f64, level: usize, partials: &[CensusPartial]) {
        assert_eq!(self.censuses.len(), partials.len(), "one census partial per registration");
        for (registered, partial) in self.censuses.iter_mut().zip(partials) {
            if matches!(partial, CensusPartial::None) {
                continue;
            }
            let (values, dropped) = partial.round();
            registered.history.push_at_level(time, level as u64, &values, dropped);
            registered.mark_sampled(level, time);
        }
    }

    /// the persistent scratch of registration `index`, allocated on first use and reused after.
    ///
    /// the artifacts of a census have a fixed shape for the life of a run — one full-grid field per
    /// accumulator plus the bucket — so reallocating them per sample moves that memory for no
    /// information. reuse is sound because a fill writes every interior cell and the ghosts, which
    /// are the only cells a fill does not reach, are excluded once at allocation and never move.
    ///
    /// the pool is built for every registration at once, since it is published through a single
    /// write; `index` is a position in `censuses`.
    ///
    /// the registration list is passed in rather than read from this store because on a refinement
    /// hierarchy the registrations live on the root alone, while the scratch they are evaluated
    /// into belongs to whichever level is being reduced.
    pub fn census_scratch_pooled(
        &self,
        censuses: &[RegisteredCensus],
        index: usize,
    ) -> Option<&CensusFields<D, Mem>> {
        if self.workspace.census_scratch.get().is_none() {
            let pool: Vec<CensusFields<D, Mem>> = censuses
                .iter()
                .map(|registered| self.census_scratch(&registered.evaluator))
                .collect::<Option<_>>()?;
            let _ = self.workspace.census_scratch.set(pool);
        }
        let pool = self.workspace.census_scratch.get()?;
        assert!(
            index < pool.len(),
            "census registration {index} was sampled, but the scratch pool holds {} entry(ies). \
             the pool is sized once from the registration list, so a census registered after the \
             first sample has no artifacts and would otherwise reduce another census's buffers",
            pool.len()
        );
        pool.get(index)
    }

    /// allocate the per-cell artifacts with every cell excluded.
    ///
    /// separated from the fill so a compiled map can write into the same scratch: the exclusion
    /// default is what makes ghosts, and any cell a fill skips, absent from the reduction rather
    /// than silently binned into bucket zero.
    pub fn census_scratch(&self, ev: &CensusEvaluator) -> Option<CensusFields<D, Mem>> {
        let n_values = ev.spec.n_values();
        let values: Vec<symbi_grid::Field<f64, D, Mem>> = (0..n_values)
            .map(|_| symbi_grid::Field::<f64, D, Mem>::zeros(&self.geom.allocated))
            .collect::<Result<_, _>>()
            .ok()?;
        let segment = symbi_grid::Field::<f64, D, Mem>::zeros(&self.geom.allocated).ok()?;
        if Mem::IS_HOST_ACCESSIBLE {
            let excluded = ev.spec.excluded_marker();
            for c in self.geom.allocated.iter() {
                segment.view_mut().set(c, excluded);
            }
        }
        Some(CensusFields {
            values,
            segment,
            segment_stamp: std::sync::Mutex::new(None),
            widened_inputs: std::sync::Mutex::new(Vec::new()),
        })
    }
}

impl<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric>
    crate::state::SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>
where
    R: symbi_hydro::regime::Regime<Sc, D>,
    M: symbi_geometry::Metric<Sc, D> + Copy,
    E: symbi_hydro::eos::Eos<Sc>,
    S: symbi_xpu::ExecutionSpace,
    Mem: symbi_xpu::MemorySpace,
{
    /// evaluate a census over this level's interior, producing the value fields and the
    /// bucket assignment a segmented reduction consumes.
    ///
    /// the bin coordinates and the values come from one compiled graph per cell, so a
    /// subexpression shared between an axis and a value is evaluated once. the `dv` leaf
    /// resolves to the block geometry's lab-frame cell volume — the same measure the
    /// finite-volume update uses — which is what keeps an extensive sum correct on a
    /// curvilinear grid.
    ///
    /// `covered` is this level's cells that a finer level resolves. they are excluded from the
    /// reduction: the finer level contributes the same physical volume at its own resolution, so
    /// counting both would add the refined region twice — a total that is wrong by exactly the
    /// refined volume and otherwise entirely plausible. a level with no finer neighbor passes
    /// `None` and every interior cell is a leaf.
    ///
    /// returns `None` when the fields are not host-accessible (a device-resident run); the
    /// device path renders its own kernel rather than reading cells from the host.
    pub fn census_fields(
        &self,
        ev: &CensusEvaluator,
        covered: Option<&symbi_algebra::Domain<D>>,
    ) -> Option<CensusFields<D, Mem>> {
        let fields = self.census_scratch(ev)?;
        self.census_fill_interpreted(ev, &fields)?;
        if let Some(region) = covered {
            self.census_exclude_covered(ev, &fields, region);
        }
        Some(fields)
    }

    /// mark a level's covered cells excluded, after a fill that did not know about them.
    ///
    /// host only, and reachable only behind the per-cell interpreter, which refuses a
    /// device-resident store. the production path dispatches a constant fill over the covered
    /// region instead, because walking it here on a device-resident hierarchy would leave the
    /// covered cells carrying the bucket the map assigned them — counting the refined volume on
    /// both levels and inflating every extensive total by exactly that volume.
    pub fn census_exclude_covered(
        &self,
        ev: &CensusEvaluator,
        fields: &CensusFields<D, Mem>,
        covered: &symbi_algebra::Domain<D>,
    ) {
        assert!(
            Mem::IS_HOST_ACCESSIBLE,
            "census '{}': the covered region cannot be excluded by a host walk on a \
             device-resident store; dispatch a constant fill over it instead",
            ev.spec.name()
        );
        let excluded = ev.spec.excluded_marker();
        for c in covered.iter() {
            fields.segment.view_mut().set(c, excluded);
        }
    }

    /// evaluate the registered expressions into `fields` over every interior cell.
    ///
    /// a finer level's coverage is not honoured here: `census_exclude_covered` marks those cells
    /// afterwards. skipping them during the walk instead would leave whatever the scratch already
    /// held, which on a reused buffer is the previous sample's bucket rather than the exclusion.
    pub fn census_fill_interpreted(
        &self,
        ev: &CensusEvaluator,
        fields: &CensusFields<D, Mem>,
    ) -> Option<()> {
        if !Mem::IS_HOST_ACCESSIBLE {
            return None;
        }
        // a census reads the primitives, and seeding writes only the conserved state. on a
        // store whose primitives have never been recovered they are still zeros, so a
        // census sampled there would report a total mass of zero as though it were physics.
        assert!(
            self.store.has_recovered_primitives(),
            "census '{}' sampled before the conserved-to-primitive recovery has run; the \
             primitive fields are still empty, so every accumulator would read zero",
            ev.spec.name()
        );
        // an isothermal regime carries no pressure field. a census that reads `pre` there
        // would silently accumulate zeros, so it is refused instead.
        assert!(
            !(ev.reads_pressure() && self.fields.prim.pre.is_none()),
            "census '{}' reads the per-cell pressure, but this regime carries no pressure \
             field (isothermal)",
            ev.spec.name()
        );

        let bg = self.geom.block_geometry_at::<Sc, _>(self.physics.metric);
        // the lab-frame measure: on a homologously expanding mesh the conserved density
        // multiplies the physical volume, so an extensive total stays constant as a(t) grows.
        let a = self.motion.a;
        let n_axes = ev.spec.axes().len();
        let n_values = ev.spec.n_values();

        let (values, segment) = (&fields.values, &fields.segment);

        let params = ev.params_for();
        // the census dag has a handful of leaves (position, time, the local primitives, dv,
        // the config's tunables); the fixed buffers keep the per-cell path allocation-free.
        const MAX_PARAMS: usize = 32;
        const MAX_OUT: usize = 64;
        assert!(
            params.len() <= MAX_PARAMS,
            "census '{}': more than {MAX_PARAMS} declared params",
            ev.spec.name()
        );
        assert!(
            n_axes + n_values <= MAX_OUT,
            "census '{}': more than {MAX_OUT} axis + value expressions",
            ev.spec.name()
        );

        let pre_field = self.fields.prim.pre.as_ref();
        let jit = ev.eval.jit_components(CENSUS_FIELD);
        for c in self.geom.interior.iter() {
            let rho = self.fields.prim.rho.view().at(c).to_f64();
            let vel: [f64; DOF] = std::array::from_fn(|k| self.fields.prim.vel[k].view().at(c).to_f64());
            let pre = pre_field.map_or(0.0, |f| f.view().at(c).to_f64());
            let dv = bg.labframe_volume(c, Sc::from_f64(a)).to_f64();
            let x = self.geom.expression_point(c);

            let mut inbuf = [0.0f64; MAX_PARAMS];
            for (i, p) in params.iter().enumerate() {
                inbuf[i] =
                    resolve_census_param::<D>(p, rho, &vel, pre, dv, &x, self.time, &ev.params);
            }
            let inputs = &inbuf[..params.len()];

            // the native path when every expression compiled, else the interpreter (only
            // when a node fell outside the jit subset).
            let mut out = [0.0f64; MAX_OUT];
            if let Some(jit) = jit {
                for (k, cf) in jit.iter().enumerate() {
                    cf.call(inputs, &mut out[k..k + 1]);
                }
            } else {
                let named: Vec<(&str, f64)> = params
                    .iter()
                    .zip(inputs)
                    .map(|(n, v)| (n.as_str(), *v))
                    .collect();
                let s = ev
                    .eval
                    .eval(CENSUS_FIELD, &named)
                    .expect("census: compiled field missing");
                out[..s.len()].copy_from_slice(&s);
            }

            // the outputs are the axis coordinates followed by the accumulator values,
            // matching `CensusConfig::output_nodes`.
            segment
                .view_mut()
                .set(c, ev.spec.segment_marker(&out[..n_axes]) as f64);
            for v in 0..n_values {
                values[v].view_mut().set(c, out[n_axes + v]);
            }
        }

        Some(())
    }
}

/// the partial sample of one level cut into tiles, every tile reduced on its device against the
/// run's `registrations` and the exact partials merged; `None` when the run registers no census.
/// `covered(tile)` is the tile's cells a finer level resolves
#[allow(clippy::too_many_arguments)]
pub fn tile_census_partials<'c, const D: usize, const DOF: usize, Mem, Sc, K>(
    stores: &[&crate::state::FieldStore<D, DOF, Mem, Sc>],
    registrations: &[RegisteredCensus],
    kernels: &[&K],
    devices: &[i32],
    level: usize,
    cadence: Option<Cadence>,
    covered: impl Fn(usize) -> Option<&'c symbi_algebra::Domain<D>>,
    now: f64,
) -> Option<Vec<CensusPartial>>
where
    Mem: symbi_xpu::MemorySpace,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
    K: crate::substrate_seam::KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    if registrations.is_empty() {
        return None;
    }
    let ops: Vec<ReductionOp> = registrations.iter().map(|r| r.evaluator.spec().op()).collect();
    let mut total = vec![CensusPartial::None; ops.len()];
    for (ii, store) in stores.iter().enumerate() {
        let partials = symbi_xpu::with_device(devices[ii], || {
            kernels[ii].census_partials(store, registrations, level, cadence, covered(ii), now)
        })
        .unwrap_or_else(|| panic!("tile {ii}: its kernel set samples no census"));
        for ((acc, add), op) in total.iter_mut().zip(&partials).zip(&ops) {
            acc.merge(add, *op);
        }
    }
    Some(total)
}

/// the registered censuses of an unrefined grid cut into tiles, at the tail of an accepted step
/// and at the clock the tiles then hold: the tiles' exact partials merged into the whole grid's
/// sample, which every tile records
pub fn sample_tile_censuses<const D: usize, const DOF: usize, Mem, Sc, K>(stores: &mut [&mut crate::state::FieldStore<D, DOF, Mem, Sc>], kernels: &[&K], devices: &[i32])
where
    Mem: symbi_xpu::MemorySpace,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
    K: crate::substrate_seam::KernelSet<D, DOF, Mem, Sc> + ?Sized,
{
    let now = stores[0].time;
    let partials = {
        let shared: Vec<&crate::state::FieldStore<D, DOF, Mem, Sc>> = stores.iter().map(|s| &**s).collect();
        crate::driver::prof("census", || tile_census_partials(&shared, &shared[0].censuses, kernels, devices, 0, None, |_| None, now))
    };
    if let Some(partials) = partials {
        for store in stores.iter_mut() {
            store.record_census(now, 0, &partials);
        }
    }
}
