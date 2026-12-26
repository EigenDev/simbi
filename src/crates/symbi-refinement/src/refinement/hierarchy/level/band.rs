// =============================================================================
// band.rs
//
// align interface bands on the level clock.
//
// usage:
//   cargo check -p symbi-refinement
// =============================================================================

use super::{
    BandSeam, BandSide, BoundaryType, Domain, ExecutionSpace, Field, Hierarchy, KernelSet,
    LevelData, MemorySpace, Metric, RATIO, Regime, Space, advance_clock, band_seam,
    index_offsets, phase_probe, prof, rewrite_band_seam,
};

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K>
    Hierarchy<R, NDIM, DOF, M, E, S, Mem, K>
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, f64>,
{

    /// the band of the seam on `axis` (low or `high` side) of level `level + 1`'s whole patch
    /// that this tile holds cells of on level `level`
    pub fn band_seam(&self, level: usize, axis: usize, high: bool) -> Option<BandSeam<NDIM>> {
        let coarse = &self.levels[level];
        let fine = &self.levels[level + 1];
        let coverage = coarse.coverage.as_ref().unwrap();
        let whole = fine.patch_interior.as_ref().map_or_else(
            || coverage.clone(),
            |p| {
                Domain::new(std::array::from_fn(|a| Space {
                    name: p.spaces[a].name,
                    lo: p.spaces[a].lo.div_euclid(RATIO as isize),
                    hi: p.spaces[a].hi.div_euclid(RATIO as isize),
                }))
            },
        );
        // the uncovered cell's update over one step depends on cells within `reach` per stage;
        // the band holds the cells its own stencils read and two more, each of which removes a
        // limiter-slope hop from the path the conservatively restricted interior's class offset
        // takes to reach it (measured ~10x attenuation per cell on the sealed class column).
        // capped by the decode's unrolled chain.
        let band = (coarse.kernels.reconstruction_reach() as usize + 2).min(symbi_discretize::WB_CF_CHAIN_MAX as usize);
        // on the root, the side beyond the uncovered cell is a decomposition cut when it is a
        // coarse-fine side: the tile across it holds that cell
        let side = if high { coarse.state.boundaries.hi(axis) } else { coarse.state.boundaries.lo(axis) };
        let start_across_cut = level == 0 && side == BoundaryType::CoarseFine;
        band_seam(coverage, &whole, &coarse.state.geom.interior, band, axis, high, start_across_cut)
    }

    /// whether a seam band of level `level + 1` this tile rewrites starts its chains from the
    /// uncovered cell in the tile's halo, across a cut on the patch face
    pub fn band_starts_across_cut(&self, level: usize) -> bool {
        if !self.rewrites_bands(level) {
            return false;
        }
        let interior = &self.levels[level].state.geom.interior;
        (0..NDIM).any(|axis| {
            [false, true].into_iter().any(|high| {
                self.band_seam(level, axis, high).is_some_and(|seam| {
                    let span = &interior.spaces[axis];
                    seam.side == BandSide::Near && (seam.uncovered < span.lo || seam.uncovered >= span.hi)
                })
            })
        })
    }

    /// the balanced restriction of level `level`'s seam bands from level `level + 1`:
    /// the covered coarse cells within the evolution reach of each coarse-fine seam
    /// are rewritten onto the coarse mechanical chain from the uncovered cell beyond
    /// the seam, carrying the fine departure. runs after the conservative restriction
    /// and the coarse c2p, and rebuilds the band's conserved energy, which requires
    /// the gamma-law closure the kernel set reports.
    /// the balanced restriction of one seam band of level `level + 1` this tile holds, on level
    /// `level`: the near side's chains start at the uncovered cell, the far side's resume from the
    /// anchors the driver carried into its halo
    pub fn rewrite_band_seam(&self, level: usize, seam: &BandSeam<NDIM>) {
        let coarse = &self.levels[level];
        let fine = &self.levels[level + 1];
        let gamma = coarse.kernels.gamma_law().unwrap_or_else(|| {
            panic!(
                "the balanced coarse-fine restriction rebuilds the seam band's energy under the \
                 gamma law; level {level}'s kernel set reports another energy closure"
            )
        });
        let departure = fine.band_departure.get_or_init(|| {
            Field::zeros(&fine.state.geom.allocated).expect("band departure scratch")
        });
        // the coarse level's own scratch holds the restricted departures; its other
        // role -- the fine encode target of the seam one level up -- writes the
        // interior edge strips, disjoint from the coverage strips written here.
        let coarse_departure = coarse.band_departure.get_or_init(|| {
            Field::zeros(&coarse.state.geom.allocated).expect("band departure scratch")
        });
        let fine_anchor = fine.band_anchor.get_or_init(|| {
            Field::zeros(&fine.state.geom.allocated).expect("band anchor scratch")
        });
        let fine_reference = fine.band_reference.get_or_init(|| {
            Field::zeros(&fine.state.geom.allocated).expect("band reference scratch")
        });
        let coarse_anchor = coarse.band_anchor.get_or_init(|| {
            Field::zeros(&coarse.state.geom.allocated).expect("band anchor scratch")
        });
        let coarse_reference = coarse.band_reference.get_or_init(|| {
            Field::zeros(&coarse.state.geom.allocated).expect("band reference scratch")
        });
        self.probe_band("band input", level, seam);
        prof("refine_restrict_balanced", || {
            rewrite_band_seam(
                seam,
                &fine.state.fields.prim,
                &fine.state.geom.interior,
                departure,
                fine_anchor,
                fine_reference,
                coarse_departure,
                &coarse.state.fields.prim,
                coarse
                    .state
                    .fields
                    .cons
                    .nrg_field()
                    .expect("the balanced restriction needs cons.nrg"),
                &coarse.state.geom.interior,
                coarse_anchor,
                coarse_reference,
                gamma,
                &fine.state.geom.x_lo,
                &fine.state.geom.dx,
                &index_offsets(&fine.state.geom),
                &coarse.state.geom.x_lo,
                &coarse.state.geom.dx,
                &index_offsets(&coarse.state.geom),
                &coarse.state.immersed.as_ref().unwrap().bodies,
            )
        });
        self.probe_band("band output", level, seam);
    }

    /// the phase probe's record of one band rewrite's operands: the coarse band with its chain
    /// row out to the reference and the uncovered cell, the fine band with its reference row, and
    /// the seam, geometry, gamma and body scalars the kernels read. the coarse chain of a band
    /// cell runs along the seam normal from the reference row to the cell, one step per cell, in
    /// that order; the departure restriction averages the cell's 2^D children
    fn probe_band(&self, stage: &'static str, level: usize, seam: &BandSeam<NDIM>) {
        if !phase_probe::enabled() {
            return;
        }
        symbi_substrate::regimes::substrate_gpu::device_sync::<Mem>();
        let (coarse, fine) = (&self.levels[level], &self.levels[level + 1]);
        let ax = seam.axis;
        let (reference, fine_row) = match seam.side {
            BandSide::Near => (seam.uncovered, None),
            BandSide::Far { row, fine_row } => (row, Some(fine_row)),
        };
        let mut coarse_region = seam.band.clone();
        for c in [reference, seam.uncovered] {
            coarse_region.spaces[ax].lo = coarse_region.spaces[ax].lo.min(c);
            coarse_region.spaces[ax].hi = coarse_region.spaces[ax].hi.max(c + 1);
        }
        let mut fine_region = seam.fine_band.clone();
        if let Some(r) = fine_row {
            fine_region.spaces[ax].lo = fine_region.spaces[ax].lo.min(r);
            fine_region.spaces[ax].hi = fine_region.spaces[ax].hi.max(r + 1);
        }
        let lattice = |l: &LevelData<R, NDIM, DOF, M, E, S, Mem, K>, region: &Domain<NDIM>| {
            let prim = &l.state.fields.prim;
            let mut fields: Vec<(&'static str, &Field<f64, NDIM, Mem>)> = vec![("rho", &prim.rho)];
            for (k, v) in prim.vel.iter().enumerate().take(3) {
                fields.push((["v0", "v1", "v2"][k], v));
            }
            if let Some(p) = prim.pre_field() {
                fields.push(("pre", p));
            }
            if let Some(e) = l.state.fields.cons.nrg_field() {
                fields.push(("nrg", e));
            }
            for (name, f) in [("departure", &l.band_departure), ("anchor", &l.band_anchor), ("reference", &l.band_reference)] {
                if let Some(f) = f.get() {
                    fields.push((name, f));
                }
            }
            phase_probe::operand_lattice(region, &l.state.geom.allocated, l.state.geom.index_offset, &fields)
        };
        let mut scalars = vec![("gamma".to_string(), coarse.kernels.gamma_law().unwrap_or(f64::NAN))];
        for (name, l) in [("coarse", coarse), ("fine", fine)] {
            let off = index_offsets(&l.state.geom);
            for a in 0..NDIM {
                scalars.push((format!("{name} x_lo_{a}"), l.state.geom.x_lo[a]));
                scalars.push((format!("{name} dx_{a}"), l.state.geom.dx[a]));
                scalars.push((format!("{name} idx_off_{a}"), off[a]));
            }
        }
        let mut bodies = Vec::new();
        crate::refinement::transfer::push_body_slot_scalars(&coarse.state.immersed.as_ref().unwrap().bodies, &mut bodies);
        scalars.extend(bodies.into_iter().enumerate().map(|(k, v)| (format!("body scalar {k}"), v)));
        scalars.push(("chain steps (WB_CF_CHAIN_MAX)".to_string(), symbi_discretize::WB_CF_CHAIN_MAX as f64));
        let seam_text = format!(
            "axis {ax} high {} side {:?} uncovered {} edge {} face_index {} reference row {reference} fine reference row {fine_row:?} band {:?} fine band {:?} (local indices)",
            seam.high, seam.side, seam.uncovered, seam.edge, seam.face_index, seam.band.spaces, seam.fine_band.spaces
        );
        let off = coarse.state.geom.index_offset[ax];
        let band = (seam.band.spaces[ax].lo + off, seam.band.spaces[ax].hi + off);
        phase_probe::band(stage, level, (ax, seam.high, reference + off, band), seam_text, scalars, lattice(coarse, &coarse_region), lattice(fine, &fine_region));
    }

    /// advance this level's clock (fine levels only; the root clock is the driver's). pure extraction.
    pub(super) fn level_clock(&mut self, level: usize, dt: f64) {
        if level > 0 {
            let s = &mut self.levels[level].state;
            (s.time, s.iteration) = advance_clock(s.time, s.iteration, dt);
        }
    }
}
