// =============================================================================
// sampling.rs
//
// sample a composite slice at the finest level covering each point.
//
// usage:
//   let view = hierarchy.field_slice_composite(max_dim, index, orientation, zoom);
// =============================================================================

use super::Hierarchy;
use symbi_geometry::Metric;
use symbi_hydro::regime::Regime;
use symbi_sim::state::{FieldDecimation, FieldKind};
use symbi_sim::substrate_seam::KernelSet;
use symbi_xpu::{ExecutionSpace, MemorySpace};

impl<R, const NDIM: usize, const DOF: usize, M, E, S, Mem, K, Sc>
    Hierarchy<R, NDIM, DOF, M, E, S, Mem, K, Sc>
where
    Sc: symbi_hydro::Scalar + symbi_algebra::OrderedNumeric,
    R: Regime<Sc, NDIM> + Copy,
    M: Metric<Sc, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
    K: KernelSet<NDIM, DOF, Mem, Sc>,
{
    /// decimate the hierarchy to a screen-sized density heatmap, compositing the
    /// nested refinement levels: each root cell descends to the finest level whose
    /// `coverage` box contains it (a single nested box per level, ratio 2), so
    /// the refined region shows its fine detail and the rest shows the coarse grid.
    /// a single-level hierarchy is just the root decimation. cost is screen-bounded.
    pub fn field_slice_composite(
        &self,
        max_dim: usize,
        index: usize,
        orient: usize,
        zoom: usize,
    ) -> Option<FieldDecimation> {
        // single grid: the root is the only level, so reuse the plain per-state decimation.
        if self.levels.len() <= 1 {
            return self.levels[0]
                .state
                .field_slice_oriented(max_dim, index, orient, zoom);
        }
        if !Mem::IS_HOST_ACCESSIBLE {
            return None;
        }
        let (kind, name) = self.levels[0].state.nth_field(index);
        let interior = &self.levels[0].state.geom.interior;
        // the display axes per orientation (the same law as field_slice_oriented):
        // (horizontal, vertical) of the picture; the remaining 3D axis holds its
        // mid-plane index. 2D shows (0, 1).
        let (ah, av) = if NDIM >= 3 {
            match orient % 3 {
                1 => (0usize, 2usize),
                2 => (1, 2),
                _ => (0, 1),
            }
        } else {
            (0, 1)
        };
        // the zoomed window: a centered span of size/2^zoom, at least 4 cells.
        let windowed = |sp: &symbi_algebra::Space| -> symbi_algebra::Space {
            if zoom == 0 {
                return sp.clone();
            }
            let size = sp.size() as isize;
            let span = (size >> zoom.min(4)).max(4.min(size));
            let mid = sp.lo + size / 2;
            symbi_algebra::Space {
                name: sp.name,
                lo: mid - span / 2,
                hi: mid - span / 2 + span,
            }
        };
        let sp0 = windowed(&interior.spaces[ah]);
        let sp1 = windowed(interior.spaces.get(av)?); // None on a 1D grid
        let (nx, ny) = (sp0.size(), sp1.size());
        if nx == 0 || ny == 0 {
            return None;
        }
        let m = max_dim.max(1);
        let sx = ((nx + m - 1) / m).max(1);
        let sy = ((ny + m - 1) / m).max(1);
        let out_w = (nx + sx - 1) / sx;
        let out_h = (ny + sy - 1) / sy;
        let (lo0, hi0, lo1, hi1) = (sp0.lo, sp0.hi, sp1.lo, sp1.hi);
        // the base root index: mid-plane on every non-display axis.
        let base: [isize; NDIM] = std::array::from_fn(|ax| {
            let s = &interior.spaces[ax];
            s.lo + (s.size() / 2) as isize
        });

        let mut data = Vec::with_capacity(out_w * out_h);
        let mut vmin = f64::INFINITY;
        let mut vmax = f64::NEG_INFINITY;
        for j in 0..out_h {
            let y0 = lo1 + (j * sy) as isize;
            let y1 = (y0 + sy as isize).min(hi1);
            for i in 0..out_w {
                let x0 = lo0 + (i * sx) as isize;
                let x1 = (x0 + sx as isize).min(hi0);
                // block-average the root-cell footprint, each root cell resolved to
                // the finest level covering it.
                let mut sum = 0.0_f64;
                let mut cnt = 0u32;
                let mut ry = y0;
                while ry < y1 {
                    let mut rx = x0;
                    while rx < x1 {
                        let mut idx = base;
                        idx[ah] = rx;
                        idx[av] = ry;
                        sum += self.sample_finest_at(idx, kind);
                        cnt += 1;
                        rx += 1;
                    }
                    ry += 1;
                }
                let v = sum / cnt.max(1) as f64;
                vmin = vmin.min(v);
                vmax = vmax.max(v);
                data.push(v as f32);
            }
        }
        Some(FieldDecimation {
            width: out_w,
            height: out_h,
            data,
            vmin,
            vmax,
            name: name.into(),
            preserve_aspect: false,
        })
    }

    /// resolve a root-level index to the finest level covering it and read the
    /// field there — the axis-general coverage descent (the display slice builds
    /// the root index per its own orientation/zoom and hands it here).
    fn sample_finest_at(&self, mut idx: [isize; NDIM], kind: FieldKind) -> f64 {
        let mut lvl = 0usize;
        while lvl + 1 < self.levels.len() {
            let cov = match &self.levels[lvl].coverage {
                Some(c) if c.contains(idx) => c,
                _ => break,
            };
            let finer = &self.levels[lvl + 1].state.geom.interior;
            idx = std::array::from_fn(|ax| finer.spaces[ax].lo + (idx[ax] - cov.spaces[ax].lo) * 2);
            lvl += 1;
        }
        self.levels[lvl].state.field_value(idx, kind)
    }
}
