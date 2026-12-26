// =============================================================================
// geometry.rs
//
// derive interface measures from the chart.
//
// usage:
//   cargo check -p symbi-refinement
// =============================================================================

use super::{
    Domain, ExecutionSpace, FaceMetric, Field, Hierarchy, KernelSet, MemorySpace, Metric,
    Regime, SimStateGeneric, restrict_bface, restrict_bface_densitized,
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

    /// level `ll`'s face metric on a curved spacetime, built on first use from the level's metric
    /// at every face center of its staggered lattice; `None` on a flat spacetime or a level
    /// without staggered faces
    pub fn face_metric(&self, ll: usize) -> Option<&FaceMetric<NDIM, Mem>> {
        let level = &self.levels[ll];
        level
            .face_metric
            .get_or_init(|| {
                let mhd = level.state.fields.mhd.as_ref()?;
                let domains: [Domain<NDIM>; NDIM] = std::array::from_fn(|d| mhd.bface[d].domain().clone());
                curved_face_metric(&level.state, &domains)
            })
            .as_ref()
    }

    /// the face metric over the faces of level `level`'s gathered parent stencil, from the parent
    /// level's geometry; `None` without a stencil or on a flat spacetime
    pub(super) fn stencil_face_metric(&self, level: usize) -> Option<&FaceMetric<NDIM, Mem>> {
        let stencil = self.levels[level].face_stencil.as_ref()?;
        stencil
            .metric
            .get_or_init(|| {
                let domains: [Domain<NDIM>; NDIM] = std::array::from_fn(|d| stencil.old[d].domain().clone());
                curved_face_metric(&self.levels[level - 1].state, &domains)
            })
            .as_ref()
    }

    /// level `level + 1`'s staggered faces restricted into the faces of level `level` it covers:
    /// the densitized flux on a curved spacetime, the face field itself on a flat one
    pub(in super::super) fn restrict_faces_into(&self, level: usize) {
        let coarse = &self.levels[level];
        let fine = &self.levels[level + 1];
        let cov = coarse.coverage.as_ref().unwrap();
        let (cmhd, fmhd) = (coarse.state.fields.mhd.as_ref().unwrap(), fine.state.fields.mhd.as_ref().unwrap());
        match (self.face_metric(level), self.face_metric(level + 1)) {
            (Some(cm), Some(fm)) => restrict_bface_densitized(&fmhd.bface, fm, &cmhd.bface, cm, cov),
            _ => restrict_bface(&fmhd.bface, &cmhd.bface, cov),
        }
    }
}

/// sqrt(gamma) of `state`'s metric at the center of every face in `domains`, one domain per face
/// axis in `state`'s index space, its reciprocal and the staging scratches; `None` on a flat
/// spacetime or a level without staggered faces. a face's coordinate carries the level's global
/// index offset, so every tile evaluates the face the single hierarchy does at the same point
fn curved_face_metric<R, const NDIM: usize, const DOF: usize, M, E, S, Mem>(
    state: &SimStateGeneric<R, NDIM, DOF, M, E, S, Mem>,
    domains: &[Domain<NDIM>; NDIM],
) -> Option<FaceMetric<NDIM, Mem>>
where
    R: Regime<f64, NDIM> + Copy,
    M: Metric<f64, NDIM> + Copy + Send + Sync,
    E: symbi_hydro::eos::EosFor<f64, <R as Regime<f64, NDIM>>::Energy> + Copy + Send + Sync,
    S: ExecutionSpace,
    Mem: MemorySpace + Sync,
{
    state.fields.mhd.as_ref()?;
    if matches!(state.geom.spacetime, symbi_geometry::Spacetime::Minkowski) {
        return None;
    }
    let metric = state.physics.metric;
    let face_field = |d: usize, f: &dyn Fn(f64) -> f64| {
        let field = Field::zeros(&domains[d]).expect("face metric field");
        {
            let v = field.view_mut();
            for c in domains[d].iter() {
                let g = metric.sqrt_det_gamma(symbi_algebra::Tensor::new(state.geom.face_coord(c, d)));
                v.set(c, f(g));
            }
        }
        field
    };
    Some(FaceMetric {
        sqrtg: std::array::from_fn(|d| face_field(d, &|g| g)),
        inv_sqrtg: std::array::from_fn(|d| face_field(d, &|g| 1.0 / g)),
        scratch: std::array::from_fn(|d| Field::zeros(&domains[d]).expect("face metric scratch")),
        scratch_new: std::array::from_fn(|d| Field::zeros(&domains[d]).expect("face metric scratch")),
    })
}
