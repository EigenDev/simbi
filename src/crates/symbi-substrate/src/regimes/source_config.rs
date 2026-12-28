// =============================================================================
// source_config.rs
//
// place a built-in Cartesian source family on a fused or additive kernel.
// the kernel set determines the dispatch prefix and dimensionality.
//
// usage:
//  let kernels = configure_source(kernels, &laws)?;
// =============================================================================

use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_source_compile::{CompositionError, SimulationLaws};
use symbi_xpu::MemorySpace;

use crate::regimes::substrate::IsoSubstrateKernelSet;
use crate::regimes::substrate_kernels::FusedSourceBinding;
use crate::regimes::substrate_newton::AdiabaticSubstrateKernelSet;

pub trait ConfigureSource: Sized {
    const PREFIX: &'static str;
    const DIM: usize;
    fn route_fused(self, binding: FusedSourceBinding) -> Self;
    fn route_additive(self, binding: FusedSourceBinding) -> Self;
}

impl<Mem: MemorySpace, Sc: Scalar + OrderedNumeric, const D: usize> ConfigureSource
    for IsoSubstrateKernelSet<Mem, Sc, D>
{
    const PREFIX: &'static str = "iso";
    const DIM: usize = D;

    fn route_fused(self, b: FusedSourceBinding) -> Self {
        self.with_fused_source(b)
    }
    fn route_additive(self, b: FusedSourceBinding) -> Self {
        self.with_additive_source(b)
    }
}

impl<Mem: MemorySpace, Sc: Scalar + OrderedNumeric, const D: usize> ConfigureSource
    for AdiabaticSubstrateKernelSet<Mem, Sc, D>
{
    const PREFIX: &'static str = "adiabatic";
    const DIM: usize = D;

    fn route_fused(self, b: FusedSourceBinding) -> Self {
        self.with_fused_source(b)
    }
    fn route_additive(self, b: FusedSourceBinding) -> Self {
        self.with_additive_source(b)
    }
}

/// bind the declared family once. the additive pass covers unbaked families.
pub fn configure_source<K: ConfigureSource>(
    kernels: K,
    laws: &SimulationLaws<'_>,
) -> Result<K, CompositionError> {
    configure_source_with(kernels, laws, symbi_aot::kernel_exists)
}

fn configure_source_with<K: ConfigureSource>(
    kernels: K,
    laws: &SimulationLaws<'_>,
    baked: impl FnOnce(&str) -> bool,
) -> Result<K, CompositionError> {
    let Some(family) = laws.fused_family()? else {
        return Ok(kernels);
    };
    let binding = FusedSourceBinding::from(family);
    let name = format!(
        "{}_godunov_stage_with_{}_{}d",
        K::PREFIX,
        binding.source_id,
        K::DIM
    );
    Ok(if baked(&name) {
        kernels.route_fused(binding)
    } else {
        kernels.route_additive(binding)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use symbi_algebra::{Domain, Space};
    use symbi_hydro::regime_spec::ISO_NEWTONIAN_SPEC;
    use symbi_source_compile::{Overlay, point_mass, uniform_accel};

    use symbi_xpu::HostMemory;

    fn laws(overlay: Overlay) -> SimulationLaws<'static> {
        SimulationLaws::new(&ISO_NEWTONIAN_SPEC).with(overlay, 2)
    }

    fn iso_set() -> IsoSubstrateKernelSet<HostMemory, f64, 2> {
        let alloc = Domain::<2>::new([
            Space {
                name: "x",
                lo: 0,
                hi: 8,
            },
            Space {
                name: "y",
                lo: 0,
                hi: 8,
            },
        ]);
        IsoSubstrateKernelSet::<HostMemory, f64, 2>::new(0.1, 0.4, &alloc)
    }

    #[test]
    fn picks_fused_when_baked() {
        // is_baked = true -> the binding folds into godunov; no additive pass.
        let ks = configure_source_with(
            iso_set(),
            &laws(point_mass(1.0, vec![0.0, 0.0], 0.0)),
            |_| true,
        )
        .unwrap();
        assert!(ks.fused_source.is_some(), "baked family must route fused");
        assert!(
            ks.additive_source.is_none(),
            "fused path must NOT also set additive"
        );
        assert_eq!(
            ks.fused_source.as_ref().unwrap().source_id,
            "point_mass_grav"
        );
    }

    #[test]
    fn falls_back_to_additive_when_unbaked() {
        // is_baked = false -> the same binding routes to the additive pass.
        let ks = configure_source_with(
            iso_set(),
            &laws(point_mass(1.0, vec![0.0, 0.0], 0.0)),
            |_| false,
        )
        .unwrap();
        assert!(
            ks.additive_source.is_some(),
            "unbaked family must route additive"
        );
        assert!(
            ks.fused_source.is_none(),
            "additive fallback must NOT also set fused"
        );
        assert_eq!(
            ks.additive_source.as_ref().unwrap().source_id,
            "point_mass_grav"
        );
    }

    #[test]
    fn empty_overlay_leaves_set_source_free() {
        let ks = configure_source_with(iso_set(), &laws(Overlay::none()), |_| true).unwrap();
        assert!(ks.fused_source.is_none() && ks.additive_source.is_none());
    }

    #[test]
    fn real_registry_bakes_point_mass_iso_2d() {
        // end-to-end against the actual AOT registry: point_mass is baked for
        // iso 2d, so the production `configure_source` routes it fused — proves
        // the kernel-name format + the registry consult agree with the bake.
        let ks = configure_source(iso_set(), &laws(point_mass(1.0, vec![0.0, 0.0], 0.0))).unwrap();
        assert!(
            ks.fused_source.is_some(),
            "point_mass IS baked for iso 2d -> fused"
        );
    }

    #[test]
    fn uniform_accel_routes_too() {
        // the other family resolves its own slug + scalars (g_ext_k).
        let ks = configure_source_with(iso_set(), &laws(uniform_accel(vec![0.0, -1.0])), |_| true)
            .unwrap();
        assert_eq!(ks.fused_source.as_ref().unwrap().source_id, "uniform_accel");
    }

    #[test]
    fn multiple_families_are_refused_before_kernel_selection() {
        let overlay = point_mass(1.0, vec![0.0, 0.0], 0.0) + uniform_accel(vec![0.0, -1.0]);
        let result =
            configure_source_with(iso_set(), &laws(overlay), |_| panic!("partial binding"));
        assert!(matches!(
            result,
            Err(CompositionError::MultipleFusedFamilies { count: 2 })
        ));
    }
}
