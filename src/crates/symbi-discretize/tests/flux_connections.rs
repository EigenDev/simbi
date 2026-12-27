// =============================================================================
// flux_connections.rs
//
// check the storage fields exchanged by traced face and cell operators.
// usage:
//   cargo test -p symbi-discretize --test flux_connections
// =============================================================================

use symbi_discretize::gv::{
    rmhd_flux_poynting_gv, rmhd_hlld_flux_poynting_gv, rmhd_poynting_transfer_gv,
};
use symbi_discretize::{
    CellFieldStage, Coords, GrHydroStage, GrMhdFan, GrMhdStage, Spacetime, Spacing, chi_flux_gv,
    chi_godunov_gv, imhd_flux_gv, iso_flux_gv, rhd_flux_gr_gv, rmhd_flux_gr_gv,
};
use symbi_ir::{FieldBind, FieldRef, KernelProgram, SweepAxis};

fn outputs(program: &KernelProgram) -> Vec<FieldRef> {
    program
        .writes()
        .iter()
        .map(|write| match write.destination {
            FieldBind::Ref(field) => field,
            ref other => panic!("expected a storage field, got {other:?}"),
        })
        .collect()
}

fn inputs(program: &KernelProgram, select: impl Fn(FieldRef) -> bool) -> Vec<FieldRef> {
    program
        .kernel()
        .field_inputs()
        .iter()
        .filter_map(|(_, binding)| match *binding {
            FieldBind::Ref(field) if select(field) => Some(field),
            _ => None,
        })
        .collect()
}

#[test]
fn meridional_sweeps_supply_all_momenta_and_the_azimuthal_induction() {
    use FieldRef::{BFlux, FluxMag, MassFlux, MomFlux, NrgFlux};
    let chart = Coords::Cylindrical;
    let metric = Spacetime::SchwarzschildKS;
    let spacing = &[Spacing::Uniform; 2];
    let axes = &[0, 2];
    let gas = GrHydroStage::new(chart, metric, spacing, axes, 3);
    let mhd = GrMhdStage::new(chart, metric, spacing, axes);
    let mut fan = vec![FieldRef::flux_den()];
    fan.extend((0..3).map(FieldRef::flux_mom));
    fan.push(FieldRef::flux_nrg());
    let mut magnetic = fan.clone();
    magnetic.extend((0..3).map(FluxMag));
    for dd in 0..2 {
        for rusanov in [false, true] {
            assert_eq!(outputs(&rhd_flux_gr_gv(&gas, dd, rusanov)), fan);
        }
        for solver in [GrMhdFan::Hlle, GrMhdFan::Hlld, GrMhdFan::Rusanov] {
            assert_eq!(outputs(&rmhd_flux_gr_gv(&mhd, dd, solver)), magnetic);
        }
    }
    let mut expected = vec![MassFlux(0), MassFlux(1), NrgFlux(0), NrgFlux(1)];
    for cc in 0..3 {
        expected.extend((0..2).map(|axis| MomFlux { axis, comp: cc }));
    }
    expected.sort();
    for stage in [gas.trace(), mhd.trace(), mhd.replay()] {
        let mut fields = inputs(&stage, |field| {
            matches!(field, MassFlux(_) | MomFlux { .. } | NrgFlux(_))
        });
        fields.sort();
        assert_eq!(fields, expected);
    }
    for stage in [CellFieldStage::Euler, CellFieldStage::Rk2] {
        let update = stage.trace(chart, metric, spacing, 3, axes);
        assert_eq!(
            inputs(&update, |field| matches!(field, BFlux { .. })),
            [BFlux { dir: 0, comp: 1 }, BFlux { dir: 1, comp: 1 }]
        );
        assert_eq!(outputs(&update), [FieldRef::BCell(1)]);
    }
}

#[test]
fn isothermal_sweeps_end_after_momentum_or_induction() {
    let gas = [
        FieldRef::flux_den(),
        FieldRef::flux_mom(0),
        FieldRef::flux_mom(1),
    ];
    assert_eq!(outputs(&iso_flux_gv::<2>(1)), gas);
    let mut magnetic = gas.to_vec();
    magnetic.push(FieldRef::flux_mom(2));
    magnetic.extend((0..3).map(FieldRef::FluxMag));
    assert_eq!(outputs(&imhd_flux_gv(2, 1, 1)), magnetic);
}

#[test]
fn dye_uses_the_mass_flux_on_its_own_sweep() {
    let mut dye = Vec::new();
    for dd in 0..3 {
        let face = chi_flux_gv(3, dd);
        assert_eq!(
            inputs(&face, |_| true),
            [FieldRef::MassFlux(dd as u8), FieldRef::PrimChi]
        );
        let fields = outputs(&face);
        assert_eq!(fields, [FieldRef::ChiFlux(dd as u8)]);
        dye.extend(fields);
    }
    assert_eq!(
        inputs(&chi_godunov_gv(3), |field| matches!(
            field,
            FieldRef::ChiFlux(_)
        )),
        dye
    );
}

#[test]
fn compatible_energy_reads_the_transverse_pair_from_each_fan() {
    use FieldRef::{FaceMag, FaceNrg, FluxMag};
    for dd in 0..2 {
        let transfer = rmhd_poynting_transfer_gv(2, SweepAxis::new(dd, 2));
        let tt = (1 - dd) as u8;
        let fields = inputs(&transfer, |_| true);
        assert_eq!(fields, [FieldRef::flux_nrg(), FluxMag(tt), FaceMag(tt)]);
        assert_eq!(outputs(&transfer), [FaceNrg, FieldRef::flux_nrg()]);
        for fan in [rmhd_flux_poynting_gv, rmhd_hlld_flux_poynting_gv] {
            let writes = outputs(&fan(2, dd as u8, dd));
            for field in &fields {
                assert_eq!(writes.iter().filter(|out| *out == field).count(), 1);
            }
        }
    }
}

#[test]
fn reconstruction_reads_each_primitive_in_physical_component_order() {
    use FieldRef::{BFaceNormal, PrimMag, PrimPre, PrimRho, PrimVel};
    use symbi_discretize::coords::FaceMotion;
    use symbi_discretize::{Recon, adiabatic_flux_gv, nmhd_flux_gv};

    let mut gas = vec![PrimRho, PrimVel(0), PrimVel(1), PrimVel(2), PrimPre];
    for recon in [Recon::Plm, Recon::Ppm] {
        let sweep = adiabatic_flux_gv::<3>(2, recon, FaceMotion::Stationary);
        assert_eq!(inputs(&sweep, |_| true), gas);
    }
    assert_eq!(inputs(&iso_flux_gv::<3>(2), |_| true), gas);
    gas.extend([PrimMag(0), PrimMag(1), PrimMag(2), BFaceNormal]);
    assert_eq!(inputs(&nmhd_flux_gv(2, 1, 2), |_| true), gas);
    gas.retain(|&field| field != PrimPre);
    gas.insert(0, FieldRef::IsoCs2);
    assert_eq!(inputs(&imhd_flux_gv(2, 1, 2), |_| true), gas);
}
