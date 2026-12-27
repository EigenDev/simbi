// =============================================================================
// sweep_dependencies.rs
//
// check the ordering between real face programs and their cell consumers.
// usage:
//   cargo test -p symbi-discretize --test sweep_dependencies
// =============================================================================

use symbi_discretize::{
    CellFieldStage, Coords, GrMhdFan, GrMhdStage, Recon, Spacetime, Spacing, adiabatic_flux_gv,
    chi_flux_gv, rmhd_flux_gr_gv,
};
use symbi_ir::{Composition, Dependence, FieldBind, FieldRef, KernelProgram};

fn raw_fields(a: &Composition, b: &KernelProgram) -> Vec<FieldRef> {
    let mut fields: Vec<_> = a
        .aggregate_effects()
        .dependences_into(&b.effects())
        .into_iter()
        .filter_map(|dep| match dep {
            Dependence::Raw {
                resource: FieldBind::Ref(field),
            } => Some(field),
            _ => None,
        })
        .collect();
    fields.sort();
    fields
}

#[test]
fn an_unbound_fan_cannot_run_in_parallel_with_its_dye_consumer() {
    let face = adiabatic_flux_gv::<2>(
        1,
        Recon::Plm,
        symbi_discretize::coords::FaceMotion::Stationary,
    );
    let dye = chi_flux_gv(2, 1);
    let mass = FieldRef::MassFlux(1);
    let write = Composition::leaf(face);
    assert_eq!(raw_fields(&write, &dye), [mass]);
    let conflict = write
        .parallel(dye)
        .expect_err("dye reads the fan's mass flux");
    assert_eq!(conflict.resources(), [&FieldBind::Ref(mass)]);
}

#[test]
fn an_in_plane_fan_orders_the_out_of_plane_cell_field() {
    let chart = Coords::Cylindrical;
    let metric = Spacetime::SchwarzschildKS;
    let spacing = &[Spacing::Uniform; 2];
    let axes = &[0, 2];
    let stage = GrMhdStage::new(chart, metric, spacing, axes);
    let face = rmhd_flux_gr_gv(&stage, 0, GrMhdFan::Hlle);
    let update = CellFieldStage::Euler.trace(chart, metric, spacing, 3, axes);
    let writes = Composition::leaf(face);
    let fields = raw_fields(&writes, &update);
    assert_eq!(
        fields,
        [
            FieldRef::BFlux { dir: 0, comp: 1 },
            FieldRef::BFlux { dir: 1, comp: 1 }
        ]
    );
}

#[test]
fn binding_the_sweep_identifies_just_its_own_faces() {
    use symbi_ir::SweepAxis;
    let stage = GrMhdStage::new(
        Coords::Cylindrical,
        Spacetime::SchwarzschildKS,
        &[Spacing::Uniform; 2],
        &[0, 2],
    );
    for dd in 0..2 {
        let axis = SweepAxis::new(dd, 2);
        let dir = dd as u8;
        let face = rmhd_flux_gr_gv(&stage, dir, GrMhdFan::Hlld);
        let writes = Composition::sweep(face, axis);
        let mut expected = vec![FieldRef::MassFlux(dir), FieldRef::NrgFlux(dir)];
        expected.extend((0..3).map(|comp| FieldRef::MomFlux { comp, axis: dir }));
        expected.sort();
        assert_eq!(raw_fields(&writes, &stage.trace()), expected);
        assert_eq!(raw_fields(&writes, &stage.replay()), expected);
        let update = CellFieldStage::Rk2.trace(
            Coords::Cylindrical,
            Spacetime::SchwarzschildKS,
            &[Spacing::Uniform; 2],
            3,
            &[0, 2],
        );
        assert_eq!(
            raw_fields(&writes, &update),
            [FieldRef::BFlux { dir, comp: 1 }]
        );
    }
}

#[test]
fn disjoint_flux_buffers_allow_parallel_sweeps() {
    use symbi_discretize::coords::FaceMotion;
    use symbi_ir::SweepAxis;
    let fan = |dd| {
        Composition::sweep(
            adiabatic_flux_gv::<2>(dd as u8, Recon::Plm, FaceMotion::Stationary),
            SweepAxis::new(dd, 2),
        )
    };
    let both = fan(0)
        .parallel(fan(1))
        .expect("each sweep has its own output buffers");
    assert!(both.fusion_windows().is_empty(), "the sweeps bind different axes");
    assert!(fan(0).parallel(fan(0)).is_err());
    assert!(fan(0).parallel(chi_flux_gv(2, 1)).is_ok());
    let dye = chi_flux_gv(2, 1);
    assert_eq!(raw_fields(&both, &dye), [FieldRef::MassFlux(1)]);
    assert_eq!(
        both.then(dye).ordered_dependences(),
        [Dependence::Raw {
            resource: FieldBind::Ref(FieldRef::MassFlux(1)),
        }]
    );
}
