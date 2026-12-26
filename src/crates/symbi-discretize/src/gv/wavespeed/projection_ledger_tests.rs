// =============================================================================
// projection_ledger_tests.rs
//
// projection ledger tests checks for wavespeed.
//
// usage:
//   cargo test -p symbi-discretize --lib projection_ledger_tests::
// =============================================================================

use super::*;
use super::magnetic_projection::fofc_project_gr_mhd_build;

/// the projection ledger's diagnostic channels are appended writes computed
/// from existing nodes: the candidate (D, S_i, tau) writes are the identical
/// DAG nodes whether the diagnostics are on or off, so the candidate state
/// the projection produces is byte-identical and the receipts are pure
/// evidence. the production kernel is the diagnostics-on build.
#[test]
fn diagnostics_do_not_touch_the_candidate_writes() {
    let build = |diag| {
        fofc_project_gr_mhd_build(
            Coords::Cartesian,
            Spacetime::KerrKS,
            &[Spacing::Uniform; 3],
            &[0, 1, 2],
            diag,
        )
    };
    let program_off = build(false);
    let writes_off = program_off.writes();
    let program_on = build(true);
    let writes_on = program_on.writes();
    assert_eq!(
        writes_on.len(),
        writes_off.len() + 4,
        "the diagnostics-on build appends exactly the four ledger channels"
    );
    for (i, off) in writes_off.iter().enumerate() {
        assert_eq!(
            off.destination.name(),
            writes_on[i].destination.name(),
            "candidate write {i} destination diverges"
        );
        assert_eq!(
            off.value, writes_on[i].value,
            "candidate write {i} references a different DAG node — the diagnostics \
             perturbed the candidate arithmetic"
        );
    }
    for extra in &writes_on[writes_off.len()..] {
        assert!(
            extra.destination.name().contains("xd_"),
            "the appended writes are the diagnostic channels: {}",
            extra.destination.name()
        );
    }
}

#[test]
fn source_theta_uses_one_shared_density_endpoint() {
    let program = fofc_source_theta_gr_mhd_gv(
        Coords::Cartesian,
        Spacetime::KerrKS,
        &[Spacing::Uniform; 3],
        &[0, 1, 2],
    );
    let kernel = program.kernel();
    let writes = program.writes();
    let paths: Vec<String> = kernel
        .field_inputs()
        .iter()
        .map(|(_, bind)| bind.name())
        .collect();
    assert!(paths.iter().any(|path| path == "a_den"));
    assert!(
        paths.iter().all(|path| path != "x_den"),
        "a metric source must not introduce a second density endpoint"
    );
    assert_eq!(writes.len(), 1);
    assert_eq!(writes[0].key, "theta");
    assert_eq!(writes[0].destination.name(), "theta");
}
