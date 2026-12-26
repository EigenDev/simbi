// =============================================================================
// forcing.rs
//
// build forcing and injection terms for individual source slots.
//
// usage:
//   cargo check -p symbi-source-compile
// =============================================================================

use crate::state_law_gv::StateLawGv;
use symbi_algebra::Numeric;
use super::{Gv, SourceProgram, law_params};

/// the axiomatic velocity-relaxation momentum source (a sponge / buffer zone): `S_mom_k =
/// max(kappa, 0) * rho * (v_ref_k - vel_k)`, the linear drag toward a reference velocity `v_ref`.
/// the `field` carries `outputs = [kappa, v_ref_0 .. v_ref_{D-1}]` (the rate, then the D-vector
/// target). the lift clamps `kappa` non-negative so the relaxation damps — the stability
/// invariant that `force`/`raw` leave to the caller. pair with [`velocity_relaxation_energy_source`] for
/// the work term (energy regimes), which traces the same lift over the same field so the
/// coupling stays in step.
pub fn velocity_relaxation_momentum_source(field: &SourceProgram, d: usize) -> SourceProgram {
    assert_eq!(
        field.outputs().len(),
        1 + d,
        "velocity_relaxation_momentum_source: field must be [kappa, v_ref_0..v_ref_{}], got {} outputs",
        d - 1,
        field.outputs().len(),
    );
    SourceProgram::trace(|cx| {
        let rho = cx.scalar(law_params::RHO);
        let vel: Vec<Gv> = (0..d).map(|k| cx.scalar(&law_params::vel(k))).collect();
        let f = cx.splice_source_as_scalars(field);
        symbi_hydro::source_term::velocity_relaxation_momentum(rho, &vel, f[0], &f[1..1 + d])
    })
}

/// the axiomatic velocity-relaxation energy source: `S_nrg = sum_k vel_k * S_mom_k` — the work the
/// relaxation drag does, derived from the same field the momentum source uses (so the energy
/// bookkeeping stays in step). energy regimes only. with `kappa >= 0` the work term is
/// sign-definite: the relaxation removes kinetic energy whenever `vel` departs from `v_ref`.
pub fn velocity_relaxation_energy_source(field: &SourceProgram, d: usize) -> SourceProgram {
    assert_eq!(
        field.outputs().len(),
        1 + d,
        "velocity_relaxation_energy_source: field must be [kappa, v_ref_0..v_ref_{}], got {} outputs",
        d - 1,
        field.outputs().len(),
    );
    SourceProgram::trace(|cx| {
        let rho = cx.scalar(law_params::RHO);
        let vel: Vec<Gv> = (0..d).map(|k| cx.scalar(&law_params::vel(k))).collect();
        let f = cx.splice_source_as_scalars(field);
        vec![symbi_hydro::source_term::velocity_relaxation_energy(
            rho,
            &vel,
            f[0],
            &f[1..1 + d],
        )]
    })
}

// the full conserved-state relaxation (buffer zone) sources. `field` carries `outputs =
// [kappa, den_ref, mom_ref_0..mom_ref_{D-1}, nrg_ref]` — the rate, then the reference conserved
// state; `nrg_ref` (output `2+D`) is present only when the regime has energy. all three sources
// trace their lift over the same field so masking `kappa` (output 0) masks the whole relaxation.

/// the full-state relaxation of a buffer zone, as the three conserved sources
/// `S_U = max(kappa,0) * (U_ref - U)` for den, mom and (on an energy regime) nrg.
///
/// the reference is supplied as PRIMITIVES — `[kappa, rho_ref, vel_ref_0..vel_ref_{D-1},
/// pre_ref]` — and converted by the regime's own `to_conserved` through `law`, as is the
/// cell's current state. that is what makes one wire serve every regime: a newtonian gas
/// relaxes `rho v`, a relativistic one `rho h W^2 v`, and a curved background the
/// densitized `sqrt(gamma) rho h W^2 v`, without any of those laws being restated here.
/// it also removes the closure from the wire: the enthalpy comes from the regime, so a
/// synge gas no longer needs a `1/(gamma-1)` that has no value under its closure.
///
/// masking rides `kappa` alone, which factors into every channel; masking the reference
/// would corrupt the state the flow relaxes toward rather than where it relaxes.
pub(crate) fn user_sponge_sources(
    field: &SourceProgram,
    d: usize,
    law: &symbi_hydro::state_law::StateLaw,
    has_energy: bool,
) -> Result<Vec<(String, SourceProgram)>, String> {
    let want = if has_energy { 3 + d } else { 2 + d };
    if field.outputs().len() != want {
        return Err(format!(
            "sponge needs [kappa, rho_ref, vel_ref_0..vel_ref_{}{}]: got {} outputs, expected {want}",
            d.saturating_sub(1),
            if has_energy { ", pre_ref" } else { "" },
            field.outputs().len(),
        ));
    }
    // the conserved pair at one slot: the reference state and the cell's own, both through
    // the same conversion, so the difference is a genuine departure rather than a
    // comparison between two spellings of "conserved".
    let slot = |pick: SpongeSlot| -> Result<SourceProgram, String> {
        let mut err: Option<String> = None;
        let built = SourceProgram::trace(|cx| {
            let f = cx.splice_source_as_scalars(field);
            let kappa = symbi_hydro::source_term::clamp_rate(f[0]);
            let cur_rho = cx.scalar(law_params::RHO);
            let cur_vel: Vec<Gv> = (0..d).map(|k| cx.scalar(&law_params::vel(k))).collect();
            let cur_pre = if has_energy {
                cx.scalar(law_params::PRE)
            } else {
                Gv::ZERO
            };
            let ref_pre = if has_energy { f[2 + d] } else { Gv::ZERO };
            let convert = |rho, vel, pre| match d {
                1 => law.to_conserved_gv_flat::<1>(rho, vel, pre),
                2 => Ok(law.to_conserved_gv::<2>(cx, rho, vel, pre)),
                3 => Ok(law.to_conserved_gv::<3>(cx, rho, vel, pre)),
                other => Err(format!("sponge: unsupported dimension {other}")),
            };
            let u_ref = match convert(f[1], &f[2..2 + d], ref_pre) {
                Ok(u) => u,
                Err(e) => {
                    err = Some(e);
                    return vec![Gv::ZERO];
                }
            };
            let u_cur = match convert(cur_rho, &cur_vel, cur_pre) {
                Ok(u) => u,
                Err(e) => {
                    err = Some(e);
                    return vec![Gv::ZERO];
                }
            };
            let relax = |k: usize| kappa * (u_ref[k] - u_cur[k]);
            match pick {
                SpongeSlot::Den => vec![relax(0)],
                SpongeSlot::Mom => (0..d).map(|k| relax(1 + k)).collect(),
                SpongeSlot::Nrg => vec![relax(1 + d)],
            }
        });
        match err {
            Some(e) => Err(e),
            None => Ok(built),
        }
    };

    let mut out = vec![
        ("den".to_string(), slot(SpongeSlot::Den)?),
        ("mom".to_string(), slot(SpongeSlot::Mom)?),
    ];
    if has_energy {
        out.push(("nrg".to_string(), slot(SpongeSlot::Nrg)?));
    }
    Ok(out)
}

/// which conserved slot a sponge lift emits.
#[derive(Clone, Copy)]
enum SpongeSlot {
    Den,
    Mom,
    Nrg,
}

/// identity passthrough of a contiguous output subrange of a lowered user `field` as a standalone
/// source: the selected outputs are written straight to their conserved slot, carrying the
/// field's values as they stand (like `raw`, scoped to a slice of the outputs).
/// this is the mechanism that splits one multi-output injection field across the den/mom/nrg slots,
/// so a single config additively deposits mass, momentum, and energy at once. `outputs` selects
/// which of `field`'s outputs feed this slot (den: `0..1`; mom: `1..1+D`; nrg: `1+D..2+D`).
pub fn user_inject_slot_source(
    field: &SourceProgram,
    outputs: std::ops::Range<usize>,
) -> SourceProgram {
    SourceProgram::trace(|cx| {
        let f = cx.splice_source_as_scalars(field);
        f[outputs].to_vec()
    })
}
