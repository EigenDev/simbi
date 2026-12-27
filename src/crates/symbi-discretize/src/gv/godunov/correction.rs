// =============================================================================
// correction.rs
//
// snapshot candidate states and splice corrected face fluxes.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use super::{
    Coords, CtCellCt, CtFaceCt, FieldRef, Gv, KernelProgram, KernelWrite, KernelWrites,
    PhysComp, Spacetime, Spacing, cell_geometry_gv, trace_kernel,
};

/// snapshot `u_n = cons` — a pure pointwise copy (the RK2 stage-0 hold), geometry-independent
/// (works for every coord system). copies the energy too when `has_energy`. write root == the
/// read field node (a direct buffer copy).
pub fn snapshot_gv(ncomp: usize, has_energy: bool) -> KernelProgram {
    trace_kernel(gas_snapshot(ncomp, has_energy))
}

/// copy each gas component into the step-start state on the launch domain.
pub fn gas_snapshot(
    ncomp: usize,
    has_energy: bool,
) -> impl for<'t> FnOnce(symbi_ir::TraceCx<'t>) -> KernelWrites {
    move |cx| {
        let den = cx.field("cons_den", FieldRef::cons_den());
        let mom: Vec<Gv> = (0..ncomp)
            .map(|kk| cx.field(&format!("cons_mom_{kk}"), FieldRef::cons_mom(kk as u8)))
            .collect();
        let nrg = has_energy.then(|| cx.field("cons_nrg", FieldRef::cons_nrg()));
        let mut writes = vec![KernelWrite::new("u_n_den", FieldRef::un_den(), den.node())];
        for (k, m) in mom.iter().enumerate() {
            writes.push(KernelWrite::new(
                format!("u_n_mom_{k}"),
                FieldRef::un_mom(k as u8),
                m.node(),
            ));
        }
        if let Some(n) = nrg {
            writes.push(KernelWrite::new("u_n_nrg", FieldRef::un_nrg(), n.node()));
        }
        writes
    }
}

/// a componentwise conserved-field copy `dst = src` over the gas conserved (den, `mom[k]`, nrg?).
/// used to (a) restore `cons <- u_stage` so the first-order redo reconstructs from the physical
/// stage-input state, and (b) save the high-order per-direction fluxes before the redo overwrites the
/// live flux buffers (both are ConsFields). explicit-field dispatch: slots `s_*` (source) -> `d_*`
/// (dest).
pub fn fofc_copy_gv(ncomp: usize, has_energy: bool) -> KernelProgram {
    trace_kernel(|cx| {
        let mut writes = KernelWrites::new();
        let mut cp = |name: &str| {
            let v = cx.field(&format!("s_{name}"), &format!("s_{name}"));
            writes.push(KernelWrite::new(
                format!("d_{name}"),
                format!("d_{name}"),
                v.node(),
            ));
        };
        cp("den");
        for k in 0..ncomp {
            cp(&format!("mom_{k}"));
        }
        if has_energy {
            cp("nrg");
        }
        writes
    })
}

/// the TroubledCell decode: materialize the fallback flag from the
/// authoritative C2pStatus channel the recovery kernel wrote — zero accepted,
/// nonzero rejected — as the exact 0/1 mask the splice kernels consume. the
/// recovery classified this very state and nothing mutates the primitives
/// between the recovery and the fallback pass, so the decode carries the same
/// fact; classification lives with the recovery, this only re-encodes it.
pub fn fofc_flag_from_status_gv() -> KernelProgram {
    trace_kernel(|cx| {
        let status = cx.field("status", "status");
        let flag = Gv::select(status.cmp_eq(Gv::ZERO), Gv::ZERO, Gv::ONE);
        vec![KernelWrite::new("flag", "flag", flag.node())]
    })
}

/// keep only the flagged cells whose admissibility carries information about the timestep: drop
/// everything on the causally disconnected side of the mask surface. the outer horizon
/// `r_+ = M + sqrt(M^2 - a^2)` is one-way on a horizon-penetrating chart, so the exterior's
/// stability is set by exterior cells alone; and an excised cell is frozen at the vacuum floor,
/// numerical padding that can sit arbitrarily close to the admissible boundary forever. the
/// threshold is therefore the larger of `r_+` and the excision surface, tested on the kerr-schild
/// radius level set — the same surface and the same test the source-admissibility CFL masks on, so
/// the two agree cell for cell.
/// cartesian kerr-schild charts only; every other chart passes each flag through unchanged.
pub fn fofc_exterior_flag_gv(
    coords: Coords,
    spacetime: Spacetime,
    spacing: &[Spacing],
    axes: &[usize],
) -> KernelProgram {
    trace_kernel(|cx| {
        let ndim = axes.len();
        let centroid = cell_geometry_gv(cx, coords, spacing, axes, ndim).centroid;
        let mut position = [Gv::ZERO; 3];
        for (grid_axis, &coordinate) in axes.iter().enumerate() {
            position[coordinate] = centroid[grid_axis];
        }
        let bad = cx.field("bad", "bad");
        let exterior = if coords == Coords::Cartesian
            && matches!(spacetime, Spacetime::SchwarzschildKS | Spacetime::KerrKS)
        {
            let spin = if spacetime == Spacetime::KerrKS {
                cx.scalar("kerr_spin")
            } else {
                Gv::ZERO
            };
            let mass = cx.scalar("schwarzschild_mass");
            let r_plus = mass + (mass * mass - spin * spin).max(Gv::ZERO).sqrt();
            let r_mask = r_plus.max(cx.scalar("excision_radius"));
            let excised = symbi_ib::excise::ks_excised(&position, spin, r_mask);
            Gv::select(excised, Gv::ZERO, bad)
        } else {
            bad
        };
        vec![KernelWrite::new("exterior", "exterior", exterior.node())]
    })
}

/// the freeze acts that count as decision evidence under a legacy euclidean-sphere retry
/// exclusion: the mask where the cell center lies at or outside `|x| = retry_exclusion_radius`,
/// zero inside, on a uniform cartesian grid. the same cell-center radius test the runner's
/// horizon split applies, traced so a device run makes the decision the host run makes.
pub fn fofc_evidence_outside_sphere_gv(ndim: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let spacing = vec![Spacing::Uniform; ndim];
        let axes: Vec<usize> = (0..ndim).collect();
        let centroid = cell_geometry_gv(cx, Coords::Cartesian, &spacing, &axes, ndim).centroid;
        let mut r2 = Gv::ZERO;
        for x in &centroid {
            r2 = r2 + *x * *x;
        }
        let radius = cx.scalar("retry_exclusion_radius");
        let freeze = cx.field("freeze", "freeze");
        let evidence = Gv::select(r2.cmp_lt(radius * radius), Gv::ZERO, freeze);
        vec![KernelWrite::new("evidence", "evidence", evidence.node())]
    })
}

/// ghost-band fail-loud probe: write 1 where the density is non-finite (NaN or +-inf via
/// `(rho - rho) != 0`), else 0. run over the allocated domain (interior + ghosts): first-order flux
/// correction keeps the interior finite and acts on the interior alone, so a poisoned boundary
/// (a driven-inflow expression producing NaN, a broken bc) leaves a non-finite ghost beyond FOFC's
/// reach. a max-reduce > 0 forces the CFL rate to +inf (dt -> 0, the driver halts) — the fail-loud that
/// survives FOFC recovery. density-only, so regime- and energy-independent (one kernel per dimension);
/// a poison in any primitive reaches the density within one c2p / flux divergence.
pub fn state_finite_probe_gv() -> KernelProgram {
    trace_kernel(|cx| {
        let rho = cx.field("prim_rho", FieldRef::PrimRho);
        let flag = Gv::select(rho.is_finite_mask(), Gv::ZERO, Gv::ONE);
        vec![KernelWrite::new("flag", FieldRef::Scratch, flag.node())]
    })
}

/// the FOFC freeze tier select (the face-based redo's only per-cell state replacement): keep the
/// live spliced first-order conserved (`x_*`) where it is physical, else freeze to the stage-input
/// state `u_stage` (`us_*`) — the pre-godunov conserved, admissible from stage entry, so the final
/// c2p converges on it. the face-based splice already made every kept cell conservative (one flux per
/// face); this handles only the rare cell whose every flux update lands outside the admissible set,
/// holding its stage input so the state stays finite. that single-cell hold is the documented
/// conservation waiver — it discards the cell's flux exchange, bounded by the persistent-freeze
/// fail-loud. only the conserved is chosen; the primitive is re-derived by the c2p that follows.
pub fn fofc_select_gv(ncomp: usize, has_energy: bool) -> KernelProgram {
    trace_kernel(|cx| {
        // finite and positive: is_finite_mask rejects NaN and +-inf; the > 0 rejects a vacuum or
        // negative value. a "physical" cell is one whose density (and pressure, when modeled)
        // passes both.
        // finiteness probes as named-brand fns: a local closure cannot name the trace
        // brand, and annotating the elided lifetime mints regions invariance rejects.
        fn finite<'t>(v: Gv<'t>) -> symbi_ir::GvMask<'t> {
            v.is_finite_mask()
        }
        fn finite_pos<'t>(v: Gv<'t>) -> symbi_ir::GvMask<'t> {
            finite(v) & v.cmp_gt(Gv::ZERO)
        }
        let x_rho = cx.field("x_rho", "x_rho");
        let mut physical = if has_energy {
            let x_pre = cx.field("x_pre", "x_pre");
            finite_pos(x_rho) & finite_pos(x_pre)
        } else {
            finite_pos(x_rho)
        };
        // the full state vector: each spliced velocity is tested for finiteness (its sign is physical),
        // so a non-finite momentum riding an otherwise finite density/pressure freezes to the
        // admissible stage input.
        for k in 0..ncomp {
            let p = format!("x_vel_{k}");
            physical = physical & finite(cx.field(&p, &p));
        }
        let mut writes = KernelWrites::new();
        // the live cons (`x_*`) is read+write in place: it holds the spliced first-order result and is
        // overwritten with the chosen tier. one slot per component (read path == write path) so the IR
        // dedups it to a single in-place binding (the CT-`b` pattern), keeping input and output on a
        // single binding.
        let mut sel_inplace = |comp: &str, us| {
            let path = format!("x_{comp}");
            let x = cx.field(&path, &path);
            let chosen = Gv::select(physical, x, us);
            writes.push(KernelWrite::new(path.clone(), path, chosen.node()));
        };
        sel_inplace("den", cx.field("us_den", "us_den"));
        for k in 0..ncomp {
            sel_inplace(
                &format!("mom_{k}"),
                cx.field(&format!("us_mom_{k}"), &format!("us_mom_{k}")),
            );
        }
        if has_energy {
            sel_inplace("nrg", cx.field("us_nrg", "us_nrg"));
        }
        // the FreezeApplied channel: this select is the component performing
        // the freeze, so it reports the act — 1 where the candidate was
        // rejected and the stage-input parachute deployed, else 0.
        writes.push(KernelWrite::new(
            "freeze",
            "freeze",
            Gv::select(physical, Gv::ZERO, Gv::ONE).node(),
        ));
        writes
    })
}

/// the freeze-tier select with the immersed-body source composed inline — the lazy, buffer-free
/// form that carries a frozen cell's body gravity/accretion with it. identical to `fofc_select_gv`
/// except the freeze parachute is the stage input evolved by the body source in registers,
/// `u_stage + dt*body(u_stage)` (via `body_evolved_gv` / `body_evolved_iso_gv`). the body delta and
/// the c2p pressure that guards it are closed forms of `us_*`, so both stay in registers.
/// the guard preserves the freeze tier's physical-parachute invariant — a body
/// kick that would drive the parachute unphysical (a strong pull on a low-internal-energy cell) falls
/// back to the bare stage input. `has_energy` selects the adiabatic (evolves nrg, eos param = gamma,
/// pressure guard) vs the isothermal (density + momentum, eos param = cs, `p = cs^2 * rho > 0` so the
/// density guard alone) form. body-free regimes keep `fofc_select_gv`.
pub fn fofc_select_with_body_gv(
    ncomp: usize,
    n_bodies: usize,
    coords: Coords,
    ndim: usize,
    axes: &[usize],
    has_energy: bool,
) -> KernelProgram {
    trace_kernel(|cx| {
        // finiteness probes as named-brand fns: a local closure cannot name the trace
        // brand, and annotating the elided lifetime mints regions invariance rejects.
        fn finite<'t>(v: Gv<'t>) -> symbi_ir::GvMask<'t> {
            v.is_finite_mask()
        }
        fn finite_pos<'t>(v: Gv<'t>) -> symbi_ir::GvMask<'t> {
            finite(v) & v.cmp_gt(Gv::ZERO)
        }
        // the spliced first-order result's physicality, identical to `fofc_select_gv`: density always,
        // pressure only when the energy is modeled (iso keeps p in a separate cs^2 buffer, so its
        // select gates on the density alone), plus finiteness of every velocity component.
        let x_rho = cx.field("x_rho", "x_rho");
        let mut physical_fo = if has_energy {
            finite_pos(x_rho) & finite_pos(cx.field("x_pre", "x_pre"))
        } else {
            finite_pos(x_rho)
        };
        for k in 0..ncomp {
            let p = format!("x_vel_{k}");
            physical_fo = physical_fo & finite(cx.field(&p, &p));
        }
        // the stage input evolved by the body source, inline in registers within this kernel.
        let dt = cx.scalar("dt");
        let us_den = cx.field("us_den", "us_den");
        let us_mom: Vec<Gv> = (0..ncomp)
            .map(|k| cx.field(&format!("us_mom_{k}"), &format!("us_mom_{k}")))
            .collect();
        // the body-evolved conserved parachute + its physicality, energy-aware. `us_nrg` is bound only in
        // the adiabatic form so the isothermal kernel manifest carries the density and momentum alone.
        let (b_den, b_mom, b_nrg, usb_ok) = if has_energy {
            let gamma = cx.scalar("gamma");
            let us_nrg = cx.field("us_nrg", "us_nrg");
            let (b_den, b_mom, b_nrg, _drain) = crate::gv_immersed::body_evolved_gv(
                cx, us_den, &us_mom, us_nrg, dt, gamma, n_bodies, coords, ndim, ncomp, axes,
            );
            // guard: the parachute must itself be physical. rho = den (newtonian, W = 1); the adiabatic
            // pressure p = (gamma-1)(nrg - 0.5|mom|^2/den) is a closed form of the evolved cons.
            let mut ke = Gv::ZERO;
            for m in &b_mom {
                ke = ke + *m * *m;
            }
            let b_pre = (gamma - Gv::ONE) * (b_nrg - Gv::from_f64(0.5) * ke / b_den);
            let usb_ok = finite_pos(b_den) & finite_pos(b_pre);
            (b_den, b_mom, Some((us_nrg, b_nrg)), usb_ok)
        } else {
            // isothermal EOS: p = cs^2 * rho, so the stage-input pressure is a closed form of us_den; the
            // pressure stays positive wherever the density does, hence only the density guard.
            let us_pre = super::super::iso_cs2_gv(cx) * us_den;
            let (b_den, b_mom) = crate::gv_immersed::body_evolved_iso_gv(
                cx, us_den, &us_mom, us_pre, dt, n_bodies, coords, ndim, ncomp, axes,
            );
            let usb_ok = finite_pos(b_den);
            (b_den, b_mom, None, usb_ok)
        };
        let parachute = |ub, us| Gv::select(usb_ok, ub, us);
        // main select in place: `x_*` (the spliced first-order cons) is kept where physical, else frozen
        // to the guarded body-evolved stage input.
        let mut writes = KernelWrites::new();
        let mut sel = |comp: &str, par| {
            let path = format!("x_{comp}");
            let x = cx.field(&path, &path);
            let chosen = Gv::select(physical_fo, x, par);
            writes.push(KernelWrite::new(path.clone(), path, chosen.node()));
        };
        sel("den", parachute(b_den, us_den));
        for k in 0..ncomp {
            sel(&format!("mom_{k}"), parachute(b_mom[k], us_mom[k]));
        }
        if let Some((us_nrg, b_nrg)) = b_nrg {
            sel("nrg", parachute(b_nrg, us_nrg));
        }
        // the FreezeApplied channel: 1 where the candidate was rejected and a
        // parachute deployed — the body-evolved one or, when its guard fails,
        // the bare stage input; both waive the cell's conservation, so both
        // are the freeze act this select reports.
        writes.push(KernelWrite::new(
            "freeze",
            "freeze",
            Gv::select(physical_fo, Gv::ZERO, Gv::ONE).node(),
        ));
        writes
    })
}

/// the FOFC face-based flux splice for axis `dir`: choose, per interior face, the first-order flux
/// (`fo_*`, the redone HLLE/rusanov flux held in the live `fields.flux[dir]`) where either adjacent
/// cell is flagged for fallback, else the high-order flux (`ho_*`, saved in `flux_ho[dir]` before the
/// redo overwrote the live buffer). the finite-volume convention stores the axis-`dir` flux at cell
/// `c` on the low face of `c` (between `c - e_dir` and `c`), so the face is first-order iff
/// `flag[c] > 0 OR flag[c - e_dir] > 0`. the `fo_*` slot is read+write in place (the live flux
/// buffer), so after the splice every face carries a single flux value and the following godunov
/// telescopes conservatively across every fallback boundary. componentwise over the conserved flux
/// (den, `mom[k]`, nrg?); the flag is a plain 0/1 cell field with boundary-consistent ghosts.
pub fn fofc_splice_gv(ndim: usize, dir: usize, ncomp: usize, has_energy: bool) -> KernelProgram {
    trace_kernel(|cx| {
        let nd = ndim as u8;
        let d = dir as u8;
        let flag_c = cx.field("flag", CtCellCt::FofcFlag);
        let flag_lo = cx.field_shifted("flag", CtCellCt::FofcFlag, nd, d, -1);
        let face_fo = flag_c.cmp_gt(Gv::ZERO) | flag_lo.cmp_gt(Gv::ZERO);
        let mut writes = KernelWrites::new();
        let mut splice = |comp: &str| {
            let fo_name = format!("fo_{comp}");
            let fo = cx.field(&fo_name, &fo_name);
            let ho = cx.field(&format!("ho_{comp}"), &format!("ho_{comp}"));
            let chosen = Gv::select(face_fo, fo, ho);
            writes.push(KernelWrite::new(fo_name.clone(), fo_name, chosen.node()));
        };
        splice("den");
        for k in 0..ncomp {
            splice(&format!("mom_{k}"));
        }
        if has_energy {
            splice("nrg");
        }
        writes
    })
}

/// the FOFC face-based induction-flux splice for axis `dir`: the magnetic mirror of
/// `fofc_splice_gv`. per B-component `c` in `0..ncomp`, choose the first-order induction flux
/// (`fo_bflux_{c}`, the redone flux in the live `bflux[dir][c]`) on faces adjacent to a flagged cell,
/// else the high-order flux (`ho_bflux_{c}`, saved in `bflux_ho[dir][c]`). the axis-`dir` induction
/// flux shares the gas flux's face indexing (stored at cell `c` on the low face of `c`), so the face
/// is first-order iff `flag[c] > 0 OR flag[c - e_dir] > 0` — the identical mask to the gas splice.
/// `fo_bflux_{c}` is read+write in place; the spliced induction flux feeds the cell-B predictor (HO
/// off the fallback region, FO on it) and the Contact FO edge EMF.
pub fn fofc_bflux_splice_gv(ndim: usize, dir: usize, ncomp: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let nd = ndim as u8;
        let d = dir as u8;
        let flag_c = cx.field("flag", CtCellCt::FofcFlag);
        let flag_lo = cx.field_shifted("flag", CtCellCt::FofcFlag, nd, d, -1);
        let face_fo = flag_c.cmp_gt(Gv::ZERO) | flag_lo.cmp_gt(Gv::ZERO);
        let mut writes = KernelWrites::new();
        for c in 0..ncomp {
            let fo_name = format!("fo_bflux_{c}");
            let fo = cx.field(&fo_name, CtFaceCt::BFluxFirstOrder(PhysComp::new(c)));
            let ho = cx.field(
                &format!("ho_bflux_{c}"),
                CtFaceCt::BFluxHighOrder(PhysComp::new(c)),
            );
            let chosen = Gv::select(face_fo, fo, ho);
            writes.push(KernelWrite::new(
                fo_name,
                CtFaceCt::BFluxFirstOrder(PhysComp::new(c)),
                chosen.node(),
            ));
        }
        writes
    })
}
