// =============================================================================
// reflux.rs
//
// apply the mismatch in integrated fluxes to coarse cells.
//
// usage:
//   cargo check -p symbi-refinement
// =============================================================================

use super::{
    BcellFields, BfluxFields, ConsFieldsGeneric, Domain, EVENT_GAS, EVENT_OUT_OF_PLANE,
    FaceRole, Field, FluxRegister, KernelId, MemorySpace, PROBE_COMPONENT, Space, apply_unit,
    comps, dispatch_fields_each, form_unit, probe_axis, probe_cell, probe_fine, probe_line,
    probe_sync, OrderedNumeric, Scalar,
};

// =============================================================================
// the uniform-cartesian kernel path (cpu + gpu)
// =============================================================================

impl<const D: usize, const DOF: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric> FluxRegister<D, DOF, Mem, Sc> {
    /// zero all register faces via the fill kernel; the budget diagnostics go
    /// NaN (host-path only).
    pub fn zero_uniform(&self) {
        self.debug_coarse_den.set(f64::NAN);
        self.debug_fine_den.set(f64::NAN);
        self.pending.set([0; 6]);
        let name = KernelId::FieldFill { ndim: D as u8 }.name();
        for (face, dom) in self.faces.iter().chain(self.inboxes.iter()).zip(self.domains.iter().cycle()) {
            if let (Some(reg), Some(dom)) = (face, dom) {
                for field in comps(reg) {
                    dispatch_fields_each::<Sc, Mem, D>(name, dom, &[], &[field], &[], &[Sc::ZERO]);
                }
            }
        }
        for (fields, dom) in self.oop.iter().chain(self.oop_inboxes.iter()).zip(self.domains.iter().cycle()) {
            if let (Some(fields), Some(dom)) = (fields, dom) {
                for field in fields {
                    dispatch_fields_each::<Sc, Mem, D>(name, dom, &[], &[field], &[], &[Sc::ZERO]);
                }
            }
        }
    }

    /// `R -= F_coarse * A * w` with the constant cartesian face area
    /// `A = prod(dx[t != dir])`.
    pub fn accumulate_coarse_uniform(
        &self,
        flux: &[ConsFieldsGeneric<D, DOF, Mem, Sc>; D],
        dx: &[f64; D],
        dir: usize,
        w: f64,
    ) {
        let area: f64 = (0..D).filter(|&t| t != dir).map(|t| dx[t]).product();
        let name = KernelId::FieldAxpyShift { ndim: D as u8 }.name();
        let ints = [0i32; 3];
        let scalars = [Sc::from_f64(-area * w)];
        for side in 0..2usize {
            let idx = 2 * dir + side;
            if self.roles[idx] == FaceRole::Contributing {
                continue;
            }
            if let (Some(reg), Some(dom)) = (&self.faces[idx], &self.domains[idx]) {
                for (comp, (rf, ff)) in comps(reg).into_iter().zip(comps(&flux[dir])).enumerate() {
                    let probe = probe_axis() == Some(dir) && side == 0 && comp == PROBE_COMPONENT;
                    let c = probe_cell(dom);
                    if probe {
                        probe_sync::<Mem>();
                    }
                    let (before, operand) = if probe { (*rf.at(c), *ff.at(c)) } else { (Sc::ZERO, Sc::ZERO) };
                    dispatch_fields_each::<Sc, Mem, D>(
                        name,
                        dom,
                        &[ff],
                        &[rf],
                        &ints[..D],
                        &scalars,
                    );
                    if probe {
                        probe_sync::<Mem>();
                        probe_line("coarse", self.roles[idx], &c, &[("register", before), ("flux", operand), ("scale", scalars[0]), ("after", *rf.at(c))]);
                    }
                }
            }
        }
    }

    /// `R += (A_fine * w) * U` with U the unscaled sum over the `ratio^(D-1)` fine faces per
    /// coarse face (the child-sum kernel; absolute indices): applied on a local face, held with
    /// its coefficient on a contributing face for the receiving face across the cut.
    pub fn accumulate_fine_uniform(
        &self,
        fine_flux: &[ConsFieldsGeneric<D, DOF, Mem, Sc>; D],
        fine_dx: &[f64; D],
        dir: usize,
        w: f64,
    ) {
        let area: f64 = (0..D).filter(|&t| t != dir).map(|t| fine_dx[t]).product();
        for side in 0..2usize {
            let idx = 2 * dir + side;
            if self.roles[idx] == FaceRole::Receiving {
                continue;
            }
            if let (Some(reg), Some(dom)) = (&self.faces[idx], &self.domains[idx]) {
                let pairs: Vec<_> = comps(reg).into_iter().zip(comps(&fine_flux[dir])).collect();
                self.accumulate_event(idx, EVENT_GAS, Sc::from_f64(area * w), dom, dir, &pairs, 0);
            }
        }
    }

    /// one fine accumulation event on register face `idx` over `(register field, fine field)`
    /// pairs, the unit slots from `first_slot`: each pair's unscaled sum S of the coincident
    /// fine faces forms a unit U = S, and the face takes `R + coefficient * U`. a local face
    /// applies its unit at once; a contributing face holds it, with the coefficient, for the
    /// receiving face across the cut, which applies it with the same operation and operands
    #[allow(clippy::too_many_arguments)]
    fn accumulate_event(
        &self,
        idx: usize,
        bit: u8,
        coefficient: Sc,
        dom: &Domain<D>,
        dir: usize,
        pairs: &[(&Field<Sc, D, Mem>, &Field<Sc, D, Mem>)],
        first_slot: usize,
    ) {
        let kernel = KernelId::RefineAccFace { axis: dir as u8, ndim: D as u8 }.name();
        let contributing = self.roles[idx] == FaceRole::Contributing;
        if contributing {
            self.record_event(idx, bit, coefficient, dom);
        }
        let probed = probe_axis() == Some(dir) && idx % 2 == 0 && bit == EVENT_GAS;
        for (k, (rf, ff)) in pairs.iter().enumerate() {
            let probe = probed && k == PROBE_COMPONENT;
            let c = probe_cell(dom);
            if probe {
                probe_sync::<Mem>();
            }
            let before = if probe { *rf.at(c) } else { Sc::ZERO };
            let fine = if probe { probe_fine(ff, c, dir) } else { Vec::new() };
            if contributing {
                // the unit is the contributing face itself
                form_unit::<D, Mem, Sc>(kernel, dom, ff, rf);
            } else {
                let unit = self.local_unit(idx, first_slot + k, dom);
                form_unit::<D, Mem, Sc>(kernel, dom, ff, unit);
                apply_unit::<D, Mem, Sc>(dom, unit, rf, coefficient);
            }
            if probe {
                probe_sync::<Mem>();
                let scale = if contributing { Sc::ONE } else { coefficient };
                let mut values: Vec<(&str, Sc)> = vec![("register", before), ("scale", scale)];
                let names = ["fine0", "fine1", "fine2", "fine3"];
                values.extend(names.iter().copied().zip(fine.iter().copied()));
                values.push(("after", *rf.at(c)));
                probe_line("fine", self.roles[idx], &c, &values);
            }
        }
    }

    /// slot `slot` of local face `idx`'s unit, allocated over the face's slab at first use
    fn local_unit(&self, idx: usize, slot: usize, dom: &Domain<D>) -> &Field<Sc, D, Mem> {
        let slots = self.local_units[idx].get_or_init(|| {
            (0..self.all_comps(idx).len()).map(|_| Field::zeros(dom).expect("a local register unit")).collect()
        });
        &slots[slot]
    }

    /// apply the correction to the coarse cells abutting the interface with
    /// the constant cartesian volume: lo faces correct the cell below
    /// (`u -= R/V`, the register read at `c + e_ax`), hi faces the cell at the
    /// face (`u += R/V`, read at `c`).
    pub fn apply_uniform(&self, cons: &ConsFieldsGeneric<D, DOF, Mem, Sc>, dx: &[f64; D]) {
        let inv_vol = 1.0 / dx.iter().product::<f64>();
        let name = KernelId::FieldAxpyShift { ndim: D as u8 }.name();
        for ax in 0..D {
            for side in 0..2usize {
                let idx = 2 * ax + side;
                if self.roles[idx] == FaceRole::Contributing {
                    continue;
                }
                if let (Some(reg), Some(dom)) = (&self.faces[idx], &self.domains[idx]) {
                    let (cell_dom, arg, sign) = if side == 0 {
                        // corrected cells sit one below the face plane.
                        let spaces: [Space; D] = std::array::from_fn(|aa| {
                            let s = &dom.spaces[aa];
                            let shift = if aa == ax { 1 } else { 0 };
                            Space {
                                name: s.name,
                                lo: s.lo - shift,
                                hi: s.hi - shift,
                            }
                        });
                        let mut ints = [0i32; 3];
                        ints[ax] = 1;
                        (Domain::new(spaces), ints, -1.0)
                    } else {
                        (dom.clone(), [0i32; 3], 1.0)
                    };
                    let scalars = [Sc::from_f64(sign * inv_vol)];
                    for (comp, (rf, uf)) in comps(reg).into_iter().zip(comps(cons)).enumerate() {
                        let probe = probe_axis() == Some(ax) && side == 0 && comp == PROBE_COMPONENT;
                        let c = probe_cell(dom);
                        let cell: [isize; D] = std::array::from_fn(|aa| c[aa] - isize::from(aa == ax));
                        if probe {
                            probe_sync::<Mem>();
                        }
                        let (before, register) = if probe { (*uf.at(cell), *rf.at(c)) } else { (Sc::ZERO, Sc::ZERO) };
                        dispatch_fields_each::<Sc, Mem, D>(
                            name,
                            &cell_dom,
                            &[rf],
                            &[uf],
                            &arg[..D],
                            &scalars,
                        );
                        if probe {
                            probe_sync::<Mem>();
                            probe_line("apply", self.roles[idx], &cell, &[("cell", before), ("register", register), ("scale", scalars[0]), ("after", *uf.at(cell))]);
                        }
                    }
                }
            }
        }
    }
}

impl<const D: usize, const DOF: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric> FluxRegister<D, DOF, Mem, Sc> {
    /// `R -= F_coarse * A * w` for the out-of-plane magnetic components' induction fluxes
    /// through the register faces normal to `dir`, constant cartesian face area.
    pub fn accumulate_coarse_uniform_oop(
        &self,
        bflux: &[BfluxFields<D, DOF, Mem, Sc>; D],
        dx: &[f64; D],
        dir: usize,
        w: f64,
    ) {
        let area: f64 = (0..D).filter(|&t| t != dir).map(|t| dx[t]).product();
        let name = KernelId::FieldAxpyShift { ndim: D as u8 }.name();
        let ints = [0i32; 3];
        let scalars = [Sc::from_f64(-area * w)];
        for side in 0..2usize {
            let idx = 2 * dir + side;
            if self.roles[idx] == FaceRole::Contributing {
                continue;
            }
            if let (Some(reg), Some(dom)) = (&self.oop[idx], &self.domains[idx]) {
                for (k, rf) in reg.iter().enumerate() {
                    dispatch_fields_each::<Sc, Mem, D>(name, dom, &[&bflux[dir].f[D + k]], &[rf], &ints[..D], &scalars);
                }
            }
        }
    }

    /// `R += (A_fine * w) * U` for the out-of-plane magnetic components, U the unscaled sum over
    /// the fine faces covering each coarse register face, as `accumulate_fine_uniform` forms
    /// and applies or holds it.
    pub fn accumulate_fine_uniform_oop(
        &self,
        fine_bflux: &[BfluxFields<D, DOF, Mem, Sc>; D],
        fine_dx: &[f64; D],
        dir: usize,
        w: f64,
    ) {
        let area: f64 = (0..D).filter(|&t| t != dir).map(|t| fine_dx[t]).product();
        for side in 0..2usize {
            let idx = 2 * dir + side;
            if self.roles[idx] == FaceRole::Receiving {
                continue;
            }
            if let (Some(reg), Some(dom), Some(gas)) = (&self.oop[idx], &self.domains[idx], &self.faces[idx]) {
                let pairs: Vec<_> = reg.iter().enumerate().map(|(k, rf)| (rf, &fine_bflux[dir].f[D + k])).collect();
                self.accumulate_event(idx, EVENT_OUT_OF_PLANE, Sc::from_f64(area * w), dom, dir, &pairs, comps(gas).len());
            }
        }
    }

    /// apply the out-of-plane magnetic corrections to the coarse cell field abutting the
    /// interface, the constant cartesian volume: lo faces correct the cell below, hi faces the
    /// cell at the face, as `apply_uniform` does for the gas.
    pub fn apply_uniform_oop(&self, bcell: &BcellFields<D, DOF, Mem, Sc>, dx: &[f64; D]) {
        let inv_vol = 1.0 / dx.iter().product::<f64>();
        let name = KernelId::FieldAxpyShift { ndim: D as u8 }.name();
        for ax in 0..D {
            for side in 0..2usize {
                let idx = 2 * ax + side;
                if self.roles[idx] == FaceRole::Contributing {
                    continue;
                }
                if let (Some(reg), Some(dom)) = (&self.oop[idx], &self.domains[idx]) {
                    let (cell_dom, arg, sign) = if side == 0 {
                        let spaces: [Space; D] = std::array::from_fn(|aa| {
                            let s = &dom.spaces[aa];
                            let shift = if aa == ax { 1 } else { 0 };
                            Space {
                                name: s.name,
                                lo: s.lo - shift,
                                hi: s.hi - shift,
                            }
                        });
                        let mut ints = [0i32; 3];
                        ints[ax] = 1;
                        (Domain::new(spaces), ints, -1.0)
                    } else {
                        (dom.clone(), [0i32; 3], 1.0)
                    };
                    let scalars = [Sc::from_f64(sign * inv_vol)];
                    for (k, rf) in reg.iter().enumerate() {
                        dispatch_fields_each::<Sc, Mem, D>(name, &cell_dom, &[rf], &[&bcell.b[D + k]], &arg[..D], &scalars);
                    }
                }
            }
        }
    }
}
