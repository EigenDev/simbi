// =============================================================================
// flux_register.rs
//
// flux correction (refluxing) for fixed mesh refinement.
// single-coverage cap: one register per coarse-fine level-pair, sized to
// the level's single refined box (`coverage`) — there is no per-patch register
// fan-out, because a level refines exactly one box. accumulates the
// mismatch between coarse- and fine-level face fluxes at coarse-fine
// boundaries, then applies a conservative correction to the coarse state:
//   accumulate_coarse:  R -= F_coarse * A_coarse * w
//   accumulate_fine:    U = sum(F_fine), then R += (A_fine * w) * U
//   apply:              U[cell] += sign * R / V[cell]
//     sign = -1 on lo faces (the face is the corrected cell's right face),
//     sign = +1 on hi faces (the corrected cell's left face).
// per ssp stage the weight is `w = dt * ac_i * prod_{k>i} ac_k` (the stage's
// effective flux weight after the convex recombination) so the per-step
// weights sum to dt for every scheme.
//
// levels share absolute index space: the fine faces covering coarse face
// `coord` start at `ratio * coord` — no coverage offset. component-wise over
// den / mom[0..DOF] / optional nrg / optional chi (energy-optional regimes skip
// nrg; runs without a passive scalar skip chi).
//
// every fine accumulation is one event: a unit U holds the unscaled sum of the
// fine faces coincident with each register face cell (formed from -0.0, so it
// is the sum exactly), and the register takes R + coefficient * U with the
// coefficient A_fine * w. a register face has one of three roles. a local face
// holds both the fine faces and the coarse cell it corrects on this tile; it
// forms each unit and applies it at once. a contributing face lies on a patch
// face that coincides with a decomposition cut: the fine faces are here and the
// corrected coarse cell is on the neighbor tile, so the face holds one stage's
// unit and its coefficient, which the driver sends to the neighbor before the
// face is reset; the coarse flux and the application belong to the neighbor. a
// receiving face is that neighbor's side: it accumulates the coarse flux at its
// own stages, applies each landed unit with the coefficient that came with it,
// in stage order, and is applied to the corrected cell. local and received units
// take the same operation on the same operands, so the register agrees bit for
// bit with a single grid's on every backend, fused multiply-add included. a
// unit carries one gas event and one out-of-plane event at most; a second is
// refused rather than combined.
//
// two execution paths: uniform-cartesian geometry runs substrate kernels
// (field_fill / field_axpy_shift / refine_acc_face — cpu and gpu through the
// kernel dispatch; the face area and cell volume are constant scales), while
// curvilinear geometry keeps the per-coordinate host loops (cpu-only until
// the register kernels learn in-kernel geometry). the budget diagnostics
// (debug_*_den) are maintained by the host path only; the uniform path
// poisons them with NaN so a stale read is loud.
//
// usage:
//  let reg = FluxRegister::new(&coverage, &coarse_interior, has_energy, has_dye)?;
//  reg.zero();
//  reg.accumulate_coarse(&flux, &geo, dir, w);
//  reg.accumulate_fine(&fine_flux, &fine_geo, dir, w, ratio);
//  reg.apply(&cons, &geo);
// =============================================================================

mod reflux;
#[cfg(test)]
mod precision;

use symbi_algebra::{Domain, OrderedNumeric, Space};
use symbi_hydro::Scalar;

use symbi_geometry::{BlockGeometry, Metric};

use symbi_grid::Field;

use symbi_xpu::MemorySpace;

use symbi_ir::KernelId;

use symbi_sim::state::{BcellFields, BfluxFields, ConsFieldsGeneric, axis_name};

use symbi_substrate::regimes::substrate_kernels::dispatch_fields_each;

/// the part a register face plays on this tile
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaceRole {
    /// the fine faces and the corrected coarse cell are both on this tile
    Local,
    /// the fine faces are here, the corrected cell on the neighbor across a cut: the face
    /// holds one stage's fine unit for the driver to send
    Contributing,
    /// the corrected cell is here, the fine faces on the neighbor across a cut: the face
    /// takes the coarse flux here and the fine units from its inbox
    Receiving,
}

/// per coarse-fine interface accumulator. faces[2*ax + side] is the register
/// for the coverage boundary slab on that side; None where the coverage
/// touches the coarse interior boundary and no register crosses the cut there.
pub struct FluxRegister<const D: usize, const DOF: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric = f64> {
    faces: [Option<ConsFieldsGeneric<D, DOF, Mem, Sc>>; 6],
    domains: [Option<Domain<D>>; 6],
    roles: [FaceRole; 6],
    /// the landing slab of a receiving face: the neighbor's unit arrives here and is folded
    /// into the face
    inboxes: [Option<ConsFieldsGeneric<D, DOF, Mem, Sc>>; 6],
    /// the landing slabs of a receiving face's out-of-plane components
    oop_inboxes: [Option<Vec<Field<Sc, D, Mem>>>; 6],
    /// the out-of-plane magnetic components of a partially gridded chart (the cell-centered
    /// B_z of a 2.5D grid), conserved by their induction-flux divergence and refluxed like the
    /// gas: one register face field per component, `DOF - D` of them, magnetized runs only.
    oop: [Option<Vec<Field<Sc, D, Mem>>>; 6],
    /// the coefficient of a transported face's unit: on a contributing face the sender's
    /// `area * w`, sent with the unscaled fine-flux sums; on a receiving face the coefficient
    /// that landed, which the fold applies as `R + coefficient * S`, the operation the local
    /// accumulation performs with the same operands
    coefficients: [Option<Field<Sc, D, Mem>>; 6],
    /// the accumulation events a contributing face's unit holds since it was last sent: bit 0
    /// the gas sums, bit 1 the out-of-plane sums. a unit carries at most one event of each, so
    /// the receiver's fold sees the operands the local accumulation sees
    pending: std::cell::Cell<[u8; 6]>,
    /// a local face's unit: each fine accumulation forms its unscaled sums here and applies
    /// them as `R + coefficient * U`, the operation a receiving face applies to a landed unit
    local_units: [std::cell::OnceCell<Vec<Field<Sc, D, Mem>>>; 6],
    /// sign-weighted running den totals of the coarse / fine accumulations
    /// (conservation-budget diagnostics: the pure-coarse outside-mass change
    /// must equal -debug_coarse_den, the fine interior change -debug_fine_den).
    pub debug_coarse_den: std::cell::Cell<f64>,
    pub debug_fine_den: std::cell::Cell<f64>,
}

/// the axis whose low register face SIMBI_REFLUX_PROBE names: every register operation on the
/// first cell of that face prints its x-momentum operands and result, as bit patterns, once the
/// devices have completed. unset, nothing is read or printed
fn probe_axis() -> Option<usize> {
    static AXIS: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *AXIS.get_or_init(|| std::env::var("SIMBI_REFLUX_PROBE").ok().and_then(|v| v.trim().parse().ok()))
}

/// the x-momentum's position in a face's component list
const PROBE_COMPONENT: usize = 1;

fn probe_cell<const D: usize>(dom: &Domain<D>) -> [isize; D] {
    std::array::from_fn(|ax| dom.spaces[ax].lo)
}

/// wait for every kernel on the current device, so a host read of a register field that follows
/// sees what those kernels wrote
fn sync_current<Mem: MemorySpace>() {
    #[cfg(feature = "gpu")]
    if Mem::IS_DEVICE_ACCESSIBLE {
        symbi_xpu::ctx_sync();
    }
}

fn probe_sync<Mem: MemorySpace>() {
    sync_current::<Mem>();
}

fn probe_line<Sc: Scalar>(op: &str, role: FaceRole, cell: &[isize], values: &[(&str, Sc)]) {
    use std::io::Write;
    let fields: Vec<String> = values.iter().map(|(k, v)| format!("{k}={:016x}", v.to_f64().to_bits())).collect();
    let line = format!(
        "SIMBI reflux probe: pid={} op={op} role={role:?} cell={cell:?} {}\n",
        std::process::id(),
        fields.join(" ")
    );
    let _ = std::io::stderr().write_all(line.as_bytes());
}

/// a fine accumulation event of the gas sums, and of the out-of-plane sums
const EVENT_GAS: u8 = 1;

const EVENT_OUT_OF_PLANE: u8 = 2;

/// form unit `U = S`, the unscaled sum of the fine faces coincident with each register face
/// cell, in the accumulation kernel's summation order: the unit starts at -0.0, the additive
/// identity of every value including a signed zero, and takes `-0.0 + 1.0 * S`, which is S
fn form_unit<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(kernel: &str, dom: &Domain<D>, fine: &Field<Sc, D, Mem>, unit: &Field<Sc, D, Mem>) {
    let fill = KernelId::FieldFill { ndim: D as u8 }.name();
    dispatch_fields_each::<Sc, Mem, D>(fill, dom, &[], &[unit], &[], &[-Sc::ZERO]);
    dispatch_fields_each::<Sc, Mem, D>(kernel, dom, &[fine], &[unit], &[], &[Sc::ONE]);
}

/// apply unit U to register R as `R + coefficient * U`: one operation for a local face's own
/// unit and a receiving face's landed one, so both see the same operation and operands
fn apply_unit<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(dom: &Domain<D>, unit: &Field<Sc, D, Mem>, register: &Field<Sc, D, Mem>, coefficient: Sc) {
    let axpy = KernelId::FieldAxpyShift { ndim: D as u8 }.name();
    dispatch_fields_each::<Sc, Mem, D>(axpy, dom, &[unit], &[register], &[0i32; 3][..D], &[coefficient]);
}

/// the fine faces of register face cell `c` normal to `dir`, in the accumulation kernel's
/// summation order: the transverse offsets counted with the lowest transverse axis fastest
fn probe_fine<const D: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(fine: &Field<Sc, D, Mem>, c: [isize; D], dir: usize) -> Vec<Sc> {
    let transverse: Vec<usize> = (0..D).filter(|&t| t != dir).collect();
    (0..1usize << transverse.len())
        .map(|bits| {
            let at: [isize; D] = std::array::from_fn(|ax| {
                let off = transverse.iter().position(|&t| t == ax).map_or(0, |k| ((bits >> k) & 1) as isize);
                2 * c[ax] + off
            });
            *fine.at(at)
        })
        .collect()
}

/// the conserved components of `c` as a flat field list: den, mom[0..DOF],
/// then nrg when present. pairs of lists zip positionally — both sides of
/// every register operation carry the same component order.
fn comps<const D: usize, const DOF: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(
    c: &ConsFieldsGeneric<D, DOF, Mem, Sc>,
) -> Vec<&Field<Sc, D, Mem>> {
    let mut v: Vec<&Field<Sc, D, Mem>> = Vec::with_capacity(DOF + 2);
    v.push(&c.den);
    for dd in 0..DOF {
        v.push(&c.mom[dd]);
    }
    if let Some(nrg) = c.nrg_field() {
        v.push(nrg);
    }
    // the dye rides last so the positional zip stays stable for runs without one. the conserved
    // dye is refluxed exactly like mass: its interface flux is a stored quantity, so the
    // fine-summed minus coarse mismatch corrects the covered coarse cells the same way.
    if let Some(chi) = c.chi_field() {
        v.push(chi);
    }
    v
}

impl<const D: usize, const DOF: usize, Mem: MemorySpace, Sc: Scalar + OrderedNumeric> FluxRegister<D, DOF, Mem, Sc> {
    /// allocate register faces at the boundary of `coverage` (absolute coarse
    /// indices) within `coarse_interior`; skip faces flush with the coarse
    /// interior boundary.
    /// `has_energy` must match the registered sim's `cons.has_energy()`, and `has_dye` its
    /// `cons.chi_field().is_some()` — the register's per-face cons carries the same component set
    /// (den / mom / optional nrg / optional chi) so the positional reflux zip (`comps`) stays
    /// aligned. iso (no nrg) passes `false`; a run without a passive scalar passes `false` for the
    /// dye.
    pub fn new(
        coverage: &Domain<D>,
        coarse_interior: &Domain<D>,
        has_energy: bool,
        has_dye: bool,
        n_oop: usize,
    ) -> symbi_xpu::Result<Self> {
        let mut faces: [Option<ConsFieldsGeneric<D, DOF, Mem, Sc>>; 6] = std::array::from_fn(|_| None);
        let mut domains: [Option<Domain<D>>; 6] = std::array::from_fn(|_| None);
        let mut oop: [Option<Vec<Field<Sc, D, Mem>>>; 6] = std::array::from_fn(|_| None);

        for ax in 0..D {
            for side in 0..2usize {
                if side == 0 && coverage.spaces[ax].lo == coarse_interior.spaces[ax].lo {
                    continue;
                }
                if side == 1 && coverage.spaces[ax].hi == coarse_interior.spaces[ax].hi {
                    continue;
                }
                let face_pos = if side == 0 {
                    coverage.spaces[ax].lo
                } else {
                    coverage.spaces[ax].hi
                };
                let face_domain = Domain::new(std::array::from_fn(|aa| {
                    if aa == ax {
                        Space {
                            name: axis_name(aa),
                            lo: face_pos,
                            hi: face_pos + 1,
                        }
                    } else {
                        Space {
                            name: axis_name(aa),
                            lo: coverage.spaces[aa].lo,
                            hi: coverage.spaces[aa].hi,
                        }
                    }
                }));
                let mut face = ConsFieldsGeneric::zeros_with_energy(&face_domain, has_energy)?;
                if has_dye {
                    face.alloc_chi(&face_domain)?;
                }
                faces[2 * ax + side] = Some(face);
                if n_oop > 0 {
                    let mut v = Vec::with_capacity(n_oop);
                    for _ in 0..n_oop {
                        v.push(Field::zeros(&face_domain)?);
                    }
                    oop[2 * ax + side] = Some(v);
                }
                domains[2 * ax + side] = Some(face_domain);
            }
        }
        Ok(FluxRegister {
            faces,
            domains,
            roles: [FaceRole::Local; 6],
            inboxes: std::array::from_fn(|_| None),
            oop_inboxes: std::array::from_fn(|_| None),
            oop,
            coefficients: std::array::from_fn(|_| None),
            pending: std::cell::Cell::new([0; 6]),
            local_units: std::array::from_fn(|_| std::cell::OnceCell::new()),
            debug_coarse_den: std::cell::Cell::new(0.0),
            debug_fine_den: std::cell::Cell::new(0.0),
        })
    }

    /// the face slab of `coverage` on `(ax, side)`, in the coverage's index space
    fn face_domain(coverage: &Domain<D>, ax: usize, side: usize) -> Domain<D> {
        let face_pos = if side == 0 { coverage.spaces[ax].lo } else { coverage.spaces[ax].hi };
        Domain::new(std::array::from_fn(|aa| {
            if aa == ax {
                Space { name: axis_name(aa), lo: face_pos, hi: face_pos + 1 }
            } else {
                Space { name: axis_name(aa), lo: coverage.spaces[aa].lo, hi: coverage.spaces[aa].hi }
            }
        }))
    }

    fn alloc_face(
        domain: &Domain<D>,
        has_energy: bool,
        has_dye: bool,
    ) -> symbi_xpu::Result<ConsFieldsGeneric<D, DOF, Mem, Sc>> {
        let mut face = ConsFieldsGeneric::zeros_with_energy(domain, has_energy)?;
        if has_dye {
            face.alloc_chi(domain)?;
        }
        Ok(face)
    }

    /// add contributing faces on the coverage sides named by `faces[ax][side]`: patch
    /// faces flush with this tile's interior boundary that are the patch's real faces,
    /// whose corrected coarse cell lies on the neighbor across the cut
    pub fn with_contributing_faces(
        mut self,
        coverage: &Domain<D>,
        faces: [[bool; 2]; D],
        has_energy: bool,
        has_dye: bool,
        n_oop: usize,
    ) -> symbi_xpu::Result<Self> {
        for ax in 0..D {
            for side in 0..2 {
                if !faces[ax][side] {
                    continue;
                }
                let idx = 2 * ax + side;
                assert!(self.faces[idx].is_none(), "a contributing face replaces no local face");
                let domain = Self::face_domain(coverage, ax, side);
                self.faces[idx] = Some(Self::alloc_face(&domain, has_energy, has_dye)?);
                self.oop[idx] = Self::alloc_oop(&domain, n_oop)?;
                self.coefficients[idx] = Some(Field::zeros(&domain)?);
                self.domains[idx] = Some(domain);
                self.roles[idx] = FaceRole::Contributing;
            }
        }
        Ok(self)
    }

    fn alloc_oop(domain: &Domain<D>, n_oop: usize) -> symbi_xpu::Result<Option<Vec<Field<Sc, D, Mem>>>> {
        if n_oop == 0 {
            return Ok(None);
        }
        let mut v = Vec::with_capacity(n_oop);
        for _ in 0..n_oop {
            v.push(Field::zeros(domain)?);
        }
        Ok(Some(v))
    }

    /// a register of receiving faces alone, for a tile whose interior holds the coarse
    /// cells corrected by a neighbor's fine faces: `slabs` names each face by `(ax, side)`
    /// of the patch it bounds and the slab domain in this tile's index space (the cell at
    /// the face for a hi face, the cell above the corrected one for a lo face, as a local
    /// register's slab lies)
    pub fn receiving(
        slabs: &[(usize, usize, Domain<D>)],
        has_energy: bool,
        has_dye: bool,
        n_oop: usize,
    ) -> symbi_xpu::Result<Self> {
        let mut faces: [Option<ConsFieldsGeneric<D, DOF, Mem, Sc>>; 6] = std::array::from_fn(|_| None);
        let mut inboxes: [Option<ConsFieldsGeneric<D, DOF, Mem, Sc>>; 6] = std::array::from_fn(|_| None);
        let mut oop: [Option<Vec<Field<Sc, D, Mem>>>; 6] = std::array::from_fn(|_| None);
        let mut oop_inboxes: [Option<Vec<Field<Sc, D, Mem>>>; 6] = std::array::from_fn(|_| None);
        let mut domains: [Option<Domain<D>>; 6] = std::array::from_fn(|_| None);
        let mut coefficients: [Option<Field<Sc, D, Mem>>; 6] = std::array::from_fn(|_| None);
        let mut roles = [FaceRole::Local; 6];
        for (ax, side, domain) in slabs {
            let idx = 2 * ax + side;
            assert!(faces[idx].is_none(), "one receiving face per side");
            coefficients[idx] = Some(Field::zeros(domain)?);
            faces[idx] = Some(Self::alloc_face(domain, has_energy, has_dye)?);
            inboxes[idx] = Some(Self::alloc_face(domain, has_energy, has_dye)?);
            oop[idx] = Self::alloc_oop(domain, n_oop)?;
            oop_inboxes[idx] = Self::alloc_oop(domain, n_oop)?;
            domains[idx] = Some(domain.clone());
            roles[idx] = FaceRole::Receiving;
        }
        Ok(FluxRegister {
            faces,
            domains,
            roles,
            inboxes,
            oop_inboxes,
            oop,
            coefficients,
            pending: std::cell::Cell::new([0; 6]),
            local_units: std::array::from_fn(|_| std::cell::OnceCell::new()),
            debug_coarse_den: std::cell::Cell::new(f64::NAN),
            debug_fine_den: std::cell::Cell::new(f64::NAN),
        })
    }

    /// `receiving` over the faces `faces[ax][side]` of `coverage`, the patch box in this tile's
    /// index space, lying beyond its interior
    pub fn receiving_on(
        coverage: &Domain<D>,
        faces: [[bool; 2]; D],
        has_energy: bool,
        has_dye: bool,
        n_oop: usize,
    ) -> symbi_xpu::Result<Self> {
        let mut slabs = Vec::new();
        for ax in 0..D {
            for side in 0..2 {
                if faces[ax][side] {
                    slabs.push((ax, side, Self::face_domain(coverage, ax, side)));
                }
            }
        }
        Self::receiving(&slabs, has_energy, has_dye, n_oop)
    }

    /// the register fields of face `idx`: the gas components, then the out-of-plane ones
    fn all_comps(&self, idx: usize) -> Vec<&Field<Sc, D, Mem>> {
        let mut v = comps(self.faces[idx].as_ref().unwrap());
        if let Some(oop) = self.oop[idx].as_ref() {
            v.extend(oop.iter());
        }
        v
    }

    /// the inbox fields of receiving face `idx`, ordered like `all_comps`
    fn all_inbox(&self, idx: usize) -> Vec<&Field<Sc, D, Mem>> {
        let mut v = comps(self.inboxes[idx].as_ref().unwrap());
        if let Some(oop) = self.oop_inboxes[idx].as_ref() {
            v.extend(oop.iter());
        }
        v
    }

    /// the fields a transported face moves: a contributing face's unscaled sums and its
    /// coefficient, a receiving face's inbox and the coefficient that lands with it
    fn transported(&self, idx: usize) -> Vec<&Field<Sc, D, Mem>> {
        let mut v = match self.roles[idx] {
            FaceRole::Contributing => self.all_comps(idx),
            FaceRole::Receiving => self.all_inbox(idx),
            FaceRole::Local => return Vec::new(),
        };
        v.push(self.coefficients[idx].as_ref().expect("a transported face carries a coefficient"));
        v
    }

    /// clear the inboxes without folding them: a rejected attempt's landed units are discarded
    pub fn clear_inboxes(&self) {
        let fill = KernelId::FieldFill { ndim: D as u8 }.name();
        for (_, inbox, dom) in self.inboxes() {
            for field in inbox {
                dispatch_fields_each::<Sc, Mem, D>(fill, dom, &[], &[field], &[], &[Sc::ZERO]);
            }
        }
    }

    /// the contributing faces: `(2 * ax + side, components in register order, slab domain)`,
    /// the out-of-plane components after the gas ones, the coefficient last
    pub fn contributing(&self) -> Vec<(usize, Vec<&Field<Sc, D, Mem>>, &Domain<D>)> {
        (0..2 * D)
            .filter(|&idx| self.roles[idx] == FaceRole::Contributing)
            .map(|idx| (idx, self.transported(idx), self.domains[idx].as_ref().unwrap()))
            .collect()
    }

    /// the inboxes of the receiving faces, keyed and ordered like `contributing`
    pub fn inboxes(&self) -> Vec<(usize, Vec<&Field<Sc, D, Mem>>, &Domain<D>)> {
        (0..2 * D)
            .filter(|&idx| self.roles[idx] == FaceRole::Receiving)
            .map(|idx| (idx, self.transported(idx), self.domains[idx].as_ref().unwrap()))
            .collect()
    }

    pub fn has_contributing(&self) -> bool {
        self.roles.iter().any(|r| *r == FaceRole::Contributing)
    }

    pub fn has_receiving(&self) -> bool {
        self.roles.iter().any(|r| *r == FaceRole::Receiving)
    }

    /// reset the contributing faces after their units left, so the next stage's unit holds that
    /// stage's events alone. a unit starts at -0.0, the additive identity for every value
    /// including a signed zero, so the unscaled accumulation `-0.0 + 1.0 * S` is S exactly
    pub fn zero_contributions(&self) {
        let name = KernelId::FieldFill { ndim: D as u8 }.name();
        for (idx, fields, dom) in self.contributing() {
            let _ = idx;
            for field in fields {
                dispatch_fields_each::<Sc, Mem, D>(name, dom, &[], &[field], &[], &[-Sc::ZERO]);
            }
        }
        self.pending.set([0; 6]);
    }

    /// record accumulation event `bit` (1 the gas sums, 2 the out-of-plane sums) on contributing
    /// face `idx` and write its coefficient beside the unit. a second event of one kind before the unit is sent
    /// would combine two operands the receiver cannot separate, and a coefficient that differs
    /// from the unit's would leave one fold coefficient for two scales: both are refused
    fn record_event(&self, idx: usize, bit: u8, coefficient: Sc, dom: &Domain<D>) {
        let mut pending = self.pending.get();
        assert!(
            pending[idx] & bit == 0,
            "a second accumulation into the transported unit of register face {idx} before it was sent"
        );
        let field = self.coefficients[idx].as_ref().expect("a contributing face carries a coefficient");
        if pending[idx] != 0 {
            sync_current::<Mem>();
            let held = *field.at(std::array::from_fn(|ax| dom.spaces[ax].lo));
            assert_eq!(held.to_f64().to_bits(), coefficient.to_f64().to_bits(), "register face {idx}: two coefficients in one transported unit");
        }
        let fill = KernelId::FieldFill { ndim: D as u8 }.name();
        dispatch_fields_each::<Sc, Mem, D>(fill, dom, &[], &[field], &[], &[coefficient]);
        pending[idx] |= bit;
        self.pending.set(pending);
    }

    /// fold every landed unit into its receiving face, `R + coefficient * S` with the
    /// coefficient that landed with the unscaled sums S: the operation, and the operands, of
    /// the local accumulation. then clear the inbox
    pub fn fold_inboxes(&self) {
        let fill = KernelId::FieldFill { ndim: D as u8 }.name();
        for (idx, inbox, dom) in self.inboxes() {
            let face = self.all_comps(idx);
            let probed = probe_axis() == Some(idx / 2) && idx % 2 == 0;
            // every cell of the face holds the one coefficient its unit was accumulated with
            sync_current::<Mem>();
            let coefficient = *inbox.last().expect("a receiving face lands a coefficient").at(probe_cell(dom));
            for (comp, (rf, uf)) in face.into_iter().zip(&inbox).enumerate() {
                let probe = probed && comp == PROBE_COMPONENT;
                let c = probe_cell(dom);
                if probe {
                    probe_sync::<Mem>();
                }
                let (before, unit) = if probe { (*rf.at(c), *uf.at(c)) } else { (Sc::ZERO, Sc::ZERO) };
                apply_unit::<D, Mem, Sc>(dom, uf, rf, coefficient);
                if probe {
                    probe_sync::<Mem>();
                    probe_line("fold", self.roles[idx], &c, &[("register", before), ("unit", unit), ("scale", coefficient), ("after", *rf.at(c))]);
                }
            }
            for uf in inbox {
                dispatch_fields_each::<Sc, Mem, D>(fill, dom, &[], &[uf], &[], &[Sc::ZERO]);
            }
        }
    }

    /// the component count of a face: den, the momenta, energy and dye when present, then
    /// the out-of-plane magnetic components
    pub fn n_components(&self) -> usize {
        (0..2 * D).find(|&idx| self.faces[idx].is_some()).map(|idx| self.all_comps(idx).len()).unwrap_or(0)
    }

    /// the slabs the contributions plan moves, in `(2 * ax + side) * n_slot + slot` order with
    /// `n_slot = n_components() + 1`: a contributing face's components and its coefficient, a
    /// receiving face's inbox and the landed coefficient, `filler` where this tile has neither
    /// (the plan references no such slot)
    pub fn plan_fields<'a>(&'a self, filler: &'a Field<Sc, D, Mem>) -> Vec<&'a Field<Sc, D, Mem>> {
        let n_comp = self.n_components() + 1;
        let mut out = Vec::with_capacity(2 * D * n_comp);
        for idx in 0..2 * D {
            let slab = match self.roles[idx] {
                FaceRole::Local => None,
                _ => Some(self.transported(idx)),
            };
            match slab {
                Some(c) => out.extend(c),
                None => out.extend(std::iter::repeat_n(filler, n_comp)),
            }
        }
        out
    }

    /// the out-of-plane magnetic components of register face `(ax, side)` for a gate
    pub fn oop_face(&self, ax: usize, side: usize) -> Option<(&[Field<Sc, D, Mem>], &Domain<D>)> {
        let idx = 2 * ax + side;
        Some((self.oop[idx].as_deref()?, self.domains[idx].as_ref()?))
    }

    /// the register face `(ax, side)` for a gate: its components in register order
    pub fn face(&self, ax: usize, side: usize) -> Option<(Vec<&Field<Sc, D, Mem>>, &Domain<D>)> {
        let idx = 2 * ax + side;
        Some((comps(self.faces[idx].as_ref()?), self.domains[idx].as_ref()?))
    }

    pub fn zero(&self) {
        self.debug_coarse_den.set(0.0);
        self.debug_fine_den.set(0.0);
        self.pending.set([0; 6]);
        for (face, dom) in self.faces.iter().chain(self.inboxes.iter()).zip(self.domains.iter().cycle()) {
            if let (Some(reg), Some(dom)) = (face, dom) {
                for field in comps(reg) {
                    for coord in dom.iter() {
                        field.view_mut().set(coord, Sc::ZERO);
                    }
                }
            }
        }
    }

    /// subtract the coarse flux through the register faces normal to `dir`:
    /// `R -= F_coarse * A * w`.
    pub fn accumulate_coarse<M: Metric<Sc, D> + Copy>(
        &self,
        flux: &[ConsFieldsGeneric<D, DOF, Mem, Sc>; D],
        geo: &BlockGeometry<M, Sc, D>,
        dir: usize,
        w: f64,
    ) {
        for side in 0..2usize {
            let idx = 2 * dir + side;
            if self.roles[idx] == FaceRole::Contributing {
                continue;
            }
            let sign = if side == 0 { -1.0 } else { 1.0 };
            if let (Some(reg), Some(dom)) = (&self.faces[idx], &self.domains[idx]) {
                for (cc, (rf, ff)) in comps(reg).into_iter().zip(comps(&flux[dir])).enumerate() {
                    for coord in dom.iter() {
                        let a = geo.face_area(coord, dir);
                        let r = *rf.view().at(coord);
                        let contrib = *ff.view().at(coord) * a * Sc::from_f64(w);
                        rf.view_mut().set(coord, r - contrib);
                        if cc == 0 {
                            self.debug_coarse_den
                                .set(self.debug_coarse_den.get() - sign * contrib.to_f64());
                        }
                    }
                }
            }
        }
    }

    /// add the fine flux through the same interface: `R += sum(F_fine * A_fine) * w`,
    /// summing the `ratio^(D-1)` fine faces covering each coarse face. absolute
    /// indices: the fine face block for coarse face `coord` starts at `ratio * coord`.
    pub fn accumulate_fine<M: Metric<Sc, D> + Copy>(
        &self,
        fine_flux: &[ConsFieldsGeneric<D, DOF, Mem, Sc>; D],
        fine_geo: &BlockGeometry<M, Sc, D>,
        dir: usize,
        w: f64,
        ratio: usize,
    ) {
        let r = ratio as isize;
        for side in 0..2usize {
            let idx = 2 * dir + side;
            if self.roles[idx] == FaceRole::Receiving {
                continue;
            }
            // a transported unit holds unscaled sums and a coefficient, which the uniform
            // cartesian accumulation produces; the metric-weighted accumulation keeps its faces
            // local
            assert!(
                self.roles[idx] != FaceRole::Contributing,
                "a metric-weighted fine accumulation into the transported unit of register face {idx}"
            );
            let sign = if side == 0 { -1.0 } else { 1.0 };
            if let (Some(reg), Some(dom)) = (&self.faces[idx], &self.domains[idx]) {
                for (cc, (rf, ff)) in comps(reg)
                    .into_iter()
                    .zip(comps(&fine_flux[dir]))
                    .enumerate()
                {
                    for coord in dom.iter() {
                        let fine_base: [isize; D] = std::array::from_fn(|ax| coord[ax] * r);
                        let mut sum = Sc::ZERO;
                        for_each_transverse::<D>(dir, ratio, |off| {
                            let mut fc = fine_base;
                            for (ax, o) in off.iter().enumerate() {
                                if ax != dir {
                                    fc[ax] += o;
                                }
                            }
                            sum += *ff.view().at(fc) * fine_geo.face_area(fc, dir);
                        });
                        let rv = *rf.view().at(coord);
                        rf.view_mut().set(coord, rv + sum * Sc::from_f64(w));
                        if cc == 0 {
                            self.debug_fine_den
                                .set(self.debug_fine_den.get() + sign * sum.to_f64() * w);
                        }
                    }
                }
            }
        }
    }

    /// apply the accumulated mismatch to the coarse cells abutting the
    /// interface: lo faces correct the cell just below (`u -= R/V`), hi faces
    /// the cell at the face (`u += R/V`).
    pub fn apply<M: Metric<Sc, D> + Copy>(
        &self,
        cons: &ConsFieldsGeneric<D, DOF, Mem, Sc>,
        geo: &BlockGeometry<M, Sc, D>,
    ) {
        for ax in 0..D {
            for side in 0..2usize {
                let idx = 2 * ax + side;
                if self.roles[idx] == FaceRole::Contributing {
                    continue;
                }
                if let (Some(reg), Some(dom)) = (&self.faces[idx], &self.domains[idx]) {
                    let sign = if side == 0 { -Sc::ONE } else { Sc::ONE };
                    for (rf, uf) in comps(reg).into_iter().zip(comps(cons)) {
                        for coord in dom.iter() {
                            let mut cell = coord;
                            if side == 0 {
                                cell[ax] -= 1;
                            }
                            let inv_vol = Sc::ONE / geo.volume(cell);
                            let u = *uf.view().at(cell);
                            uf.view_mut()
                                .set(cell, u + sign * *rf.view().at(coord) * inv_vol);
                        }
                    }
                }
            }
        }
    }
}

/// visit every transverse fine-face offset (`0..ratio` on each axis != dir,
/// zero on `dir`): 1 face in 1d, `ratio` in 2d, `ratio^2` in 3d.
fn for_each_transverse<const D: usize>(dir: usize, ratio: usize, mut f: impl FnMut(&[isize; D])) {
    let mut off = [0isize; D];
    visit(&mut off, 0, dir, ratio, &mut f);
    fn visit<const D: usize>(
        off: &mut [isize; D],
        ax: usize,
        dir: usize,
        ratio: usize,
        f: &mut impl FnMut(&[isize; D]),
    ) {
        if ax == D {
            f(off);
            return;
        }
        if ax == dir {
            off[ax] = 0;
            visit(off, ax + 1, dir, ratio, f);
        } else {
            for kk in 0..ratio as isize {
                off[ax] = kk;
                visit(off, ax + 1, dir, ratio, f);
            }
        }
    }
}

// =============================================================================
// tests
// =============================================================================

#[cfg(test)]
mod tests;
