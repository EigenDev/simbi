// =============================================================================
// diagnostics.rs
//
// host reductions over the interior for conservation, magnetic divergence,
// and positivity diagnostics.
//
// usage:
//   let totals = sim.conservation_diag();
// =============================================================================

use symbi_algebra::{OrderedNumeric, Tensor};
use symbi_carrier::Scalar;
use symbi_geometry::Metric;
use symbi_hydro::eos::Eos;
use symbi_hydro::regime::Regime;
use symbi_xpu::{ExecutionSpace, MemorySpace, MemoryStorage};

use super::{FieldStore, SimStateGeneric};

/// a host-side reduction of a level's interior for the live diagnostics: total
/// conserved mass and (when the regime carries an energy equation) total energy,
/// plus (for mhd) the peak magnetic-monopole error max|div B|. absolute values;
/// the display derives the relative drift against the t=0 baseline.
pub struct ConservationDiag {
    /// sum over interior cells of den * cell_volume (rest-mass density D, or rho).
    pub mass: f64,
    /// sum of nrg * cell_volume (tau or E); None for isothermal regimes.
    pub energy: Option<f64>,
    /// max over interior cells of |div B| from the staggered faces; None off mhd.
    pub div_b: Option<f64>,
    /// max Lorentz factor W = 1/sqrt(1 - v^2) over the interior; None for
    /// non-relativistic regimes (where v is unbounded and W is undefined).
    pub max_w: Option<f64>,
    /// max over the interior of the kinetic-to-internal energy ratio carried by the
    /// conserved state, `(|m|^2 / 2 rho) / (E - |m|^2 / 2 rho)`.
    ///
    /// this is the conditioning of the energy split. recovering internal energy from the
    /// total is the subtraction `e = E - |m|^2 / 2 rho`, so at a ratio R the result is a
    /// `1/(1 + R)` fraction of the operands and roughly `log10(R)` significant digits are
    /// lost every time it is evaluated. an ordinary mach-M flow sits at
    /// `gamma (gamma - 1) M^2 / 2` (about 56 at M = 10, gamma = 5/3), so large values mean
    /// a cold, kinetically dominated flow rather than a bug by themselves.
    ///
    /// it is reported because the associated failure is silent and self-reinforcing: an
    /// under-recovered internal energy cools the gas, which raises the ratio, which
    /// worsens the next inversion. it also hides from the timestep, since the collapsing
    /// internal energy keeps the sound speed small and the CFL comfortable.
    ///
    /// None for relativistic regimes, whose c2p is a bracketed root-find rather than this
    /// subtraction, and for isothermal ones, which carry no energy field at all.
    pub max_ke_over_eint: Option<f64>,
}

impl<R, const D: usize, const DOF: usize, M, E, S, Mem>
    SimStateGeneric<R, D, DOF, M, E, S, Mem, f64>
where
    R: Regime<f64, D>,
    M: Metric<f64, D> + Metric<f64, DOF> + Copy,
    E: Eos<f64>,
    S: ExecutionSpace,
    Mem: MemoryStorage,
{
    /// reduce total mass / energy and max|div B| over this level's interior. cell
    /// volumes come from the block geometry so the sums are correct on curvilinear
    /// grids (r^2 sin(theta) etc.) as well as cartesian. returns `None` on a
    /// device-resident gpu run, where the fields stay off the host, so the caller
    /// simply omits the diagnostics.
    pub fn conservation_diag(&self) -> Option<ConservationDiag>
    where
        Mem: MemorySpace,
    {
        if !Mem::IS_HOST_ACCESSIBLE {
            return None;
        }
        let bg = self.geom.block_geometry(self.physics.metric);
        // lab-frame (physical) cell volumes: on a homologously expanding (ALE) mesh
        // the conserved density multiplies the physical volume = comoving * a^n (n
        // per geometry), so total mass/energy stay constant as
        // a(t) evolves. a static mesh (a = 1) leaves the comoving volume unchanged.
        let a = self.motion.a;
        let den = self.fields.cons.den.view();
        let nrg = self.fields.cons.nrg.as_ref().map(|f| f.view());
        let mut mass = 0.0_f64;
        let mut energy = 0.0_f64;
        // a densitized state carries sqrt(-g) inside its conserved variables, so its totals
        // integrate the plain coordinate volume; the undensitized state integrates the measure
        let densitized = self.conserved_is_densitized();
        let coordinate_volume = |c: [isize; D]| {
            (0..D).map(|ax| bg.cell_width(c, ax)).product::<f64>() * bg.ungridded_measure()
        };
        for c in self.geom.interior.iter() {
            let vol = if densitized {
                coordinate_volume(c)
            } else {
                bg.labframe_volume(c, a)
            };
            mass += *den.at(c) * vol;
            if let Some(nv) = nrg.as_ref() {
                energy += *nv.at(c) * vol;
            }
        }

        // max|div B| from the staggered faces, weighted so it is the divergence the
        // constrained-transport curl preserves: div B = (1/V) sum_d (W_d^+ B_d^+ - W_d^- B_d^-)
        // with W the CT face weight of the stored basis (orthonormal on flat charts, where the
        // face area is divided by the normal coordinate's scale factor; contravariant on the
        // curved spacetimes). on a cartesian grid W_d = prod of the transverse widths and this
        // reduces to the plain (B_hi - B_lo)/dx form. the +1 normal face exists on bface
        // (allocated interior.extend(d, 0, 1)).
        let div_b = self.fields.mhd.as_ref().map(|mhd| {
            let mut max_div = 0.0_f64;
            for c in self.geom.interior.iter() {
                let vol = bg.volume(c);
                if vol <= 0.0 {
                    continue;
                }
                let mut flux = 0.0_f64;
                for d in 0..D {
                    let mut hi = c;
                    hi[d] += 1;
                    let b_lo = *mhd.bface[d].view().at(c);
                    let b_hi = *mhd.bface[d].view().at(hi);
                    flux += bg.ct_face_weight(hi, d) * b_hi - bg.ct_face_weight(c, d) * b_lo;
                }
                max_div = max_div.max((flux / vol).abs());
            }
            max_div
        });

        // max Lorentz factor: relativistic regimes only (v is the orthonormal
        // 3-velocity, |v| < 1, so W = 1/sqrt(1 - sum v_k^2)). non-relativistic v is
        // unbounded, so W is left None.
        // the velocity is orthonormal on a flat spacetime, where v^2 is its flat norm, and the
        // contravariant Valencia v^i on a curved one, where v^2 = gamma_ij v^i v^j at the cell
        let curved =
            self.geom.spacetime.component_basis() == symbi_geometry::ComponentBasis::Contravariant;
        let max_w = if <R as Regime<f64, D>>::SPEC.is_relativistic {
            let vel: [_; DOF] = std::array::from_fn(|k| self.fields.prim.vel[k].view());
            let mut mw = 1.0_f64;
            for c in self.geom.interior.iter() {
                let v: [f64; DOF] = std::array::from_fn(|k| *vel[k].at(c));
                let v2 = if curved {
                    let center = self.geom.cell_coord(c);
                    let x = Tensor::new(std::array::from_fn(|slot| {
                        match self.geom.axes.iter().position(|&a| a == slot) {
                            Some(d) => center[d],
                            // an ungridded polar slot takes the equator, every other ungridded slot is
                            // a symmetry direction
                            None if slot == 1
                                && self.geom.coords == symbi_geometry::Geometry::Spherical =>
                            {
                                std::f64::consts::FRAC_PI_2
                            }
                            None => 0.0,
                        }
                    }));
                    let g = <M as Metric<f64, DOF>>::spatial_metric(&self.physics.metric, x);
                    (0..DOF)
                        .flat_map(|i| (0..DOF).map(move |j| (i, j)))
                        .map(|(i, j)| g[(i, j)] * v[i] * v[j])
                        .sum()
                } else {
                    v.iter().map(|vk| vk * vk).sum::<f64>()
                };
                if v2 < 1.0 {
                    mw = mw.max(1.0 / (1.0 - v2).sqrt());
                }
            }
            Some(mw)
        } else {
            None
        };

        // the energy split's conditioning, from the conserved state, since that is the
        // pair the c2p subtraction actually operates on. cells with a non-positive
        // recovered internal energy are already unphysical and are left to the c2p
        // diagnostics rather than contributing an inverted ratio here.
        let max_ke_over_eint = if <R as Regime<f64, D>>::SPEC.is_relativistic {
            None
        } else {
            nrg.as_ref().map(|nv| {
                let mom: [_; DOF] = std::array::from_fn(|k| self.fields.cons.mom[k].view());
                let mut worst = 0.0_f64;
                for c in self.geom.interior.iter() {
                    let rho = *den.at(c);
                    if rho <= 0.0 {
                        continue;
                    }
                    let mut m_sq = 0.0_f64;
                    for m in mom.iter() {
                        let mk = *m.at(c);
                        m_sq += mk * mk;
                    }
                    let ke = 0.5 * m_sq / rho;
                    let e_int = *nv.at(c) - ke;
                    if e_int > 0.0 {
                        worst = worst.max(ke / e_int);
                    }
                }
                worst
            })
        };

        Some(ConservationDiag {
            mass,
            energy: nrg.map(|_| energy),
            div_b,
            max_w,
            max_ke_over_eint,
        })
    }
}

/// whether the positivity trace is on (`SYMBI_TRACE_POSITIVITY` set), read once.
pub fn positivity_trace_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SYMBI_TRACE_POSITIVITY").is_ok())
}

impl<const NDIM: usize, const DOF: usize, Mem, Sc> FieldStore<NDIM, DOF, Mem, Sc>
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    /// print the interior's least density and least internal energy density
    /// `E - |m|^2/(2 rho) - |B|^2/2` with their cells and the energy split there, plus the
    /// largest gap between the stored primitive density and the conserved density (a stored
    /// primitive state one update behind the conserved one shows here), under `label`. reads
    /// the host view, so a device store must be drained first. a no-op unless
    /// `SYMBI_TRACE_POSITIVITY` is set.
    pub fn positivity_trace(&self, label: &str)
    where
        Mem: MemorySpace,
    {
        if !positivity_trace_enabled() {
            return;
        }
        let Some(nrg) = self.fields.cons.nrg_field() else {
            return;
        };
        let den = self.fields.cons.den.view();
        let mom: Vec<_> = self.fields.cons.mom.iter().map(|m| m.view()).collect();
        let nrg = nrg.view();
        let bcell: Option<Vec<_>> = self
            .fields
            .mhd
            .as_ref()
            .map(|m| m.bcell.b.iter().map(|b| b.view()).collect());
        let prim_rho = self.fields.prim.rho.view();
        let mut min_rho = (f64::INFINITY, [0isize; NDIM]);
        let mut min_eint = (f64::INFINITY, [0isize; NDIM], 0.0f64, 0.0f64, 0.0f64);
        let mut worst_gap = (0.0f64, [0isize; NDIM], 0.0f64, 0.0f64);
        for c in self.geom.interior.iter() {
            let rho = den.at(c).to_f64();
            let ke = 0.5
                * mom
                    .iter()
                    .map(|m| {
                        let v = m.at(c).to_f64();
                        v * v
                    })
                    .sum::<f64>()
                / rho;
            let mag = bcell.as_ref().map_or(0.0, |b| {
                0.5 * b
                    .iter()
                    .map(|f| {
                        let v = f.at(c).to_f64();
                        v * v
                    })
                    .sum::<f64>()
            });
            let e = nrg.at(c).to_f64();
            let eint = e - ke - mag;
            if rho < min_rho.0 {
                min_rho = (rho, c);
            }
            if eint < min_eint.0 {
                min_eint = (eint, c, e, ke, mag);
            }
            let stored = prim_rho.at(c).to_f64();
            let gap = (stored - rho).abs();
            if gap > worst_gap.0 {
                worst_gap = (gap, c, stored, rho);
            }
        }
        eprintln!(
            "SYMBI_TRACE_POSITIVITY {label} iter={} t={:.9e} dt={:.3e} min_rho={:.6e}@{:?} min_eint={:.6e}@{:?} E={:.6e} ke={:.6e} mag={:.6e} prim_gap={:.3e}@{:?} rho_prim={:.6e} rho_cons={:.6e}",
            self.iteration,
            self.time,
            self.dt,
            min_rho.0,
            min_rho.1,
            min_eint.0,
            min_eint.1,
            min_eint.2,
            min_eint.3,
            min_eint.4,
            worst_gap.0,
            worst_gap.1,
            worst_gap.2,
            worst_gap.3
        );
    }
}
