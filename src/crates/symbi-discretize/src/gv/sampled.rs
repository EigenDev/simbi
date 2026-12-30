// =============================================================================
// sampled.rs
//
// independent RMHD face and corner samples at prescribed quadrature times.
// the caller supplies the reconstructed states and the signed fan bounds.
// an inherited circulation comes from the coincident fine corner.
//
// usage:
//   let program = SampleKernel::FanX.trace();
// =============================================================================
use crate::constrained_transport::{continuous_contact_emf, lab_density};
use symbi_algebra::{FaceNormal, Normalized, Physical, Tensor};
use symbi_carrier::Scalar;
use symbi_hydro::{
    Density, EnergySlot, Pressure,
    eos::IdealGas,
    mhd_state::MhdPrim,
    riemann::{hlle_state_with_speeds, hlle_with_speeds},
    rmhd::Rmhd,
    state::Prim,
};
use symbi_ir::{FieldBind, Gv, KernelProgram, KernelWrite, TraceCx, trace_kernel};

/// a single lane holds an independent sample, so the same kernels cover
/// nonuniform panel counts, interface corrections and mesh partitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleKernel {
    FanX,
    FanY,
    Corner,
    Reconstruct,
    Tangent,
    History,
    EdgeTransfer,
    FaceTransfer,
    Divergence,
    Accumulate,
    ForecastGas,
    ForecastFace,
}

impl SampleKernel {
    pub const ALL: [Self; 12] = [
        Self::FanX,
        Self::FanY,
        Self::Corner,
        Self::Reconstruct,
        Self::Tangent,
        Self::History,
        Self::EdgeTransfer,
        Self::FaceTransfer,
        Self::Divergence,
        Self::Accumulate,
        Self::ForecastGas,
        Self::ForecastFace,
    ];

    pub fn shape(self) -> (usize, usize) {
        match self {
            Self::FanX | Self::FanY => (18, 8),
            Self::Corner => (46, 5),
            Self::Reconstruct => (32, 16),
            Self::Tangent => (16, 8),
            Self::History => (26, 13),
            Self::EdgeTransfer => (2, 1),
            Self::FaceTransfer => (17, 7),
            Self::Divergence => (25, 6),
            Self::Accumulate => (44, 12),
            Self::ForecastGas => (31, 6),
            Self::ForecastFace => (4, 1),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::FanX => "rmhd_sample_fan_x",
            Self::FanY => "rmhd_sample_fan_y",
            Self::Corner => "rmhd_sample_corner",
            Self::Reconstruct => "rmhd_sample_plm",
            Self::Tangent => "rmhd_sample_tangent",
            Self::History => "rmhd_sample_history",
            Self::EdgeTransfer => "rmhd_sample_edge_transfer",
            Self::FaceTransfer => "rmhd_sample_face_transfer",
            Self::Divergence => "rmhd_sample_divergence",
            Self::Accumulate => "rmhd_sample_accumulate",
            Self::ForecastGas => "rmhd_sample_forecast_gas",
            Self::ForecastFace => "rmhd_sample_forecast_face",
        }
    }

    pub fn parameter(self) -> Option<&'static str> {
        match self {
            Self::FanX | Self::FanY | Self::Tangent => Some("gamma"),
            Self::Reconstruct => Some("theta"),
            _ => None,
        }
    }

    pub fn trace(self) -> KernelProgram {
        trace_kernel(|cx| match self {
            Self::FanX | Self::FanY => {
                let axis = usize::from(self == Self::FanY);
                let gamma = cx.scalar("gamma");
                writes(resolve(axis, gamma, inputs(cx)))
            }
            Self::Corner => writes(circulation(inputs(cx))),
            Self::Reconstruct => writes(reconstruct(cx.scalar("theta"), inputs(cx))),
            Self::Tangent => writes(response(cx.scalar("gamma"), inputs(cx))),
            Self::History => writes(history(inputs(cx))),
            Self::EdgeTransfer => writes([last(inputs(cx))]),
            Self::FaceTransfer => writes(face_transfer(inputs(cx))),
            Self::Divergence => writes(divergence(inputs(cx))),
            Self::Accumulate => writes(accumulate(inputs(cx))),
            Self::ForecastGas => writes(forecast_gas(inputs(cx))),
            Self::ForecastFace => {
                let [left, right, scale, entry] = inputs(cx);
                writes([entry + scale * (left - right)])
            }
        })
    }
}

/// the ordered columns have one spelling on both sides of the kernel ABI.
pub fn input(ii: usize) -> FieldBind {
    FieldBind::scratch(format!("sample_in_{ii}"))
}

pub fn output(ii: usize) -> FieldBind {
    FieldBind::scratch(format!("sample_out_{ii}"))
}

fn inputs<'t, const N: usize>(cx: TraceCx<'t>) -> [Gv<'t>; N] {
    std::array::from_fn(|ii| cx.field(&format!("sample_in_{ii}"), input(ii)))
}

fn writes<const N: usize>(values: [Gv<'_>; N]) -> Vec<KernelWrite> {
    values
        .into_iter()
        .enumerate()
        .map(|(ii, value)| KernelWrite::new(format!("sample_out_{ii}"), output(ii), value.node()))
        .collect()
}

// face channels follow the conserved update order. the first column is
// the coincident corner circulation. both use the same first two RK weights.
fn history<Sc: Scalar>(row: [Sc; 26]) -> [Sc; 13] {
    std::array::from_fn(|kk| Sc::from_f64(0.25) * (row[kk] + row[13 + kk]))
}

fn last<Sc: Scalar>([mean, history]: [Sc; 2]) -> Sc {
    Sc::from_f64(1.5) * mean - history
}

// the intercept carries the covariance of the EMF and resolved field.
// replacing a corner changes its work with the standing face's field.
fn face_transfer<Sc: Scalar>(row: [Sc; 17]) -> [Sc; 7] {
    let emf = row[16] * (row[12] + row[13]);
    let work = (emf - row[14]) * row[15];
    let mut flux = [Sc::ZERO; 7];
    for kk in 0..6 {
        flux[kk] = last([row[kk], row[6 + kk]]);
    }
    flux[6] = flux[1] - work;
    flux[1] = flux[6] + work;
    flux
}

// each axis contributes its incident low and high faces in that order.
// the running sum fixes the order of roundoff at the final RK stage.
fn add_faces<Sc: Scalar>(row: &[Sc], kk: usize, scale: Sc, initial: Option<Sc>) -> Sc {
    let dx = scale * (row[kk] - row[6 + kk]);
    let dy = scale * (row[12 + kk] - row[18 + kk]);
    initial.map_or(dx, |value| value + dx) + dy
}

// the time integral reaches the requested node before it is added to
// the entry state. each face already includes the integrated corner work.
fn forecast_gas<Sc: Scalar>(row: [Sc; 31]) -> [Sc; 6] {
    std::array::from_fn(|kk| row[24 + kk] + add_faces(&row, kk, row[30], Some(Sc::ZERO)))
}

fn divergence<Sc: Scalar>(row: [Sc; 25]) -> [Sc; 6] {
    std::array::from_fn(|kk| add_faces(&row, kk, row[24], None))
}

// the increment, rounding carry and step entry are stored in separate
// planes. the pending residual becomes the next carry on acceptance.
fn accumulate<Sc: Scalar>(row: [Sc; 44]) -> [Sc; 12] {
    let mut result = [Sc::ZERO; 12];
    for kk in 0..6 {
        let value = add_faces(&row, kk, row[42], Some(row[24 + kk]));
        let delta = row[43] * value - row[30 + kk];
        let start = row[36 + kk];
        result[kk] = start + delta;
        result[6 + kk] = (result[kk] - start) - delta;
    }
    result
}

/// two physical states in density, pressure, velocity, magnetic order,
/// then the interpolated lower and upper speeds of the same fan.
pub fn face_row<S: Copy>([left, right]: [[S; 8]; 2], [lo, hi]: [S; 2]) -> [S; 18] {
    let [dl, pl, ul, vl, wl, xl, yl, zl] = left;
    let [dr, pr, ur, vr, wr, xr, yr, zr] = right;
    [
        dl, pl, ul, vl, wl, xl, yl, zl, dr, pr, ur, vr, wr, xr, yr, zr, lo, hi,
    ]
}

fn resolve<S: Scalar>(axis: usize, gamma: S, row: [S; 18]) -> [S; 8] {
    let state = |start: usize| {
        let [rho, p, u, v, w, x, y, z] = std::array::from_fn(|ii| row[start + ii]);
        MhdPrim::new(
            Prim::adiabatic(Density(rho), Tensor::new([u, v, w]), Pressure(p)),
            Tensor::new([x, y, z]),
        )
    };
    let eos = IdealGas { gamma };
    let normal: Normalized<Physical<S, 3>> = Normalized::axis(axis);
    let (left, right, lo, hi) = (state(0), state(8), row[16], row[17]);
    let flux = hlle_with_speeds(&Rmhd, &eos, &left, &right, &normal, S::ZERO, lo, hi);
    let field = hlle_state_with_speeds(&Rmhd, &eos, &left, &right, &normal, S::ZERO, lo, hi);
    [
        flux.den(),
        flux.nrg().value(),
        flux.mom()[0],
        flux.mom()[1],
        flux.mom()[2],
        flux.mag()[2],
        flux.mag()[1 - axis],
        field.mag()[1 - axis],
    ]
}

/// each of the four positions supplies the cell data needed by the contact
/// stencil and the mass flux, induction pair and speeds of its incident fan.
pub fn corner_row<S: Scalar>(cells: [[S; 8]; 4], fans: [[S; 10]; 4], shared: Option<S>) -> [S; 46] {
    let mut row = [S::ZERO; 46];
    for (slot, (cell, fan)) in row[..44]
        .chunks_exact_mut(11)
        .zip(cells.into_iter().zip(fans))
    {
        let [rho, _, vx, vy, vz, bx, by, _] = cell;
        let [mass, _, _, _, _, _, flux, resolved, lo, hi] = fan;
        slot.copy_from_slice(&[rho, vx, vy, vz, bx, by, mass, flux, resolved, lo, hi]);
    }
    if let Some(emf) = shared {
        row[44] = S::ONE;
        row[45] = emf;
    }
    row
}

fn circulation<S: Scalar>(row: [S; 46]) -> [S; 5] {
    let cells: [[_; 11]; 4] = std::array::from_fn(|ii| std::array::from_fn(|jj| row[11 * ii + jj]));
    let orient = |ii: usize, value: S| if ii < 2 { -value } else { value };
    let electric = continuous_contact_emf(
        std::array::from_fn(|ii| orient(ii, cells[ii][7])),
        cells.map(|[_, vx, vy, _, bx, by, ..]| vy * bx - vx * by),
        cells.map(|values| values[6]),
        cells.map(|[rho, vx, vy, vz, ..]| lab_density(rho, [vx, vy, vz])),
        cells.map(|values| [values[9], values[10]]),
    );
    let emf = S::select(row[44].cmp_gt(S::ZERO), row[45], electric);
    let work = |ii: usize| (orient(ii, emf) - cells[ii][7]) * cells[ii][8];
    [emf, work(0), work(1), work(2), work(3)]
}

/// the two states straddle the same face. the staggered field fixes
/// their common normal component when assembling the fan.
fn reconstruct<S: Scalar>(theta: S, row: [S; 32]) -> [S; 16] {
    let pairs: [_; 8] = std::array::from_fn(|kk| {
        crate::reconstruction::plm(std::array::from_fn(|jj| row[8 * jj + kk]), theta)
    });
    std::array::from_fn(|kk| if kk < 8 { pairs[kk].0 } else { pairs[kk - 8].1 })
}

pub fn tangent_row<S: Copy>(q: [S; 8], du: [S; 6], db: [S; 2]) -> [S; 16] {
    let mut row = [q[0]; 16];
    row[..8].copy_from_slice(&q);
    row[8..14].copy_from_slice(&du);
    row[14..].copy_from_slice(&db);
    row
}

fn response<S: Scalar>(gamma: S, row: [S; 16]) -> [S; 8] {
    tangent(
        gamma,
        std::array::from_fn(|ii| row[ii]),
        std::array::from_fn(|ii| row[ii + 8]),
        [row[14], row[15]],
    )
}

fn dot<S: Scalar>(a: [S; 3], b: [S; 3]) -> S {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
// differentiate the ideal RMHD inverse with respect to the gas update,
// the cell B_z flux and the two face means from the integrated curl.
// eliminating dv and dp gives one scalar equation for dZ, Z = rho h W^2.
pub fn tangent<S: Scalar>(
    gamma: S,
    [rho, p, u, v, w, x, y, bb]: [S; 8],
    [d, tau, sx, sy, sz, bz]: [S; 6],
    [bx, by]: [S; 2],
) -> [S; 8] {
    let b = [x, y, bb];
    let vel = [u, v, w];
    let ds = [sx, sy, sz];
    let db = [bx, by, bz];
    let a = S::ONE - dot(vel, vel);
    let c = gamma / (gamma - S::ONE);
    let z = (rho + c * p) / a;
    let bs = dot(b, b);
    let vb = dot(vel, b);
    let bd = dot(b, db);
    let vd = dot(vel, db);
    // invert (Z+B^2) I - B B^T for the constant and dZ terms.
    let inv = |r: [S; 3]| -> [S; 3] {
        let m = dot(b, r) / z;
        std::array::from_fn(|ii| (r[ii] + b[ii] * m) / (z + bs))
    };
    let start = inv(std::array::from_fn(|ii| {
        ds[ii] - S::TWO * bd * vel[ii] + vd * b[ii] + vb * db[ii]
    }));
    let gain = inv(vel);
    let magnetic: [S; 3] = std::array::from_fn(|ii| bs * vel[ii] - vb * b[ii]);
    let pressure = (S::TWO - a) * bd - vb * vd - (tau + d);
    let l: [S; 3] = std::array::from_fn(|ii| (S::TWO * z - rho / a) * vel[ii] + c * magnetic[ii]);
    let dz = -(a.sqrt() * d + c * pressure + dot(l, start)) / (c - a - dot(l, gain));
    let dv: [S; 3] = std::array::from_fn(|ii| start[ii] - gain[ii] * dz);
    let dp = dz + pressure + dot(magnetic, dv);
    [
        a.sqrt() * d - rho / a * dot(vel, dv),
        dp,
        dv[0],
        dv[1],
        dv[2],
        db[0],
        db[1],
        db[2],
    ]
}
