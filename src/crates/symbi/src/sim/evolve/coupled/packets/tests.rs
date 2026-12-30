// =============================================================================
// tests.rs
//
// compare point kernels with the scalar RMHD lifts and check the sign of
// each corner contribution with an independently prescribed circulation.
//
// usage:
//   cargo test -p symbi --lib coupled::packets
// =============================================================================
use super::*;
use crate::sim::evolve::coupled::{fan::solve, history::corner};
use symbi_discretize::gv::sampled::{corner_row, face_row};

fn stencil() -> [[f64; 8]; 4] {
    [
        [1., 0.5, 0.125, -0.25, 0.1, 0.25, -0.3, 0.3],
        [0.7, 0.25, -0.125, 0.05, -0.15, 0.25, 0.1, 0.2],
        [1.3, 0.8, 0.2, 0.04, -0.12, -0.2, -0.3, 0.18],
        [0.9, 0.2, -0.11, 0.2, 0.22, -0.2, 0.1, -0.25],
    ]
}

#[test]
fn signed_faces_cover_both_sweeps_and_multiple_dispatches() {
    let kernels = SampleKernel::ALL.map(Binding::new);
    let mut packet = Packet::<f64, HostMemory>::new().unwrap();
    let mut lane = Lane {
        kernels: &kernels,
        packet: &mut packet,
    };
    for (dd, op) in [SampleKernel::FanX, SampleKernel::FanY]
        .into_iter()
        .enumerate()
    {
        let cells = stencil();
        let states = [cells[1 << dd], cells[0]];
        assert_eq!(states[0][5 + dd], states[1][5 + dd]);
        let speed = |ii: usize| [-0.9 + ii as f64 / 4096., 0.8];
        let rows: Vec<_> = (0..LANES + 3)
            .map(|ii| face_row(states, speed(ii)))
            .collect();
        let flux = lane.evaluate::<18, 8>(op, &rows).unwrap();
        assert_eq!(flux.len(), LANES + 3);
        assert_ne!(flux[0][0], flux[LANES][0]);
        for (ii, actual) in flux.into_iter().enumerate() {
            let expected = solve(dd, states, speed(ii)).unwrap();
            assert_ne!(expected[6], 0.);
            assert_ne!(expected[7], 0.);
            for kk in 0..8 {
                assert_eq!(
                    actual[kk].to_bits(),
                    expected[kk].to_bits(),
                    "axis {dd} row {ii} slot {kk}"
                );
            }
        }
    }
}

#[test]
fn shared_circulation_replaces_the_contact_emf_before_face_work() {
    let kernels = SampleKernel::ALL.map(Binding::new);
    let mut packet = Packet::<f64, HostMemory>::new().unwrap();
    let mut lane = Lane {
        kernels: &kernels,
        packet: &mut packet,
    };
    let cells = stencil();
    let fans = [(1, 0), (3, 2), (2, 0), (3, 1)].map(|(ll, rr)| {
        let axis = usize::from(ll - rr == 2);
        solve(axis, [cells[ll], cells[rr]], [-0.8, 0.9]).unwrap()
    });
    let shared = [None, Some(0.), Some(0.125), Some(-0.75)];
    let rows = shared.map(|emf| corner_row(cells, fans, emf));
    let result = lane.evaluate::<46, 5>(SampleKernel::Corner, &rows).unwrap();
    assert_ne!(result[0][0], 0.);
    for (row, emf) in result.into_iter().zip(shared) {
        assert_eq!(
            row.map(f64::to_bits),
            corner(cells, fans, emf).unwrap().map(f64::to_bits)
        );
        if let Some(value) = emf {
            assert_eq!(row[0], value);
            for (ii, fan) in fans.iter().enumerate() {
                let oriented = if ii < 2 { -value } else { value };
                assert_ne!(fan[7], 0.);
                assert_eq!(row[1 + ii], (oriented - fan[6]) * fan[7]);
            }
        }
    }
}

#[test]
fn single_precision_fan_uses_the_same_ports() {
    stationary_fan::<HostMemory>();
}

fn stationary_fan<Mem: symbi_xpu::MemorySpace>() {
    let binding = Binding::new(SampleKernel::FanX);
    let mut packet = Packet::<f32, Mem>::new().unwrap();
    let mut q = stencil()[0];
    q[2..5].fill(0.);
    q[5..8].copy_from_slice(&[0.25, 0.5, -0.125]);
    for (field, value) in packet.columns.iter().zip(face_row([q, q], [-0.75, 0.75])) {
        field.set([0], value as f32);
    }
    packet.launch(&binding, 1, 4.0_f32 / 3.);
    let get = |kk: usize| *packet.columns[18 + kk].at([0]);
    assert_eq!(get(0), 0.);
    assert_eq!(
        get(2),
        0.5 + 0.5 * (0.5 * 0.5 + 0.125 * 0.125 - 0.25 * 0.25)
    );
    assert_eq!(get(3), -0.125);
    assert_eq!(get(4), 0.03125);
    assert_eq!(get(6), 0.);
    assert_eq!(get(7), 0.5);
}

#[test]
fn reconstructed_interfaces_and_linear_responses_use_their_own_parameters() {
    use crate::sim::evolve::coupled::{EOS, THETA};
    use symbi_discretize::gv::sampled::{tangent, tangent_row};
    let kernels = SampleKernel::ALL.map(Binding::new);
    let mut packet = Packet::<f64, HostMemory>::new().unwrap();
    let mut lane = Lane {
        kernels: &kernels,
        packet: &mut packet,
    };
    let data = std::array::from_fn(|ii| [0., 0.25, 1.25, 1.][ii / 8] * (ii % 8 + 1) as f64);
    let interface = lane
        .evaluate::<32, 16>(SampleKernel::Reconstruct, &[data])
        .unwrap()[0];
    for ii in 0..8 {
        let cells = std::array::from_fn(|jj| data[ii + 8 * jj]);
        let (left, right) = symbi_discretize::reconstruction::plm(cells, THETA);
        assert_ne!(
            left,
            symbi_discretize::reconstruction::plm(cells, EOS.gamma).0
        );
        assert_eq!(interface[ii], left);
        assert_eq!(interface[8 + ii], right);
    }
    let du = [0.1, -0.25, -0.33, 0.44, -0.55, 0.0625];
    let db = [0.125, -0.375];
    let rows = stencil().map(|q| tangent_row(q, du, db));
    let directions = lane
        .evaluate::<16, 8>(SampleKernel::Tangent, &rows)
        .unwrap();
    assert_eq!(directions.len(), 4);
    for (q, actual) in stencil().into_iter().zip(directions) {
        let expected = tangent(EOS.gamma, q, du, db);
        assert_ne!(expected, tangent(THETA, q, du, db));
        assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
    }
}

// exercise the managed-memory route with dyadic face and corner data.
// every sample crosses the host boundary after its producer completes.
fn exercise_operators<Mem: symbi_xpu::MemorySpace>() {
    use crate::sim::evolve::coupled::fan::Point;
    let kernels = SampleKernel::ALL.map(Binding::new);
    let mut packet = Packet::<f64, Mem>::new().unwrap();
    let mut q = None;
    packet
        .waves
        .recover(
            1,
            |_| ([1., 3., 0., 0., 0., 0.], [0., 0.]),
            |_, row| q = Some(row),
        )
        .unwrap();
    let q = q.unwrap();
    assert_eq!(q[0], 1.);
    assert!(q[1] > 0. && q[1].is_finite());
    assert_eq!(&q[2..], &[0.; 6]);
    let mut lane = Lane {
        kernels: &kernels,
        packet: &mut packet,
    };
    let mut points = [Point {
        q,
        ..Default::default()
    }];
    lane.speeds(&mut points);
    let [x, y] = points[0].w;
    assert_eq!(x, y);
    assert!(-1. < x[0] && x[0] < 0. && 0. < x[1] && x[1] < 1.);
    let input = std::array::from_fn(|ii| [0., 0.25, 1.25, 1.][ii / 8]);
    let trace = lane
        .evaluate::<32, 16>(SampleKernel::Reconstruct, &[input])
        .unwrap();
    assert_eq!(&trace[0][..8], &[0.4375; 8]);
    assert_eq!(&trace[0][8..], &[1.25; 8]);
    let tangent =
        symbi_discretize::gv::sampled::tangent_row(q, [1., 0., 0., 0., 0., 0.], [0.25, -0.5]);
    let delta = lane
        .evaluate::<16, 8>(SampleKernel::Tangent, &[tangent])
        .unwrap();
    assert_eq!(delta[0], [1., 0., 0., 0., 0., 0.25, -0.5, 0.]);
    let gas = [1., 0.5, 0., 0., 0., 0.25, 0.5, -0.125];
    let data = face_row([gas, gas], [-0.75, 0.75]);
    let fx = lane.evaluate::<18, 8>(SampleKernel::FanX, &[data]).unwrap()[0];
    let fy = lane.evaluate::<18, 8>(SampleKernel::FanY, &[data]).unwrap()[0];
    assert_eq!((fx[3], fy[2]), (-0.125, -0.125));
    assert_eq!((fx[7], fy[7]), (0.5, 0.25));
    let fans = [fx, fx, fy, fy].map(|f| {
        std::array::from_fn(|ii| match ii {
            8 => -0.75,
            9 => 0.75,
            _ => f[ii],
        })
    });
    let row = corner_row([gas; 4], fans, Some(0.25));
    let edge = lane
        .evaluate::<46, 5>(SampleKernel::Corner, &[row])
        .unwrap()[0];
    assert_eq!(edge, [0.25, -0.125, -0.125, 0.0625, 0.0625]);
    stationary_fan::<Mem>();
}

#[test]
fn point_operators_and_both_sweeps_run_on_host() {
    exercise_operators::<HostMemory>();
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[test]
fn point_operators_and_both_sweeps_run_on_device() {
    let first = symbi_exec::engine::gpu_launch_count();
    exercise_operators::<symbi_xpu::DeviceMemory>();
    assert!(symbi_exec::engine::gpu_launch_count() >= first + 8);
}
