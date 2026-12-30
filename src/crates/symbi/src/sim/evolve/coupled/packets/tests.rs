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
fn exercise_operators<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric>() {
    use crate::sim::evolve::coupled::fan::Point;
    let kernels = SampleKernel::ALL.map(Binding::new);
    let mut packet = Packet::<Sc, Mem>::new().unwrap();
    let mut q = None;
    packet
        .waves
        .recover(
            1,
            |_| ([1., 3., 0., 0., 0., 0.].map(Sc::from_f64), [Sc::ZERO; 2]),
            |_, row| q = Some(row),
        )
        .unwrap();
    let q = q.unwrap().map(Scalar::to_f64);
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
}

#[test]
fn point_operators_and_both_sweeps_run_on_host() {
    exercise_operators::<HostMemory, f64>();
    exercise_operators::<HostMemory, f32>();
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[test]
fn point_operators_and_both_sweeps_run_on_device() {
    let first = symbi_exec::engine::gpu_launch_count();
    stationary_fan::<symbi_xpu::DeviceMemory>();
    exercise_operators::<symbi_xpu::DeviceMemory, f64>();
    exercise_operators::<symbi_xpu::DeviceMemory, f32>();
    assert!(symbi_exec::engine::gpu_launch_count() >= first + 15);
}

// powers of two keep the face work and flux sums exact in both
// precisions. the final increment lies below one ulp of its entry.
fn check_stage_work<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric>() {
    let packets = Packets::<Mem, Sc>::new(LANES + 7).unwrap();
    let mut output = Vec::new();
    packets.apply(
        SampleKernel::History,
        &mut output,
        0..LANES + 7,
        |_, ii| std::array::from_fn::<_, 26, _>(|jj| Sc::from_f64((ii + jj) as f64)),
        |out, ii, row: [Sc; 13]| {
            assert_eq!(ii, out.len());
            out.push(row.map(Scalar::to_f64));
        },
    );
    assert_eq!(output.len(), LANES + 7);
    for (ii, row) in output.iter().enumerate() {
        for (jj, &value) in row.iter().enumerate() {
            assert_eq!(value, (2 * (ii + jj) + 13) as f64 * 0.25);
        }
    }
    let mut edge = 0.;
    packets.apply(
        SampleKernel::EdgeTransfer,
        &mut edge,
        0..1,
        |_, _| [2., 0.25].map(Sc::from_f64),
        |out, _, [value]| *out = value.to_f64(),
    );
    assert_eq!(edge, 2.75);
    let mut flux = [[0.; 7]; 2];
    packets.apply(
        SampleKernel::FaceTransfer,
        &mut flux,
        0..2,
        |_, dd| {
            let mut row = [0.; 17];
            row[..6].fill(2.);
            row[6..12].fill(1.);
            row[12..].copy_from_slice(&[edge, 1.25, 0.5, 0.25, [-0.5, 0.5][dd]]);
            row.map(Sc::from_f64)
        },
        |out, dd, row| out[dd] = row.map(Scalar::to_f64),
    );
    for face in flux {
        assert_eq!(face[..6], [2.; 6]);
    }
    assert_eq!([flux[0][6], flux[1][6]], [2.625, 1.625]);
    let mut partial = [0.; 6];
    packets.apply(
        SampleKernel::Divergence,
        &mut partial,
        0..1,
        |_, _| {
            let mut row = [0.; 25];
            for (kk, group) in row[..24].chunks_mut(6).enumerate() {
                group.fill([4., 2., 1., 0.][kk]);
            }
            row[24] = 0.25;
            row.map(Sc::from_f64)
        },
        |out, _, row| *out = row.map(Scalar::to_f64),
    );
    assert_eq!(partial, [0.75; 6]);
    let mut gas = [0.; 6];
    packets.apply(
        SampleKernel::ForecastGas,
        &mut gas,
        0..1,
        |_, _| {
            let mut row = [0.; 31];
            for (kk, group) in row[..30].chunks_mut(6).enumerate() {
                group.fill([4., 2., 1., 0., 10.][kk]);
            }
            row[30] = 0.25;
            row.map(Sc::from_f64)
        },
        |out, _, row| *out = row.map(Scalar::to_f64),
    );
    assert_eq!(gas, [10.75; 6]);
    let mut field = [0.; 2];
    packets.apply(
        SampleKernel::ForecastFace,
        &mut field,
        0..2,
        |_, dd| [[3., 1., 0.25, 5.], [1., 3., 0.25, 5.]][dd].map(Sc::from_f64),
        |out, dd, [value]| out[dd] = value.to_f64(),
    );
    assert_eq!(field, [5.5, 4.5]);
    let mut result = [0.; 12];
    packets.apply(
        SampleKernel::Accumulate,
        &mut result,
        0..1,
        |_, _| {
            let mut row = [0.; 44];
            row[..6].fill(1.);
            row[18..24].fill(0.5);
            row[24..30].copy_from_slice(&partial);
            row[30..36].fill(0.125);
            row[36..42].copy_from_slice(&[0., 1., 2., 4., 8., 9007199254740992.]);
            row[42] = 0.5;
            row[43] = 0.5;
            row.map(Sc::from_f64)
        },
        |out, _, row| *out = row.map(Scalar::to_f64),
    );
    assert_eq!(
        result[..6],
        [0.375, 1.375, 2.375, 4.375, 8.375, 9007199254740992.]
    );
    assert_eq!(result[6..], [0., 0., 0., 0., 0., -0.375]);
}

fn check_narrow_carry<Mem: symbi_xpu::MemorySpace>() {
    let mut narrow = Packet::<f32, Mem>::new().unwrap();
    let binding = Binding::new(SampleKernel::Accumulate);
    for (ii, field) in narrow.columns[..44].iter().enumerate() {
        field.set(
            [0],
            match ii {
                24..30 => 1.0,
                36..=41 => 16777216.0,
                43 => 0.5,
                _ => 0.0,
            },
        );
    }
    narrow.launch(&binding, 1, 0.0);
    for kk in 0..6 {
        assert_eq!(*narrow.columns[44 + kk].at([0]), 16777216.0);
        assert_eq!(*narrow.columns[50 + kk].at([0]), -0.5);
    }
}

#[test]
fn stage_history_flux_work_and_compensation_are_consistent() {
    check_stage_work::<HostMemory, f64>();
    check_stage_work::<HostMemory, f32>();
    check_narrow_carry::<HostMemory>();
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[test]
fn stage_history_flux_work_and_compensation_run_on_device() {
    let before = symbi_exec::engine::gpu_launch_count();
    check_stage_work::<symbi_xpu::DeviceMemory, f64>();
    check_stage_work::<symbi_xpu::DeviceMemory, f32>();
    check_narrow_carry::<symbi_xpu::DeviceMemory>();
    assert!(symbi_exec::engine::gpu_launch_count() >= before + 17);
}

// a uniform state at rest has zero mass and induction transport. the
// tangential momentum flux in each sweep is the Maxwell stress -B_x B_y.
fn steady_forecast<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric>(epsilon: f64) {
    use crate::sim::evolve::coupled::{
        fan::{Nodes, Point},
        history::{Forecast, predict},
        mesh::Mesh,
        projection::Projection,
        storage::Sites,
    };
    let grid = Domain::new([index("x").over(4), index("y").over(4)]);
    let mesh = Mesh::from_domain(&grid, false);
    let sites = Sites::all(mesh.size);
    let mut nodes: Nodes<Mem, Sc> = sites.allocate(1).unwrap();
    let mut start = sites.allocate(1).unwrap();
    let field = [0.25, -0.5, 0.125];
    let energy = 3.0 + 0.5 * field.iter().map(|value| value * value).sum::<f64>();
    let point = Point {
        q: [1., 1., 0., 0., 0., field[0], field[1], field[2]].map(Sc::from_f64),
        b: [field[0], field[1]].map(Sc::from_f64),
        ..Default::default()
    };
    nodes.fill(point);
    start.fill([1., energy, 0., 0., 0., field[2], field[0], field[1]].map(Sc::from_f64));
    let projection = Projection::new(mesh.size).unwrap();
    projection.node_speeds(&mut nodes);
    for wave in nodes[0].w {
        assert!(wave[0] < Sc::ZERO && wave[1] > Sc::ZERO);
    }
    let packets = Packets::new(mesh.size).unwrap();
    let mut scratch = Forecast::new(&sites).unwrap();
    let history = predict(
        &nodes,
        &nodes,
        &start,
        mesh,
        0.0625,
        &projection,
        &packets,
        &mut scratch,
    )
    .expect("stationary two-sided fans");
    let view = history.view(None);
    for ii in nodes.keys() {
        assert_eq!(view.edge(ii)[0], 0.);
        for dd in 0..2 {
            let flux = view.flux(ii + dd * mesh.size);
            assert!(flux.iter().all(|v| v.is_finite()));
            assert_eq!([flux[0], flux[1], flux[5]], [0.; 3]);
            // the left and right weights multiply a common stress. allow
            // rounding in the two products, sum, division and panel mean.
            assert!((flux[3 - dd] - 0.125).abs() <= 8.0 * epsilon * 0.125);
        }
    }
}

#[test]
fn uniform_forecast_matches_magnetic_stress_in_both_widths() {
    steady_forecast::<HostMemory, f32>(f64::from(f32::EPSILON));
    steady_forecast::<HostMemory, f64>(f64::EPSILON);
}

#[cfg(any(feature = "cuda", feature = "hip"))]
#[test]
fn managed_forecast_matches_magnetic_stress_in_both_widths() {
    let before = symbi_exec::engine::gpu_launch_count();
    steady_forecast::<symbi_xpu::DeviceMemory, f32>(f64::from(f32::EPSILON));
    let middle = symbi_exec::engine::gpu_launch_count();
    assert!(middle > before);
    steady_forecast::<symbi_xpu::DeviceMemory, f64>(f64::EPSILON);
    assert!(symbi_exec::engine::gpu_launch_count() > middle);
}
