// =============================================================================
// constrained_transport.rs
//
// translate a rotating magnetic field through a rectangular cell. exact
// spatial integrals isolate the error of the time quadrature.
//
// usage:
//   cargo run -p symbi --example constrained_transport
//   cargo run -p symbi --example constrained_transport -- --cuda
// =============================================================================

use symbi::constrained_transport::{
    Axis::{X, Y, Z},
    Edge, EdgeIntegral, Face, Flux, advance, boundary, ideal_emf, outward,
};
use symbi_ir::SourceProgram;

fn program() -> SourceProgram {
    SourceProgram::trace(|cx| {
        let entry = Flux(cx.scalar("flux"));
        let x = [cx.scalar("south"), cx.scalar("north")];
        let y = [cx.scalar("west"), cx.scalar("east")];
        let top = Face {
            normal: Z,
            at: [0; 3],
        };
        let next = advance(top, entry, |edge| {
            EdgeIntegral(match edge.along {
                X => x[edge.at[1]],
                Y => y[edge.at[0]],
                Z => unreachable!(),
            })
        });
        vec![next.0]
    })
}

const WIDTH: [f64; 3] = [0.75, 0.625, 0.375];
const K: [f64; 3] = [1.0, 2.0, 2.0];
const VELOCITY: [f64; 3] = [1.0, 0.75, -0.25];
const OMEGA: f64 = 2.0;
const END: f64 = 0.5;

fn field(position: [f64; 3], time: f64) -> [f64; 3] {
    let phase = (0..3).map(|ii| K[ii] * position[ii]).sum::<f64>() - OMEGA * time;
    let (s, c) = phase.sin_cos();
    [
        (2.0 * c - 2.0 * s) / 3.0,
        (c + 2.0 * s) / 3.0,
        (-2.0 * c - s) / 3.0,
    ]
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 { 1.0 } else { x.sin() / x }
}

fn area(face: Face) -> f64 {
    WIDTH.iter().product::<f64>() / WIDTH[face.normal as usize]
}

fn exact_flux(face: Face, time: f64) -> Flux<f64> {
    let normal = face.normal as usize;
    let mut center = WIDTH.map(|h| h * 0.5);
    center[normal] = face.at[normal] as f64 * WIDTH[normal];
    let mut integral = field(center, time)[normal];
    for ii in 0..3 {
        if ii != normal {
            integral *= WIDTH[ii] * sinc(K[ii] * WIDTH[ii] * 0.5);
        }
    }
    Flux(integral)
}

fn line_average(edge: Edge, time: f64) -> f64 {
    let along = edge.along as usize;
    let mut center = std::array::from_fn(|ii| edge.at[ii] as f64 * WIDTH[ii]);
    center[along] += WIDTH[along] * 0.5;
    let sample = ideal_emf(edge.along, VELOCITY, field(center, time));
    sample * sinc(K[along] * WIDTH[along] * 0.5)
}

fn trial(steps: usize, time_weight: f64) -> (f64, f64) {
    let dt = END / steps as f64;
    let evolved = |face| {
        (0..steps).fold(exact_flux(face, 0.0), |flux, nn| {
            let time = (nn as f64 + 0.5) * dt;
            advance(face, flux, |edge| {
                let average = line_average(edge, time) * time_weight;
                EdgeIntegral::midpoint(average, WIDTH[edge.along as usize], dt)
            })
        })
    };
    let mut worst: f64 = 0.0;
    for face in boundary([0; 3]).into_iter().flat_map(|(a, b)| [a, b]) {
        let error = (evolved(face).0 - exact_flux(face, END).0) / area(face);
        assert!(error.is_finite());
        worst = worst.max(error.abs());
    }
    let change = outward([0; 3], evolved) - outward([0; 3], |f| exact_flux(f, 0.0));
    (worst, change)
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--cuda") {
        print!("{}", program().cuda_source_kernel("faraday"));
        return;
    }
    println!("steps   worst face mean error   net flux change");
    for steps in [1, 2, 4, 8, 16] {
        let (error, change) = trial(steps, 1.0);
        println!("{steps:5}   {error:20.6e}   {change:.3e}");
    }
    let (error, change) = trial(1, sinc(OMEGA * END * 0.5));
    println!("exact   {error:20.6e}   {change:.3e}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use symbi_ir::{Backend, Cpu, scalarize};

    #[test]
    fn every_edge_appears_once_in_each_direction() {
        let cell = [4, 3, 2];
        let mut counts = HashMap::new();
        for (upper, lower) in boundary(cell) {
            for (face, sign) in [(upper, 1), (lower, -1)] {
                for (positive, negative) in face.boundary() {
                    for (edge, direction) in [(positive, sign), (negative, -sign)] {
                        let pair = counts.entry(edge).or_insert([0, 0]);
                        pair[usize::from(direction > 0)] += 1;
                    }
                }
            }
        }
        assert_eq!(counts.len(), 12);
        for (edge, pair) in counts {
            assert_eq!(pair, [1, 1]);
            let entry = |face: Face| Flux(face.at[face.normal as usize] as f64);
            let updated = |face| advance(face, entry(face), |e| EdgeIntegral(f64::from(e == edge)));
            assert_eq!(outward(cell, updated), 3.0);
        }
    }

    #[test]
    fn the_traced_face_uses_the_right_hand_rule() {
        let trace = program();
        assert_eq!(trace.params(), ["flux", "south", "north", "west", "east"]);
        let law = scalarize(trace.graph(), trace.outputs()[0], "faraday");
        let compiled = symbi_jit::compile(&law).unwrap();
        for (ii, change) in [-1., 1., 1., -1.].into_iter().enumerate() {
            let mut inputs = [7., 0., 0., 0., 0.];
            inputs[ii + 1] = 1.;
            assert_eq!(Cpu.eval_elemental(&law, &inputs)[0], 7. + change);
            let mut output = [f64::NAN];
            compiled.call(&inputs, &mut output);
            assert_eq!(output[0], 7. + change);
        }
    }

    #[test]
    fn the_integrated_emf_translates_all_six_faces() {
        for face in boundary([0; 3]).into_iter().flat_map(|(a, b)| [a, b]) {
            let change = (exact_flux(face, END).0 - exact_flux(face, 0.0).0) / area(face);
            assert!(change.abs() > 0.01, "{face:?} change {change}");
        }
        let weight = sinc(OMEGA * END * 0.5);
        assert!(trial(1, weight).0 < 2e-15);
        let (reversed, change) = trial(1, -weight);
        assert!(reversed > 1.0);
        assert!(change.abs() < 1e-15);
    }

    #[test]
    fn midpoint_converges_at_fixed_time_while_outward_flux_is_invariant() {
        let (mut previous, _) = trial(1, 1.);
        for steps in [2, 4, 8, 16] {
            let (error, change) = trial(steps, 1.);
            assert!((3.99..4.10).contains(&(previous / error)));
            assert!(change.abs() < 1e-15);
            previous = error;
        }
    }

    // a single x face between columns 1 and 2 changes its Riemann solution.
    // all other faces see gas at rest. unit widths give unit areas and volumes.
    const CUT: Face = Face {
        normal: X,
        at: [2, 1, 0],
    };
    const FIELD: [f64; 3] = [0.5, 1.0, 0.0];

    #[derive(Clone, Copy)]
    struct Transfer {
        mass: f64,
        edge: EdgeIntegral<f64>,
    }

    fn solve(vx: f64, dt: f64) -> Transfer {
        use symbi_algebra::{FaceNormal, Normalized};
        use symbi_hydro::{Density, IdealGas, MhdPrim, NewtonianMhd, Pressure, Prim, Tensor, hlle};

        let state = |speed| {
            MhdPrim::new(
                Prim::adiabatic(Density(1.), Tensor::new([speed, 0., 0.]), Pressure(1.)),
                Tensor::new(FIELD),
            )
        };
        let gas = IdealGas { gamma: 5. / 3. };
        let flux = hlle::<f64, 3, _>(
            &NewtonianMhd,
            &gas,
            &state(vx),
            &state(0.),
            &Normalized::axis(0),
            0.,
        );
        // arithmetic mean of four estimates of E_z. only -F_x(B_y) contributes.
        Transfer {
            mass: dt * flux.den(),
            edge: EdgeIntegral::midpoint(-flux.mag()[1] / 4., 1., dt),
        }
    }

    fn cells(columns: std::ops::Range<usize>) -> impl Iterator<Item = [usize; 3]> {
        columns.flat_map(|ii| (0..3).map(move |jj| [ii, jj, 0]))
    }

    type Tile = HashMap<Face, Flux<f64>>;

    fn entry(face: Face) -> Flux<f64> {
        Flux(FIELD[face.normal as usize])
    }

    fn edges(face: Face) -> impl Iterator<Item = Edge> {
        face.boundary().into_iter().flat_map(|(a, b)| [a, b])
    }

    fn incident(edge: Edge) -> bool {
        edge.along == Z && edges(CUT).any(|e| e == edge)
    }

    fn updated(face: Face, transfer: Transfer) -> Flux<f64> {
        advance(face, entry(face), |edge| {
            if incident(edge) {
                transfer.edge
            } else {
                EdgeIntegral(0.)
            }
        })
    }

    fn evaluate(columns: std::ops::Range<usize>, transfer: Transfer) -> Tile {
        cells(columns)
            .flat_map(boundary)
            .flat_map(|(a, b)| [a, b])
            .map(|face| (face, updated(face, transfer)))
            .collect()
    }

    fn repair(tile: &mut Tile, accepted: Transfer) {
        for (&face, flux) in tile {
            if edges(face).any(incident) {
                *flux = updated(face, accepted);
            }
        }
    }

    #[test]
    fn two_locally_closed_tiles_can_disagree_on_a_shared_face() {
        let accepted = solve(1., 0.125);
        let left = evaluate(0..2, accepted);
        let mut right = evaluate(2..5, solve(0., 0.125));
        for cell in cells(0..5) {
            let tile = if cell[0] < 2 { &left } else { &right };
            assert!(outward(cell, |f| tile[&f]).abs() < 1e-15);
        }
        let shared = Face {
            normal: X,
            at: [2, 0, 0],
        };
        assert!(accepted.edge.0.abs() > 0.01);
        assert!((left[&shared].0 - right[&shared].0 + accepted.edge.0).abs() < 1e-15);
        right.insert(shared, left[&shared]);
        let residual = outward([2, 0, 0], |f| right[&f]);
        assert!((residual - accepted.edge.0).abs() < 1e-15);
    }

    #[test]
    fn a_corrected_fan_reaches_both_tiles_and_a_retry_uses_the_entry_flux() {
        let first = solve(-0.5, 0.125);
        let mut left = evaluate(0..2, first);
        let mut right = evaluate(2..5, first);
        for dt in [0.125, 0.0625] {
            let accepted = solve(1., dt);
            assert!(first.mass < 0. && accepted.mass > 0.);
            assert!((accepted.edge.0 + accepted.mass / 4.).abs() < 1e-15);
            repair(&mut left, accepted);
            repair(&mut right, accepted);
            let whole = evaluate(0..5, accepted);
            for (&face, &flux) in left.iter().chain(&right) {
                assert_eq!(flux, whole[&face]);
            }
            // on each side the two y faces receive the same change.
            // the mass and the cell field follow the same accepted fan.
            for (ii, tile, sign) in [(1, &left, -1.), (2, &right, 1.)] {
                let (top, bottom) = boundary([ii, 1, 0])[Y as usize];
                let by = (tile[&top].0 + tile[&bottom].0) * 0.5;
                assert!((by - FIELD[1] - sign * accepted.mass / 4.).abs() < 1e-15);
            }
            // the two equal endpoint corrections cancel on the original face.
            assert_eq!(whole[&CUT], entry(CUT));
            assert_eq!(
                whole
                    .iter()
                    .filter(|&(&face, &flux)| flux != entry(face))
                    .count(),
                6
            );
            for cell in cells(0..5) {
                let tile = if cell[0] < 2 { &left } else { &right };
                assert!(outward(cell, |f| tile[&f]).abs() < 1e-15);
            }
        }
    }
}

#[cfg(test)]
#[path = "constrained_transport/production.rs"]
mod production;
