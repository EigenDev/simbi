// =============================================================================
// ghost.rs
//
// partition a prolonged parent parabola in time at its limiter events.
// the five parent rows and the column through their children use the
// same monotone half-cell average.
//
// usage:
//   split each fine PLM stencil at the knots of its ghost trajectories.
// =============================================================================
use super::{
    fan::Nodes,
    mesh::Mesh,
    panels::{quadratic, roots},
};
use std::ops::{Add, Mul, Sub};
use symbi_sim::distributed_checkpoint::BlockScalar;

#[derive(Clone, Copy)]
struct Curve([f64; 3]);

impl Add for Curve {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self(std::array::from_fn(|kk| self.0[kk] + rhs.0[kk]))
    }
}
impl Sub for Curve {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self(std::array::from_fn(|kk| self.0[kk] - rhs.0[kk]))
    }
}
impl Mul<f64> for Curve {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self(self.0.map(|x| x * rhs))
    }
}
struct Interval {
    start: f64,
    end: f64,
    cuts: Vec<f64>,
}
impl Interval {
    fn positive(&mut self, line: Curve) -> bool {
        self.cuts.clear();
        roots(line.0, &mut self.cuts);
        for &t in &self.cuts {
            if t > self.start && t < self.end {
                self.end = t;
            }
        }
        // a double root can land exactly on the midpoint. the sign
        // elsewhere in the open interval decides the outgoing branch.
        let mid = 0.5 * (self.start + self.end);
        let value = quadratic(line.0, mid);
        if value == 0. {
            quadratic(line.0, 0.5 * (self.start + mid)) > 0.
        } else {
            value > 0.
        }
    }

    fn clamp(&mut self, raw: Curve, a: Curve, b: Curve) -> Curve {
        let (low, high) = if self.positive(b - a) { (a, b) } else { (b, a) };
        if self.positive(low - raw) {
            low
        } else if self.positive(raw - high) {
            high
        } else {
            raw
        }
    }

    /// for a half cell the integrated parabola is the mean plus or
    /// minus a quarter of its limited interface jump. flatten extrema,
    /// then cap either interface departure at twice the other.
    fn half(&mut self, [a, b, c, d, e]: [Curve; 5], parity: usize) -> Curve {
        let left = self.clamp(((b + c) * 7.0 - (a + d)) * (1.0 / 12.0), b, c);
        let right = self.clamp(((c + d) * 7.0 - (b + e)) * (1.0 / 12.0), c, d);
        let l = c - left;
        let r = right - c;
        let rising = self.positive(l);
        if rising != self.positive(r) {
            return c;
        }
        let jump = if self.positive(l - r * 2.0) == rising {
            r * 3.0
        } else if self.positive(r - l * 2.0) == rising {
            l * 3.0
        } else {
            l + r
        };
        c + jump * if parity == 0 { -0.25 } else { 0.25 }
    }
}

#[derive(Default)]
pub(super) struct Ghosts(std::collections::HashMap<usize, Ghost>);

#[derive(Default)]
pub(super) struct Ghost {
    parts: [Vec<(f64, Curve)>; 8],
}

impl Ghost {
    pub fn sample(&self, t: f64) -> super::Primitive {
        self.parts
            .each_ref()
            .map(|p| quadratic(p[p.partition_point(|(r, _)| *r < t)].1.0, t))
    }
    pub fn cuts(&self, cuts: &mut Vec<f64>) {
        for p in &self.parts {
            cuts.extend(p.iter().take(p.len() - 1).map(|v| v.0));
        }
    }
}

impl Ghosts {
    pub fn get(&self, ii: usize) -> Option<&Ghost> {
        self.0.get(&ii)
    }
    // the parent chord is affine in time. limiting its prolongation
    // introduces knots even on the provisional pass.
    pub fn chord<Sc: BlockScalar>(
        parent: Mesh,
        nodes: [&Nodes<impl symbi_xpu::MemorySpace, Sc>; 2],
        mesh: Mesh,
        sites: impl Iterator<Item = usize>,
    ) -> Self {
        Self::from_stencil(parent, mesh, sites, |ii, kk| {
            let a = nodes[0][ii].q[kk].to_f64();
            let b = nodes[1][ii].q[kk].to_f64();
            [a, 0.5 * (a + b), b]
        })
    }

    pub fn build<Sc: BlockScalar>(
        parent: Mesh,
        nodes: [&Nodes<impl symbi_xpu::MemorySpace, Sc>; 3],
        mesh: Mesh,
    ) -> Self {
        Self::from_stencil(parent, mesh, 0..mesh.size, |ii, kk| {
            nodes.map(|node| node[ii].q[kk].to_f64())
        })
    }

    pub(super) fn from_stencil(
        parent: Mesh,
        mesh: Mesh,
        sites: impl Iterator<Item = usize>,
        samples: impl Fn(usize, usize) -> [f64; 3],
    ) -> Self {
        let mut traces = std::collections::HashMap::new();
        let mut span = Interval {
            start: 0.,
            end: 1.,
            cuts: Vec::new(),
        };
        for ii in sites {
            if mesh.interior(ii) {
                continue;
            }
            let c = mesh.cell(ii);
            let base = c.map(|x| x.div_euclid(2) - 2);
            let [x, y] = c.map(|x| x.rem_euclid(2) as usize);
            let ids: [[usize; 5]; 5] = std::array::from_fn(|jj| {
                std::array::from_fn(|kk| {
                    parent.index([base[0] + kk as isize, base[1] + jj as isize])
                })
            });
            let mut ghost = Ghost::default();
            for (kk, p) in ghost.parts.iter_mut().enumerate() {
                let stencil = ids.map(|row| row.map(|jj| Curve(samples(jj, kk))));
                span.start = 0.;
                while span.start < 1. {
                    span.end = 1.;
                    let rows = stencil.map(|row| span.half(row, x));
                    let line = span.half(rows, y);
                    if let Some(last) = p.last_mut().filter(|v| v.1.0 == line.0) {
                        last.0 = span.end;
                    } else {
                        p.push((span.end, line));
                    }
                    span.start = span.end;
                }
            }
            if ghost.parts.iter().any(|p| p.len() > 1) {
                traces.insert(ii, ghost);
            }
        }
        Self(traces)
    }
}

#[cfg(test)]
mod tests {
    use super::super::fan::Point;
    use super::*;
    use symbi_algebra::{Domain, Space};
    use symbi_grid::Field;
    use symbi_refinement::refinement::{ProlongOrder, transfer::prolong_field};
    use symbi_xpu::HostMemory;

    #[test]
    fn crossing_twice_selects_three_sectors() {
        let mut span = Interval {
            start: 0.,
            end: 1.,
            cuts: Vec::new(),
        };
        assert!(span.positive(Curve([1., 0., 1.])));
        assert_eq!(span.end, 1.);
        for (positive, stop) in [(true, 0.25), (false, 0.75), (true, 1.)] {
            span.end = 1.;
            assert_eq!(span.positive(Curve([3., -1., 3.])), positive);
            assert_eq!(span.end, stop);
            span.start = stop;
        }
    }

    #[test]
    fn piecewise_ghosts_match_the_production_ppm_kernel_between_nodes() {
        let square =
            |lo, hi| Domain::new([Space { name: "i", lo, hi }, Space { name: "j", lo, hi }]);
        let domain = square(0, 10);
        let halo = square(4, 16);
        let parent = Mesh::from_domain(&domain, false);
        let child = Mesh::from_domain(&square(6, 14), true);
        for bend in [0., 0.03125] {
            let f = |[ii, jj]: [isize; 2], t: f64| {
                let x = ii as f64 - 4.;
                let y = jj as f64 - 5.;
                2. + (x + 0.5 * y) * (t - 0.25) * (t - 0.75)
                    + 0.03125 * x * y
                    + bend * (x * x - y * y)
            };
            let rows = [0., 0.5, 1.].map(|t| {
                (0..parent.size)
                    .map(|ii| Point {
                        q: [f(parent.cell(ii), t); 8],
                        b: [0.; 2],
                        w: [[0.; 2]; 2],
                    })
                    .collect::<Vec<_>>()
            });
            let rows = rows.map(Nodes::<HostMemory>::all);
            let ghosts = Ghosts::build(parent, rows.each_ref(), child);
            let src = Field::<f64, 2, HostMemory>::zeros(&domain).unwrap();
            let dst = Field::zeros(&halo).unwrap();
            let samples = [0., 0.5, 1.].map(|t| {
                for c in domain.iter() {
                    src.set(c, f(c, t));
                }
                prolong_field(&src, &src, &dst, &halo, ProlongOrder::Ppm, 1.);
                (0..child.size)
                    .map(|ii| *dst.at(child.cell(ii)))
                    .collect::<Vec<_>>()
            });
            let mut parities = [[0; 2]; 2];
            for step in 0..=32 {
                let t = step as f64 / 32.;
                for c in domain.iter() {
                    src.set(c, f(c, t));
                }
                prolong_field(&src, &src, &dst, &halo, ProlongOrder::Ppm, 1.);
                for ii in 0..child.size {
                    if child.interior(ii) {
                        continue;
                    }
                    let c = child.cell(ii);
                    let a = if let Some(g) = ghosts.get(ii) {
                        parities[c[0] as usize % 2][c[1] as usize % 2] += 1;
                        g.sample(t)[0]
                    } else {
                        quadratic(samples.each_ref().map(|row| row[ii]), t)
                    };
                    let b = *dst.at(c);
                    assert!((a - b).abs() < 64. * f64::EPSILON, "{c:?} {t}: {a} vs {b}");
                }
            }
            if bend > 0. {
                assert!(parities.into_iter().flatten().all(|n| n > 0));
            }
        }
    }
}
