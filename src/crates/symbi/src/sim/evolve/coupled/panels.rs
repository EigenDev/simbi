// =============================================================================
// panels.rs
// exact prefixes of piecewise quadratic fan data and their time averages.
// usage: reconstruct values on the incident faces at a common corner time.
// =============================================================================
use super::Pair;
type Triple = [f64; 3];

fn coefficients([a, m, b]: Triple) -> Triple {
    let c = 2. * ((b - m) - (m - a));
    [a, (b - a) - c, c]
}
pub(super) fn quadratic(v: Triple, z: f64) -> f64 {
    let [a, b, c] = coefficients(v);
    a + z * (b + z * c)
}
pub(super) fn roots(v: Triple, cuts: &mut Vec<f64>) {
    let [a, b, c] = coefficients(v);
    let mut put = |t: f64| {
        if t > 0. && t < 1. {
            cuts.push(t)
        }
    };
    if c == 0. {
        if b != 0. {
            put(-a / b);
        }
        return;
    }
    let disc = b * b - 4. * a * c;
    if disc <= 0. {
        return;
    }
    let q = -0.5 * (b + disc.sqrt().copysign(b));
    put(q / c);
    put(a / q);
}
pub(super) fn sector_cuts(samples: [Pair; 3], cuts: &mut Vec<f64>) {
    let [a, b] = [0, 1].map(|ii| samples.map(|v| v[ii]));
    let edge = |x: Triple, y: Triple| std::array::from_fn(|ii| 2. * x[ii] - y[ii]);
    for line in [a, b, edge(a, b), edge(b, a)] {
        roots(line, cuts);
    }
}
pub(super) fn sorted(cuts: &mut Vec<f64>) {
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();
}
pub(super) fn interpolate<const W: usize>(v: [[f64; W]; 3], t: f64) -> [f64; W] {
    if t == 0. {
        return v[0];
    }
    if t == 1. {
        return v[2];
    }
    if t == 0.5 {
        return v[1];
    }
    std::array::from_fn(|ii| quadratic(v.map(|s| s[ii]), t))
}
// each polynomial stores the two antiderivatives at its left boundary.
// the second integral measures the mean state up to a limiter switch.
struct Piece<const W: usize> {
    l: f64,
    r: f64,
    start: [f64; W],
    first: [f64; W],
    samples: [[f64; W]; 3],
}
impl<const W: usize> Piece<W> {
    fn prefix(&self, t: f64) -> ([f64; W], [f64; W]) {
        let w = t - self.l;
        let z = w / (self.r - self.l);
        let mut u = self.start;
        let mut v = self.first;
        for ii in 0..W {
            let [a, b, c] = coefficients(self.samples.map(|x| x[ii]));
            u[ii] += w * (a + z * (b / 2. + z * c / 3.));
            v[ii] += w * (self.start[ii] + w * (a / 2. + z * (b / 6. + z * c / 12.)));
        }
        (u, v)
    }
}
/// ordered evaluation points for a continuous face or a piecewise corner.
/// a closed panel reuses its left sample from the preceding right endpoint.
#[derive(Clone, Copy)]
pub(super) enum Rule {
    Closed,
    Open,
}
impl Rule {
    pub fn times(self, cuts: &[f64]) -> impl Iterator<Item = f64> + '_ {
        let mut left = 0.;
        std::iter::once(0.).chain(cuts.iter().copied().chain([1.]).flat_map(move |right| {
            let mid = (left + right) * 0.5;
            let offset = (right - left) * 0.5 * 0.6f64.sqrt();
            left = right;
            match self {
                Self::Closed => [Some(mid), Some(right), None],
                Self::Open => [Some(mid - offset), Some(mid), Some(mid + offset)],
            }
            .into_iter()
            .flatten()
        }))
    }
}
pub(super) struct Trace<const W: usize> {
    parts: Vec<Piece<W>>,
    base: [f64; W],
    mean: [f64; W],
    a: [f64; W],
    b: [f64; W],
    pub(super) add: [f64; W],
}
impl<const W: usize> Trace<W> {
    #[cfg(test)]
    pub(super) fn integrate(
        cuts: &[f64],
        f: impl Fn(f64) -> Option<[f64; W]>,
        open: bool,
    ) -> Option<Self> {
        let rule = if open { Rule::Open } else { Rule::Closed };
        let values = rule.times(cuts).map(f).collect::<Option<Vec<_>>>()?;
        Self::from_samples(cuts, rule, &mut values.into_iter())
    }

    pub(super) fn from_samples(
        cuts: &[f64],
        rule: Rule,
        values: &mut impl Iterator<Item = [f64; W]>,
    ) -> Option<Self> {
        let mut parts = Vec::with_capacity(cuts.len() + 1);
        let base = values.next()?;
        let mut start = [0.; W];
        let mut first = start;
        let mut l = 0.;
        let mut left = start;
        let mut delta = || {
            let v = values.next()?;
            Some(std::array::from_fn(|ii| v[ii] - base[ii]))
        };
        for r in cuts.iter().copied().chain([1.]) {
            assert!(r > l && r <= 1.);
            let samples = if matches!(rule, Rule::Open) {
                // the three interior Gauss samples preserve the integral and first moment.
                let c = 0.6f64.sqrt();
                let [a, b, d] = [delta()?, delta()?, delta()?];
                let edge = |sign: f64| {
                    std::array::from_fn(|kk| {
                        b[kk]
                            + ((a[kk] - b[kk]) + (d[kk] - b[kk])) / (2. * c * c)
                            + sign * (d[kk] - a[kk]) / (2. * c)
                    })
                };
                [edge(-1.), b, edge(1.)]
            } else {
                [left, delta()?, delta()?]
            };
            let p = Piece {
                l,
                r,
                start,
                first,
                samples,
            };
            (start, first) = p.prefix(r);
            parts.push(p);
            left = samples[2];
            l = r;
        }
        Some(Self::from_parts(base, parts, start, first, [0.; W]))
    }
    fn from_parts(
        base: [f64; W],
        parts: Vec<Piece<W>>,
        start: [f64; W],
        first: [f64; W],
        add: [f64; W],
    ) -> Self {
        // match both the final integral and the mean of the cumulative path.
        let a = std::array::from_fn(|ii| 6. * first[ii] - 2. * start[ii]);
        let b = std::array::from_fn(|ii| 3. * start[ii] - 6. * first[ii]);
        Self {
            parts,
            base,
            mean: std::array::from_fn(|ii| base[ii] + start[ii]),
            a,
            b,
            add,
        }
    }

    // successive right endpoints and nodal departures determine both
    // prefix integrals. rebuild them in the original order on the reader.
    pub(super) fn word_count(&self) -> usize {
        2 * W + (1 + 3 * W) * self.parts.len()
    }

    pub(super) fn words(&self) -> impl Iterator<Item = u64> + '_ {
        self.base
            .iter()
            .chain(&self.add)
            .copied()
            .chain(self.parts.iter().flat_map(|part| {
                std::iter::once(part.r).chain(part.samples.as_flattened().iter().copied())
            }))
            .map(f64::to_bits)
    }

    pub(super) fn from_words(words: &[u64]) -> Option<Self> {
        let data = words.get(2 * W..)?;
        if data.is_empty() || data.len() % (1 + 3 * W) != 0 {
            return None;
        }
        let read = |offset: usize| std::array::from_fn(|kk| f64::from_bits(words[offset + kk]));
        let mut start = [0.; W];
        let mut first = start;
        let mut l = 0.;
        let mut parts = Vec::with_capacity(data.len() / (1 + 3 * W));
        for row in data.chunks_exact(1 + 3 * W) {
            let r = f64::from_bits(row[0]);
            if !(l < r && r <= 1.) {
                return None;
            }
            let samples = std::array::from_fn(|ii| {
                std::array::from_fn(|kk| f64::from_bits(row[1 + ii * W + kk]))
            });
            let part = Piece {
                l,
                r,
                start,
                first,
                samples,
            };
            (start, first) = part.prefix(r);
            parts.push(part);
            l = r;
        }
        (l == 1.).then(|| Self::from_parts(read(0), parts, start, first, read(W)))
    }

    pub(super) fn breaks(&self) -> impl Iterator<Item = f64> + '_ {
        self.parts.iter().skip(1).map(|part| part.l)
    }

    pub(super) fn at(&self, t: f64) -> [f64; W] {
        let p = &self.parts[self.parts.partition_point(|p| p.r < t)];
        let v = interpolate(p.samples, (t - p.l) / (p.r - p.l));
        std::array::from_fn(|ii| self.base[ii] + v[ii] + self.add[ii])
    }
    pub(super) fn get(&self, time: Time) -> [f64; W] {
        match time {
            Time::Full => std::array::from_fn(|ii| self.mean[ii] + self.add[ii]),
            Time::Mid => std::array::from_fn(|ii| {
                0.5 * (self.base[ii] + self.a[ii] + self.add[ii]) + 0.25 * self.b[ii]
            }),
            Time::Error(t) => {
                let p = &self.parts[self.parts.partition_point(|p| p.r < t)];
                let (_, moment) = p.prefix(t);
                std::array::from_fn(|ii| {
                    moment[ii] - t * t * (self.a[ii] * 0.5 + t * self.b[ii] / 3.)
                })
            }
        }
    }
}
#[derive(Clone, Copy)]
pub(super) enum Time {
    Mid,
    Full,
    Error(f64),
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exchanged_trace_preserves_knots_values_and_prefixes() {
        for open in [false, true] {
            let mut trace = Trace::integrate(
                &[0.125, 0.375, 0.625],
                |t| Some([(t + 0.3).sin(), -0.7 * t * t]),
                open,
            )
            .unwrap();
            trace.add = [0.25, -0.5];
            let words: Vec<_> = trace.words().collect();
            assert_eq!(words.len(), trace.word_count());
            assert!(Trace::<2>::from_words(&words[1..]).is_none());
            let copy = Trace::from_words(&words).unwrap();
            assert!(copy.breaks().eq(trace.breaks()));
            for ii in 0..=32 {
                let t = ii as f64 / 32.;
                assert_eq!(copy.at(t).map(f64::to_bits), trace.at(t).map(f64::to_bits));
                for time in [Time::Mid, Time::Full, Time::Error(t)] {
                    assert_eq!(
                        copy.get(time).map(f64::to_bits),
                        trace.get(time).map(f64::to_bits)
                    );
                }
            }
        }
    }
    #[test]
    fn roots_include_both_switches_and_exclude_tangencies() {
        let mut cuts = Vec::new();
        roots([3., -1., 3.], &mut cuts);
        roots([1., 0., 1.], &mut cuts);
        roots([0., 1., 0.], &mut cuts);
        sorted(&mut cuts);
        assert_eq!(cuts, vec![0.25, 0.75]);
    }
    #[test]
    fn the_two_prefix_integrals_reproduce_quadratic_flux() {
        for open in [false, true] {
            let trace =
                Trace::integrate(&[0.125, 0.5, 0.75], |t| Some([1. + 6. * t * t]), open).unwrap();
            assert!((trace.get(Time::Full)[0] - 3.).abs() < 1e-14);
            // the affine projection of 1+6t^2 is 6t. the integrated
            // difference of their prefixes is t^2 (1-t)^2 / 2.
            assert!((trace.get(Time::Mid)[0] - 0.75).abs() < 1e-14);
            for t in [0., 0.1, 0.125, 0.5, 0.7, 1.] {
                assert!((trace.at(t)[0] - (1. + 6. * t * t)).abs() < 1e-14);
                assert!(
                    (trace.get(Time::Error(t))[0] - 0.5 * t * t * (1. - t) * (1. - t)).abs()
                        < 1e-14
                );
            }
        }
    }
}
