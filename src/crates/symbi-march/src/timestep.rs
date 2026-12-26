// =============================================================================
// timestep.rs
//
// validate root-step candidates, reduce their minimum and apply time limits.
// a subcycling level supplies its candidate in root-step units.
//
// usage:
//  let agreed = local_timestep(candidates, max_dt, remaining)?;
// =============================================================================

/// a raw timestep candidate that cannot advance a march: its position among the candidates the
/// caller passed (the caller maps it to its tile, level or worker) and its value, NaN, infinite or
/// non-positive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InvalidCandidate {
    pub index: usize,
    pub value: f64,
}

/// the root timestep a march agreed on: the step after the final-time and user caps, and the raw
/// cfl minimum it came from, before any cap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AgreedTimestep {
    pub dt: f64,
    pub raw: f64,
}

/// why a march agreed no timestep: a candidate it cannot step on, or the collective reducing the
/// candidates across workers failed.
#[derive(Debug)]
pub enum TimestepFailure<E> {
    Invalid(InvalidCandidate),
    Collective(E),
}

/// the minimum over local candidates, or the first invalid estimate in
/// traversal order. a worker votes on validity before reducing the minimum.
pub fn minimum_candidate(
    candidates: impl IntoIterator<Item = f64>,
) -> Result<f64, InvalidCandidate> {
    let mut minimum = f64::INFINITY;
    for (index, value) in candidates.into_iter().enumerate() {
        if !value.is_finite() || value <= 0.0 {
            return Err(InvalidCandidate { index, value });
        }
        minimum = minimum.min(value);
    }
    if minimum.is_infinite() {
        return Err(InvalidCandidate {
            index: 0,
            value: minimum,
        });
    }
    Ok(minimum)
}

impl AgreedTimestep {
    /// apply the final-time and user caps to the validated global minimum.
    pub fn capped(raw: f64, max_dt: f64, remaining: f64) -> Self {
        debug_assert!(
            remaining > 0.0,
            "a march agrees a timestep only before its final time: remaining {remaining:e}"
        );
        let dt = raw.min(remaining);
        let dt = if max_dt > 0.0 { dt.min(max_dt) } else { dt };
        Self { dt, raw }
    }
}

/// agree across all candidates held in one process.
pub fn local_timestep(
    candidates: impl IntoIterator<Item = f64>,
    max_dt: f64,
    remaining: f64,
) -> Result<AgreedTimestep, InvalidCandidate> {
    let raw = minimum_candidate(candidates)?;
    Ok(AgreedTimestep::capped(raw, max_dt, remaining))
}

/// a reduction receives the validated, uncapped local minimum. all ranks
/// apply the same caps after the reduction.
pub fn agree_timestep<E>(
    candidates: impl IntoIterator<Item = f64>,
    max_dt: f64,
    remaining: f64,
    reduce_min: impl FnOnce(f64) -> Result<f64, E>,
) -> Result<AgreedTimestep, TimestepFailure<E>> {
    let local = minimum_candidate(candidates).map_err(TimestepFailure::Invalid)?;
    let raw = reduce_min(local).map_err(TimestepFailure::Collective)?;
    Ok(AgreedTimestep::capped(raw, max_dt, remaining))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_invalid_entry_wins_before_caps_and_before_any_reduction() {
        for invalid in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut visited = 0;
            let candidates = [0.5, 0.25, invalid, -2.0]
                .into_iter()
                .inspect(|_| visited += 1);
            let bad = local_timestep(candidates, 0.125, 0.0625).unwrap_err();
            assert_eq!(visited, 3);
            assert_eq!(bad.index, 2);
            assert_eq!(bad.value.to_bits(), invalid.to_bits());
            let result = agree_timestep([0.25, invalid], 0.125, 0.0625, |_| -> Result<f64, ()> {
                panic!("a failed estimate reached the reduction")
            });
            assert!(matches!(result, Err(TimestepFailure::Invalid(_))));
        }
        assert_eq!(
            minimum_candidate([]),
            Err(InvalidCandidate {
                index: 0,
                value: f64::INFINITY
            })
        );
    }

    #[test]
    fn the_collective_sees_the_uncapped_local_minimum() {
        let local = [0.5, 0.25, 0.375];
        for (cap, remaining, expected) in [
            (0.0, 1.0, 0.125),
            (0.0625, 1.0, 0.0625),
            (0.0625, 0.03125, 0.03125),
        ] {
            let agreed = agree_timestep(local, cap, remaining, |raw| {
                assert_eq!(raw, 0.25);
                Ok::<_, ()>(0.125)
            })
            .unwrap();
            assert_eq!(
                agreed,
                AgreedTimestep {
                    raw: 0.125,
                    dt: expected
                }
            );
            assert_eq!(
                local_timestep([0.125, 0.5], cap, remaining).unwrap(),
                agreed
            );
        }
        let lost = agree_timestep(local, 0.0, 1.0, |_| Err("lost peer"));
        assert!(matches!(
            lost,
            Err(TimestepFailure::Collective("lost peer"))
        ));
    }
}
