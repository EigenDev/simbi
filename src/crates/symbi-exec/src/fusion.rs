// =============================================================================
// fusion.rs
//
// choose between equivalent execution plans for one launch configuration.
// usage:
//   let plan = select(separate, candidate, rounds, time_on_scratch);
// =============================================================================

use std::time::Duration;

/// select a prevalidated candidate for this workload, target and execution policy.
/// the caller times equal work on disposable state and waits for completion.
/// reuse the returned plan while the launch configuration stays fixed.
///
/// each round times both launch orders. count a win only when the slower fused
/// sample beats the faster separate sample. a strict majority favors fusion.
/// a missing candidate, unresolved clock or tie preserves separate execution.
pub fn select<Plan: Copy>(
    separate: Plan,
    candidate: Option<Plan>,
    rounds: usize,
    mut measure: impl FnMut(Plan) -> Duration,
) -> Plan {
    let Some(fused) = candidate else {
        return separate;
    };
    let mut wins = 0;
    for _ in 0..rounds {
        let first = measure(separate);
        let second = measure(fused);
        let third = measure(fused);
        let last = measure(separate);
        if [first, second, third, last].contains(&Duration::ZERO) {
            return separate;
        }
        if second.max(third) < first.min(last) {
            wins += 1;
        }
    }
    if wins > rounds / 2 { fused } else { separate }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Plan {
        Separate,
        Fused,
    }
    use Plan::*;

    fn choose(times: &[[u64; 4]]) -> Plan {
        let mut samples = times.iter().flatten();
        let mut order = Vec::new();
        let selected = select(Separate, Some(Fused), times.len(), |plan| {
            order.push(plan);
            Duration::from_nanos(*samples.next().unwrap())
        });
        assert_eq!(
            order,
            [Separate, Fused, Fused, Separate].repeat(times.len())
        );
        selected
    }

    #[test]
    fn absent_candidate_or_empty_calibration_preserves_separate_launches() {
        assert_eq!(select(Separate, None, 10, |_| unreachable!()), Separate);
        assert_eq!(choose(&[]), Separate);
    }

    #[test]
    fn select_only_a_repeatable_win_in_both_orders() {
        let win = [100, 95, 98, 99];
        let loss = [80, 105, 99, 93];
        assert_eq!(choose(&[win, loss, win]), Fused);
        assert_eq!(choose(&[loss, win, loss]), Separate);
        assert_eq!(choose(&[win, loss]), Separate);
        assert_eq!(choose(&[[100, 100, 100, 100]]), Separate);
        assert_eq!(choose(&[[120, 80, 120, 80]]), Separate);
        assert_eq!(choose(&[[120, 110, 90, 100]]), Separate);
        assert_eq!(choose(&[win, win, [100, 0, 1, 100]]), Separate);
    }
}
