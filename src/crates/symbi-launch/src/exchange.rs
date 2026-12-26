// =============================================================================
// exchange.rs
//
// assign consecutive fabric transfer ids to the plans in a worker session.
//
// usage:
//  let mut sequence = ExchangeSequence::new(me, table);
//  let root = sequence.place(&plan, &placement, PlanRole::RootState);
// =============================================================================

use symbi_fabric::WorkerId;
use symbi_sim::atlas::{ExchangePlan, Placement};
use symbi_sim::phase_table::PhaseTable;
use symbi_sim::plan_exchange::{PlanExchange, PlanRole};

/// every worker counts the entire plan, including transfers between other peers.
pub struct ExchangeSequence {
    me: WorkerId,
    table: PhaseTable,
    offset: u32,
}

impl ExchangeSequence {
    pub fn new(me: WorkerId, table: PhaseTable) -> Self {
        Self {
            me,
            table,
            offset: 0,
        }
    }

    /// place the plans in the order supplied to the connection.
    pub fn place<'p, const D: usize>(
        &mut self,
        plan: &'p ExchangePlan<D>,
        placement: &'p Placement,
        role: PlanRole,
    ) -> PlanExchange<'p, D> {
        let exchange = PlanExchange::new(plan, placement, self.me, self.table.clone())
            .with_role(role, self.offset);
        self.offset += plan.transfers().count() as u32;
        exchange
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symbi_sim::atlas::FieldSchema;
    use symbi_sim::decomp::{Partition, Topology};

    #[test]
    fn disjoint_owners_agree_on_transfer_ranges_with_optional_plans() {
        let partition = Partition::explicit([36], [vec![8, 19, 26]]).unwrap();
        let placement = Placement::new(3, [0, 1, 0, 2].map(WorkerId).to_vec()).unwrap();
        let compile =
            |schema| ExchangePlan::compile(&partition, &Topology::open(), &schema, 2).unwrap();
        let state = compile(FieldSchema::new().cell("density").cell("energy"));
        let coefficients = compile(FieldSchema::new().cell("coefficient"));
        let table = PhaseTable::flat(2).unwrap();

        for me in [WorkerId(0), WorkerId(1), WorkerId(2)] {
            for traced in [false, true] {
                let mut sequence = ExchangeSequence::new(me, table.clone());
                let root = sequence.place(&state, &placement, PlanRole::RootState);
                assert_eq!(root.id_offset(), 0);
                let mut expected = root.lens().len() as u32;
                assert!(expected > 0);
                if traced {
                    let extra =
                        sequence.place(&coefficients, &placement, PlanRole::TracerCoefficients);
                    assert_eq!(extra.role(), PlanRole::TracerCoefficients);
                    assert_eq!(extra.id_offset(), expected);
                    assert!(!extra.lens().is_empty());
                    expected += extra.lens().len() as u32;
                }
                let closure = sequence.place(&coefficients, &placement, PlanRole::Closure);
                assert_eq!(closure.role(), PlanRole::Closure);
                assert_eq!(closure.id_offset(), expected);
                assert_eq!(closure.table().digest(), table.digest());
            }
        }
    }
}
