// =============================================================================
// fault.rs
//
// select the validation faults addressed to one worker in a launch.
//
// usage:
//  let fault = LaunchFault::from_env(worker)?;
// =============================================================================

/// a fault a validation run asks one worker to produce, from `SIMBI_FABRIC_INJECT`:
/// `reject:WORKER:STEP:STAGE` reports a stage rejection, `bad_cfl:WORKER:STEP` reports an
/// invalid timestep candidate, `exit:WORKER:STEP` ends the process after that step as a lost
/// node would, `face:WORKER:STEP` moves one of that worker's shared-face copies by a unit in
/// the last place after that step so the next audit names it, `hold:WORKER:STEP:STAGE:MILLIS`
/// holds that worker ahead of that stage's halo exchange, so its strips and grants reach its
/// peers that late, and every worker reports when it entered and completed that exchange.
/// `trouble:STEP:STAGE:I:J[:K]` names a global cell and no worker: whichever worker
/// holds the cell raises its troubled flag at that stage, so the same value drives a run on
/// any partition. `reject_level:WORKER:STEP:LEVEL:SUBSTEP:STAGE` rejects a stage of a refined
/// level on that worker's tiles holding the level, the substeps counted across the root step; an
/// in-process tiled run takes it as worker 0 and refuses the other faults.
/// `nested_contribution:WORKER:STEP:LEVEL:PATH:STAGE:dup|drop` lists that worker's sends of the
/// nested level's flux contributions twice, or none, at that stage of the level's substep `PATH`
/// on the first attempt: the exactly-once rule ends the session.
/// `cap:STEP:BITS` caps the agreed timestep of that step at the f64 of those bits on every
/// worker, the clean control of a rejection. `precision:WORKER` has that worker hold its fields
/// in the precision the run's other workers do not, so the session parts at the handshake.
/// unset, every worker runs clean.
#[derive(Default)]
pub struct LaunchFault {
    pub injection: symbi_sim::worker::Injection,
    pub exit_after: Option<u64>,
    /// after this step, this worker's opening copy of one shared face is moved by one unit in
    /// the last place: the next interface audit must name it
    pub perturb_face_after: Option<u64>,
    /// a rejection of a refined level's stage on this worker's tiles: (step, level, substep, stage)
    pub level_rejection: Option<(u64, usize, u64, usize)>,
    /// a staging fault in this worker's nested flux contributions: (step, level, path, stage, fault)
    pub nested_contribution: Option<(u64, u8, u32, usize, symbi_sim::plan_exchange::StagingFault)>,
    /// the device binding this worker reports in place of its own: a gpu at this pci address on
    /// this host, or on a host named for the worker when the flag is set
    pub device_binding: Option<(bool, String)>,
    /// this worker holds its fields in the precision the run's other workers do not
    pub other_precision: bool,
}

impl LaunchFault {
    pub fn from_env(me: usize) -> Result<Self, String> {
        Self::from_spec(std::env::var("SIMBI_FABRIC_INJECT").ok().as_deref(), me)
    }

    /// the faults `spec` (the variable's value, absent when unset) names for worker `me`
    fn from_spec(spec: Option<&str>, me: usize) -> Result<Self, String> {
        let Some(spec) = spec else {
            return Ok(Self::default());
        };
        let parts: Vec<&str> = spec.split(':').collect();
        let number = |i: usize| -> Result<u64, String> {
            parts
                .get(i)
                .and_then(|p| p.parse::<u64>().ok())
                .ok_or_else(|| format!("SIMBI_FABRIC_INJECT='{spec}': field {i} is not a number"))
        };
        let mut fault = Self::default();
        if parts[0] == "cap" {
            // cap:STEP:BITS, on every worker alike
            fault.injection.cap_dt_at = Some((number(1)?, number(2)?));
            return Ok(fault);
        }
        if parts[0] == "device" {
            // device:shared:PCI or device:hosts:PCI, on every worker alike: one pci address on
            // this host for every worker, or on a host of each worker's own
            let distinct = match parts.get(1).copied() {
                Some("shared") => false,
                Some("hosts") => true,
                _ => {
                    return Err(format!(
                        "SIMBI_FABRIC_INJECT='{spec}': field 1 is neither shared nor hosts"
                    ));
                }
            };
            let pci = parts.get(2..).map(|p| p.join(":")).unwrap_or_default();
            if pci.is_empty() {
                return Err(format!("SIMBI_FABRIC_INJECT='{spec}': no pci address"));
            }
            fault.device_binding = Some((distinct, pci));
            return Ok(fault);
        }
        if parts[0] == "trouble" {
            // trouble:STEP:STAGE:I:J[:K], the third cell index absent on a plane
            let k = if parts.len() > 5 {
                number(5)? as isize
            } else {
                0
            };
            fault.injection.trouble_at = Some((
                number(1)?,
                number(2)? as usize,
                [number(3)? as isize, number(4)? as isize, k],
            ));
            return Ok(fault);
        }
        if parts[0] == "precision" {
            fault.other_precision = number(1)? as usize == me;
            return Ok(fault);
        }
        fault.injection.rejection_armed = parts[0] == "reject";
        if parts[0] == "hold" {
            // every worker times the exchange one of them is held ahead of
            fault.injection.time_exchange_at = Some((number(2)?, number(3)? as usize));
            number(4)?;
        }
        if number(1)? as usize != me {
            match parts[0] {
                "reject"
                | "reject_level"
                | "bad_cfl"
                | "exit"
                | "face"
                | "hold"
                | "nested_contribution" => return Ok(fault),
                other => return Err(format!("SIMBI_FABRIC_INJECT: unknown fault '{other}'")),
            }
        }
        match parts[0] {
            "reject" => fault.injection.reject_at = vec![(number(2)?, number(3)? as usize)],
            "reject_level" => {
                fault.level_rejection = Some((
                    number(2)?,
                    number(3)? as usize,
                    number(4)?,
                    number(5)? as usize,
                ))
            }
            "nested_contribution" => {
                let kind = match parts.get(6).copied() {
                    Some("dup") => symbi_sim::plan_exchange::StagingFault::Duplicate,
                    Some("drop") => symbi_sim::plan_exchange::StagingFault::Drop,
                    _ => {
                        return Err(format!(
                            "SIMBI_FABRIC_INJECT='{spec}': field 6 is neither dup nor drop"
                        ));
                    }
                };
                fault.nested_contribution = Some((
                    number(2)?,
                    number(3)? as u8,
                    number(4)? as u32,
                    number(5)? as usize,
                    kind,
                ));
            }
            "bad_cfl" => fault.injection.invalid_cfl_at = Some(number(2)?),
            "exit" => fault.exit_after = Some(number(2)?),
            "face" => fault.perturb_face_after = Some(number(2)?),
            "hold" => {
                fault.injection.hold_before_exchange = Some((
                    number(2)?,
                    number(3)? as usize,
                    std::time::Duration::from_millis(number(4)?),
                ))
            }
            other => return Err(format!("SIMBI_FABRIC_INJECT: unknown fault '{other}'")),
        }
        Ok(fault)
    }
}

#[cfg(test)]
mod launch_fault_tests {
    use super::LaunchFault;

    /// unset, the variable activates nothing: every fault of the launch, the in-process tiled run
    /// and the refined workers is absent, so an ordinary run takes no injected act
    #[test]
    fn a_forced_rejection_arms_every_worker_and_rejects_on_the_named_one() {
        for me in [0, 1, 2] {
            let f = LaunchFault::from_spec(Some("reject:1:3:0"), me).expect("the spec parses");
            assert!(f.injection.rejection_armed, "worker {me} is unarmed");
            assert_eq!(f.injection.reject_at.is_empty(), me != 1, "worker {me}");
        }
        assert!(
            !LaunchFault::from_spec(None, 0)
                .expect("an absent variable parses")
                .injection
                .rejection_armed
        );
    }

    #[test]
    fn an_unset_injection_variable_activates_no_fault() {
        for me in [0, 1, 7] {
            let f = LaunchFault::from_spec(None, me).expect("an absent variable parses");
            let i = &f.injection;
            assert!(
                i.reject_at.is_empty()
                    && i.cap_dt_at.is_none()
                    && i.invalid_cfl_at.is_none()
                    && i.trouble_at.is_none()
            );
            assert!(
                i.hold_before_guard.is_none()
                    && !i.vanish_before_guard
                    && i.hold_before_exchange.is_none()
                    && i.time_exchange_at.is_none()
            );
            assert!(f.exit_after.is_none() && f.perturb_face_after.is_none());
            assert!(f.level_rejection.is_none() && f.nested_contribution.is_none());
        }
    }

    /// set, a fault names its worker: another worker's fault leaves this one inert
    #[test]
    fn a_fault_for_another_worker_leaves_this_one_inert() {
        let f = LaunchFault::from_spec(Some("reject_level:1:2:2:1:1"), 0).expect("parses");
        assert!(f.level_rejection.is_none());
        let g = LaunchFault::from_spec(Some("reject_level:1:2:2:1:1"), 1).expect("parses");
        assert_eq!(g.level_rejection, Some((2, 2, 1, 1)));
    }

    /// a hold names its worker, the step and stage whose halo exchange it precedes, and its
    /// length in milliseconds
    #[test]
    fn a_hold_reaches_its_worker_alone() {
        let held = LaunchFault::from_spec(Some("hold:2:40:1:750"), 2).expect("parses");
        assert_eq!(
            held.injection.hold_before_exchange,
            Some((40, 1, std::time::Duration::from_millis(750)))
        );
        assert!(!held.injection.rejection_armed && held.injection.reject_at.is_empty());
        let other = LaunchFault::from_spec(Some("hold:2:40:1:750"), 0).expect("parses");
        assert!(other.injection.hold_before_exchange.is_none());
        assert_eq!(
            (
                held.injection.time_exchange_at,
                other.injection.time_exchange_at
            ),
            (Some((40, 1)), Some((40, 1)))
        );
        for me in [0, 2] {
            assert!(
                LaunchFault::from_spec(Some("hold:2:40:1"), me).is_err(),
                "a hold without its length parsed on worker {me}"
            );
        }
    }
}
