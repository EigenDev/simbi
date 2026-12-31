# How a step runs

This chapter describes the machinery that advances a simulation: the state a grid holds, the stage
table every driver folds, the transaction that makes a step all-or-nothing, and the drivers that
differ only in how they move data between pieces of the domain.

The layering is strict. `symbi-march` owns the stage table, the step plans, timestep agreement,
the clock, and checkpoint cadence, all as plain data with no dependencies. `symbi-sim` owns the
state, the stage fold, the step transaction, decomposition, the worker loop, the ledgers, and the
checkpoint I/O. `symbi-substrate` supplies each regime's kernels. `symbi-refinement` holds the
hierarchy, and `symbi` the single-grid drivers and the `Problem` surface.

## The state of a grid

`FieldStore<D, DOF, Mem, Sc>` is the state of one grid or tile: dimension $D$, carried vector
components DOF, memory space `Mem`, and field scalar `Sc`. `SimState` wraps a store with its physics
(regime, metric, and closure as types) and execution context. The physics sits outside the store,
so the kernel path never carries the regime's type bounds.

The fields of a store:

| Group | Fields |
|---|---|
| conserved | `den`, `mom[DOF]`, optional `nrg`, optional `chi` |
| primitive | `rho`, `vel[DOF]`, optional `pre`, optional `chi` |
| fluxes | one conserved set per direction |
| recovery status | `c2p_error`: 0 for an accepted recovery, `INVALID_PRIMITIVE` otherwise |
| closure | `cs2` for isothermal runs |
| magnetic | face fields `bface[d]` (the evolved quantity), cell field `bcell`, edge field `efield`, induction fluxes `bflux[d]`, the wave speeds UCT reads, and their step-entry and stage-entry copies |
| workspace | the step-entry snapshot `u_n` (and `prim_n`), the stage-entry snapshot `u_stage`, saved high-order fluxes, the troubled-cell flags, the freeze mask |

Everything is allocated once over the interior plus ghost cells. The ghost width is 2, or 3 for PPM.
The width actually exchanged between tiles is derived per run from the widest neighbor read of each
field the stage opens with, plus one cell for the flux-correction decision.

The store also holds the clock (`time`, `dt`, `iteration`, the user cap `max_dt`, the Courant number,
and the scheme) and a **state clock**: the time the current fields represent. Each stage records
its output time there, so a time-dependent boundary fills ghost cells at the stage's time instead of
the step's.

On device-local memory, `host()` returns `None`, so host-only operations cannot reach the fields.

## The stage table

A Runge-Kutta stage is a fixed sequence of phases, `STAGE_PIPELINE` in
`symbi-march/src/stage.rs`. Every driver executes this one table.

| Phase | Runs when | Reads | Writes |
|---|---|---|---|
| `snapshot_stage` | a later phase needs the stage input (sources, bodies, or FOFC) | conserved | stage snapshot |
| `wave_speeds` | the kernel set materializes speeds | primitives, field | wave speeds |
| `flux` | always | primitives, field, wave speeds | face fluxes |
| `efield` | always (magnetic stores) | fluxes, primitives, field, wave speeds | edge field |
| `godunov_stage` | always | step snapshot, conserved, fluxes, primitives | conserved |
| `stage_emf` | always (magnetic) | field, conserved | edge field |
| `axis_emf` | always (magnetic, axis edges) | edge field | edge field |
| `stage_curl` | always (magnetic) | edge field | field, conserved |
| `source_apply` | additive sources | stage snapshot | conserved |
| `body_source` | immersed bodies | primitives, stage snapshot, fluxes | conserved |
| `c2p` | always | conserved | primitives, status |
| `fofc` | flux correction enabled | stage snapshot, status | primitives, conserved, fluxes |
| `chi_update` | passive scalar | fluxes | conserved, primitives |
| `ghost_fill` | always | | primitives |

The table is not written in this order by hand. Each operator declares which version of each field
set it reads and which it replaces, and a compile-time schedule derives the order: a stable
topological sort with ties broken by phase kind. Compile-time assertions check that each version has
one producer, that no two writers compete for one version, that the stage opens only from the
conserved state, primitives, field, and step snapshot, and that there are no cycles. A test shows
that permuting the declarations leaves the table unchanged.

**Gates** decide per store whether a phase runs: additive sources, bodies, FOFC, passive scalar,
wave speeds, magnetic field, and axis rings. A phase whose gate is off is skipped.

`POYNTING_PIPELINE` is the variant used when RMHD takes its energy flux from the edge field: the
edge solve then reads the Riemann solver's face data and becomes the last writer of the face
flux, and the correction rebuilds both.

### Hook points

A driver can run its own work at four points without holding any field borrow:

- `AfterFlux`: a refinement hierarchy samples its flux registers on the high-order fluxes, before
  correction can change them;
- `BeforeC2p`: a well-balanced hierarchy removes the discrete imbalance of its stationary target;
- `BeforeGhostFill`: the hierarchy re-prolongs the coarse-fine ghost band;
- `AfterGhostFill`: the hierarchy completes coarse-fine ghosts on periodic sides.

### Splitting a stage

A stage that spans several tiles has to stop where the tiles must act together: at the
flux-correction mark (the tiles agree whether any cell is troubled, and exchange flags), at the
axis reconciliation (a ring of edges spans tiles), or where an operator runs across all tiles at
once (the flux, the update, or the recovery of every host tile in parallel).

`StageSpan` names each contiguous range between such stops (`Whole`, `ThroughMark`,
`BeforeUpdate`, `BeforeRecovery`, `ThroughStageEmf`, `StageCurlAlone`, `FromCorrection`, and the
resumptions after each). The fold functions return **handoff tokens** that the next fold requires:

```text
fold_fluxes_ahead        -> FluxAhead
fold_stage_before_update -> UpdateDue    -> fold_updates_ahead     -> AfterUpdate
fold_stage_before_recovery -> RecoveryDue -> fold_recoveries_ahead -> Recovered
fold_stage_through_mark_from(MadeApart::{Flux, Update, Recovery})
```

Each token is `#[must_use]` and carries the address of its store; resuming a different store
fails its check. The curl of a split ring requires `RingsReconciled`, which only a reconciliation can
construct. Every split route reproduces the phases of `Whole`; a test checks this by identity for
every one of the 128 gate combinations and both pipelines.

In debug builds a **write audit** checks every read in a stage against the writes earlier in the
same stage. A split stage carries the audit from one span to the next.

### The collective stage

On tiles, a stage runs as:

1. every tile folds through the mark (through the edge field, ring reconciliation, curl, and pole
   faces first when a ring is shared);
2. all participants agree whether any cell is troubled; only then do flags cross the cuts;
3. each tile runs the correction, knowing whether a neighbor's trouble reached its ghost cells;
4. the correction produces two votes, freeze and retry. An agreed retry rejects the step before any
   halo moves;
5. receipts merge, and the stage closes once on every participant.

A participant holding no tile casts neutral votes, so every participant runs the same sequence.

### After the stages

`POST_STEP_PIPELINE` holds the operator-split work done once per accepted step: viscosity (one
forward-Euler step over $\Delta t$, then recovery and a halo refresh) and horizon excision (after every
pass). A driver that does not support a post-step operator refuses the run by name.

## The step

### The plan

`StepPlan` turns a Shu-Osher table into planned stages. Each carries $\Delta t$, $a_0$, $a_c$, its index,
its exit clock (RK3 visits 0, 1, 1/2 and ends at 1), and its flux weight $w_i = a_{c,i}\prod_{k>i}a_{c,k}$. A
stage tag, passed to the first-order correction, marks a stage as an Euler step, the first, the
last, or an interior stage.

Snapshots: the step entry fills `u_n` (and the step-entry field); `snapshot_stage` fills `u_stage`,
which at stage 0 is the same storage as `u_n`; the rollback capture saves everything a rejected
attempt must restore.

### The step transaction

`take_root_step_report` in `symbi-sim/src/step_transaction.rs` owns every decision about an
attempted step. A driver supplies an implementation of `RootAttempt` (capture, run, restore, the
evidence of a rejection, and whether panics can be contained), and the transaction does the rest:

1. **Check the candidate.** $t + \Delta t$ must be finite and greater than $t$. A positive $\Delta t$ can still
   fail this when $t$ is large.
2. **Capture** the entry state if the attempt can be rejected or the retry guard needs it.
3. **Run.** When the run is restorable and single-threaded, a panic is caught, pending ledger
   entries are discarded, the state is restored, and the run halts with the message.
4. **On rejection**, record the evidence, discard pending ledger entries, restore, and retry at
   $\Delta t/2$. If halving no longer advances the clock, halt with a timestep failure.
5. **On completion**, check the retry guard. A violation restores and halts; otherwise the pending
   ledger entries commit and the step is accepted.

```mermaid
stateDiagram-v2
    [*] --> Check: candidate dt
    Check --> Halt: t + dt not finite or not > t
    Check --> Capture
    Capture --> Run
    Run --> Restore: rejected
    Restore --> Check: dt / 2
    Run --> Halt: panic, contained and restored
    Run --> Guard: completed
    Guard --> Halt: guard violated, restored
    Guard --> Accept: within limits
    Accept --> [*]: ledger entries commit
    Halt --> [*]: last accepted state kept
```

*The step transaction. Every exit leaves either the new accepted state or the last accepted one;
no path publishes a partial step.*

The retry guard's defaults are 20 rejections per step and 8 consecutive steps accepted at no more
than 1/16 of their candidate. Its thresholds and current streak are saved in checkpoints. A halted
run always leaves the last accepted state.

Every driver implements `RootAttempt` and calls this one transaction: the single-grid `evolve`
and `grid_march`, the in-process tiles, the refinement hierarchy (single and tiled), and the worker
processes. Policy changes to the step therefore happen in one place.

### The timestep and the clock

`minimum_candidate` reduces the timestep candidates and reports the first invalid one. The agreed
step is $\min(\Delta t_{\rm raw},\ t_{\rm end} - t,\ \texttt{max\_dt})$. Worker processes vote on validity and
then take the minimum over the fabric. A refinement level contributes its limit scaled by $2^l$.

`advance_clock` returns $(t + \Delta t, n + 1)$. `MarchEnd` stops a run at its end time or at
`max_steps`, which counts restored iterations; zero means unlimited. Time comparisons against the end
use a tolerance of $32\epsilon\max(|t|, |t_{\rm end}|)$.

### Publication

`march_local` drives the loop and publishes an interval sample after the requested number of
accepted steps, a final sample at the end (even when it repeats the last interval), and a halt
sample on error, after which the error is still returned. An observer can end the march early.

Checkpoint cadence is either linear, a file at each multiple of the interval, or logarithmic, the
$k$-th file at $t_0\,10^{k\,\Delta\log t}$. A restart skips every boundary at or before its clock, so it never
overwrites the file it resumed from.

## The drivers

| Driver | Where | What it runs |
|---|---|---|
| `evolve` | `symbi/src/sim/evolve.rs` | one grid in `f32` or `f64`. The Rust `Problem` surface uses it in `f64` |
| `grid_march` | `symbi/src/sim/grid_march.rs` | one unrefined grid, whole or tiled, in `f32` or `f64` (the clock stays `f64`). Refuses tracers, bodies, motion, and viscosity by name |
| in-process tiles | `symbi-sim/src/decomp/` | a grid cut into tiles in one process, one per GPU on a multi-GPU run |
| hierarchy | `symbi-refinement/src/refinement/hierarchy/` | a grid and its fixed refinement levels, including the one-level case |
| workers | `symbi-sim/src/worker/`, `symbi-refinement/src/refinement/launched.rs` | separate processes started by `simbi launch` |

The ordinary drivers share the stage table, the step plans, timestep agreement, the step transaction, the collective
stage, the post-step table, the checkpoint cadence, and the ledgers. They differ in how data moves
(nothing, an in-process copy, or the process fabric), what a rollback restores (one grid's fields, or
every level), whether a panic can be contained (only on one thread), and which side features they
support.

The worker step has four collective operations over the fabric: the timestep minimum, the any-troubled
vote, one combined freeze-and-retry word, and the compact receipts. A fatal error on one worker is
relayed to every peer before it returns.

The [coupled RK3 predictor](constrained-transport.md#coupled-prediction) in
`symbi/src/sim/evolve/coupled/` keeps a plan across accepted intervals. It uses the step
transaction for the clock and retries. Each worker holds its own tiles and exchanges the data
needed at their boundaries. The plan publishes a checkpoint when all levels agree on the root
time.

## Decomposition

A partition cuts each axis at a list of indices; tiles are the cells of the product. Cuts can be
uneven.

The halo exchange is derived from the partition, the reach, and the topology. It runs axis by axis:
an axis already exchanged keeps its full transverse extent, an axis still to come is clipped to the
interior. Corner ghost cells then arrive from diagonal neighbors with no diagonal messages.
Transfers read interiors and write ghosts, so no buffer is both. Periodic axes with more than one
tile add wrap legs. The steady-state exchange moves primitives, the face field, and the troubled
flags; conserved ghosts move only when the run is primed, since the flux reads primitives alone.

The face normal to a cut belongs to both tiles. After the exchange, both copies are reconciled, and
an audit point can compare them bit for bit.

**Poles.** When a spherical grid's azimuth is cut across tiles, the ghost band beyond the pole comes
from the tile half a period away, carried by antipodal legs with rows reversed. Edges on the axis
are reconciled as described in [Constrained transport](constrained-transport.md#constrained-transport-in-the-stage).
Pole faces are derived by a weighted least-squares fit of
$B_\phi(\phi_k) = c - B_x\sin\phi_k + B_y\cos\phi_k$.

**Placement.** For host tiles in one process, placement decides whether the flux, the update, and the
recovery run across all tiles at once or tile by tile, from the operand versions each operator
declares.

**The launched path.** An **atlas** compiles the exchange plan from the partition, topology, field
schema, and ghost width. It is pure index data, so every worker derives the same plan and its digest
enters the handshake. A **phase table** fixes the sequence of exchange points of a root attempt
(priming, then per stage the troubled flags, excision sweeps, and the stage exchange, then
post-step, bodies, and rollback, with audits); the ordinal of a point is its byte on the wire. While a
worker waits for its first remote halo, it starts the next stage's tile-local face work.

**The fabric** moves frames with a 44-byte header (magic `SFAB`, version, kind, session, step,
attempt, exchange point, operation, round, axis, id, and payload length) over a TCP mesh with one
frame in flight per peer. A receive-grant table keeps a peer at most one exchange point ahead. The
rendezvous handshake compares the protocol, credential, build, configuration, plan, and placement
digests, together with the halo width, worker count, and byte order, and refuses a mismatch by
category.

## Refinement

A hierarchy holds one `SimState` and kernel set per level, with flux registers (and EMF registers for
MHD) between levels. Each level refines one box set at the start; there is no regridding. The ratio
is 2.

`advance_level` begins the level's step, runs each stage, and finishes the step. `level_subcycle` runs
two substeps of the next finer level at $\Delta t/2$. Each substep prolongs the coarse-fine ghosts from the
coarse state interpolated to its time and stage clock, fills physical ghosts, and recurses. After the
substeps the level restricts, refluxes, recovers coarse primitives, and re-prolongs. A rollback restores
every level's step entry, because substeps overwrite each level's own snapshot.

A restart may run with more levels than the file holds; missing levels are seeded from their parents.
Each loaded level must cover the same region as in the run, to a relative tolerance of $10^{-9}$.

## Ledgers and the census

Operators record what they did as **receipts**: flux through a wall (rate times $\Delta t$ times the stage
weight), viscous transport and heating, the smallest density and specific internal energy of each
stage, and the cells flux correction changed. Receipts are pending until the step transaction
accepts the step, and discarded on retry.

The **conservation ledger** accumulates them and closes three identities over a run:

- mass: change + outflow = 0;
- angular momentum: change + advective outflow = viscous torque in;
- energy including the potential, $E + \rho\Phi$: change + advective outflow = viscous work in.

Partial sums from tiles merge exactly (a long accumulator, rounded once), so a partitioned run books the
same bits as one grid. A wall face belongs to one tile; cuts book nothing. The totals are saved as
the bit patterns of the doubles and reloaded on restart. Separate ledgers record GR projections,
dual-energy replacements, and guard acts (troubled and frozen cells), and a timestep record keeps each
step's candidates, limits, freezes, and rejections.

A **census** is an in-situ reduction: a pointwise map followed by a reduction into bins of an outer
product of axes (none for a global total). Accumulators must form a commutative monoid, sums or
extrema; a mean is stored as a weighted sum and a weight. Samples are taken after accepted steps,
tile partials merge exactly, and the series is stored in the checkpoint. On restart the bin edges are
compared bit for bit.

## From Python to a driver

Python supplies a configuration and the generators for the initial data. The Rust binding
chooses the driver in `symbi-py/src/run/plan.rs`.

1. `Plan::local` and `Plan::worker` share the configuration and run checks. The binding derives
   the Poynting flux selection from the problem and backend.
2. A local plan chooses the coupled predictor or the ordinary precision-specific path. A worker
   plan resolves the partition and its owned boxes, then selects a flat, refined, or coupled
   driver. The layout determines whether each refinement stencil fits.
3. The seed checks use the primitive row width to determine the number of velocity components.
   `Plan::bind` attaches the rows to the selected driver. A worker whose seed depends on a
   collective reduction checks the physical rows once the workers agree on the reduced values.
4. The driver builds the grid or hierarchy and starts the march.

The Rust `Problem` surface in `symbi/src/problem.rs` is the start of a Rust-only interface. It covers
a one-dimensional Cartesian Newtonian ideal gas on the host: a `Problem` trait (regime, geometry,
boundaries, initial state, sources), `realize` to build and check it, and `advance_to`,
`limit_thermal_steps`, `timesteps`, `state`, `mass`, and `momentum` on the result.
