# symbi-refinement

Fixed mesh refinement. Each level has its own simulation state and kernel set.
Transfer operators move data between levels, and flux and EMF registers keep the
coarse-fine interface conservative.

Restriction needs to conserve the transferred quantities, and prolongation needs
to avoid introducing spurious structure. The registers reconcile fluxes at shared
faces so the coarse and fine levels agree.

## Dependencies

Uses stepping routines from `symbi-sim` and per-level kernel sets from
`symbi-substrate`. The `symbi` crate drives it. The refined and single-grid
drivers share those lower-level routines without depending on each other.

## Start here

`refinement/hierarchy.rs` defines `Hierarchy`.

## Following a refined step

Each level owns a grid. The hierarchy coordinates time and transfers between grids. For a tiled level, start with the tile driver and follow its calls into the level operations.

| Operation | Implementation |
| --- | --- |
| Place a fine grid in global index space | [construction.rs](src/refinement/hierarchy/construction.rs), [placement.rs](src/refinement/hierarchy/placement.rs) |
| Initialize fine cells and install an equilibrium | [seeding.rs](src/refinement/hierarchy/seeding.rs), [target.rs](src/refinement/hierarchy/target.rs) |
| Advance a level and its children | [level.rs](src/refinement/hierarchy/level.rs), [march.rs](src/refinement/hierarchy/march.rs), [tiles.rs](src/refinement/hierarchy/tiles.rs) |
| Interpolate coarse data and reconcile fluxes | [stencils.rs](src/refinement/hierarchy/stencils.rs), [registers.rs](src/refinement/hierarchy/registers.rs) |
| Transfer tracers across levels or tiles | [tracers.rs](src/refinement/hierarchy/tracers.rs), [tracer_tiles.rs](src/refinement/hierarchy/tracer_tiles.rs) |
| Restore a rejected attempt or resume from disk | [retry.rs](src/refinement/hierarchy/retry.rs), [restart.rs](src/refinement/hierarchy/restart.rs) |

For a launched run, [launched.rs](src/refinement/launched.rs) orders the
collectives in a root step. [Session plans](src/refinement/launched/session.rs)
describe the tiles held by each worker. [Correction](src/refinement/launched/correction.rs)
coordinates troubled flags and retry votes. [Reflux](src/refinement/launched/reflux.rs)
applies contributions from fine tiles to their parents.

## Notes

Coarse-fine ghost transfer accounts for hydrostatic balance. On a stratified
background, transferring the raw state leaves an entropy signature at the
interface. Instead, the transfer uses the departure from the local hydrostatic
isentrope. The generated device kernels are bit-identical to the host path.

If a new fine level spans a domain decomposition cut, use the conserved exchange
and decomposed seeding path before priming the level.
