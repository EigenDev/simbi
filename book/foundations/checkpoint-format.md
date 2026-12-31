# The checkpoint format

A SIMBI checkpoint is one HDF5 file holding the complete state of a run at one time: every level,
the clock, the configuration that matters for a restart, the ledgers, and the side features. It is
both the restart file and the analysis product. This chapter specifies format version **2.0** as
written by `symbi-sim/src/checkpoint/` through `symbi-io`. The Python reader in `simbi/reader/` is
the reference consumer.

[Checkpoints, restarts, and the live view](../checkpoints.md) covers using checkpoints; this chapter
is for writing a reader or checking a file by hand.

## Conventions

- **Storage order.** Arrays are stored with the slowest axis first. A 3D cell dataset has shape
  `(nz, ny, nx)` as numpy reads it, with $x$ fastest. Wherever this chapter says *reversed*, a list
  indexed by physical axis $(x_1, x_2, x_3)$ is stored as $(x_3, x_2, x_1)$.
- **Precision.** Field datasets use the run's field precision (`field_precision`: `"f64"` or
  `"f32"`). Every other floating-point value is `f64`. Integer datasets are `u64` or `i64` as stated.
- **Halo.** Cell datasets include the ghost cells of the global domain: a dataset's extent along an
  axis is the interior cell count plus twice the halo width. Face datasets hold interior faces only.
- **Units.** Values are in the run's code units. The time unit and its label are recorded when the
  run set them.

## File names

```text
<data_dir><resolution>.chkpt.<tnow>[.<unit>].h5
```

- `<resolution>` is the interior cell counts joined by `x`, for example `256x256`.
- `<tnow>` on a linear cadence is the time in the run's time unit. The integer part is zero-padded to
  a multiple of three digits (at least three, enough for the end time), grouped in thousands with
  `_`, then `_` and three fraction digits: $t = 0.5$ gives `000_500`, $t = 1234.567$ gives
  `001_234_567`.
- On a logarithmic cadence (`dlogt > 0`), `<tnow>` is the zero-padded file index.
- A status file uses `final`, `interrupted`, or `crashed` in place of `<tnow>`.
- `.<unit>` appears only for a non-default time unit label, reduced to letters, digits, and `_`.

A file is written under a temporary name and renamed only after every write has succeeded, so a file
with a final name is complete.

## Layout

```text
/                                   root attributes
/metadata                           run attributes, and datasets resolution, dx, x_lo
/level_0 ... /level_{L-1}           one group per refinement level, 0 the coarsest
    mesh/
        global_cells                u64[D], reversed
        geometry/                   attribute metric
            dim_0 ... dim_{D-1}     attributes start, end, type, ratio
    partition_0/
        owned_start, owned_fin      i64[D], reversed
        unread_core/{start, fin}    optional
        hydro/primitives/           rho, v1..v{DOF}, pre, b1..b{DOF}, chi
        hydro/magnetic/B{d}/        domain/{start, fin}, data
    conserved/                      den, m1..m{DOF}, nrg, b1..b{DOF}, chi
    iso_cs2                         isothermal closure, when present
/bodies, /tracers, /continuous_tracers, /body_diagnostics
/census/{name}, /census_schedule/{name}
```

## Root attributes

| Attribute | Value |
|---|---|
| `format_version` | `"2.0"` |
| `symbi_version` | the backend crate version |
| `conserved_densitization` | `"sqrt_minus_g"` when the conserved state is densitized (GR hydrodynamics stores $\sqrt{-g}\,[\rho u^t,\ T^t{}_i,\ -(T^t{}_t + \rho u^t)]$). Absent for undensitized storage: every flat run and GR MHD |

## `/metadata`

### Identity and clock

| Attribute | Meaning |
|---|---|
| `regime` | `newtonian`, `isothermal`, `rhd`, `nmhd`, `imhd`, or `rmhd` |
| `is_mhd`, `is_relativistic` | booleans derived from the regime |
| `spacetime` | `minkowski`, `schwarzschild_ks`, or `kerr_ks` |
| `schwarzschild_mass`, `kerr_spin` | the curved-spacetime parameters, when used |
| `coord_system` | `cartesian`, `spherical`, or `cylindrical` |
| `cyl_plane` | `"rz"` or `"rphi"` for a two-axis cylindrical run |
| `plane_operator` | the plane layout a two-axis run was evolved with |
| `dimensions` | $D$ |
| `field_precision` | `"f64"` or `"f32"` |
| `gamma` | the adiabatic index |
| `sound_speed` | the isothermal sound speed |
| `cfl`, `timestepping` | Courant number; `euler`, `rk2`, or `rk3` |
| `time`, `dt`, `iteration` | the clock |
| `halo_radius` | the ghost width |
| `scale_factor`, `scale_factor_dot`, `homologous` | mesh motion |
| `retry_max_rejections`, `retry_severe_ratio`, `retry_sustained_steps`, `retry_severe_streak` | the retry guard and its current streak |

Datasets: `resolution[D]` (`u64`), `dx[D]`, and `x_lo[D]`, for the coarsest level, in physical axis
order.

### Added by the Python bridge

| Group | Attributes |
|---|---|
| provenance | `build_git_sha`, `build_git_dirty`, `build_source_id`, `config_source`, `config_sha256` |
| scheme | `solver`, `reconstruction`, `eos`, `plm_theta`, `ppm_flatten_onset`, `ppm_flatten_full`, `viscosity`, `wb_reconstruction`, `equilibrium_target`, `ct_method` (`"contact"`, `"uct"`, or `""` with no staggered field), `poynting_energy_flux` (boolean), `outward_only_walls` |
| schedule | `tend`, `dlogt`, `checkpoint_index`, `checkpoint_interval`, `initial_time`, `time_unit`, `time_unit_label` |
| mesh | `x1_spacing`..`x3_spacing`, `x1_spacing_ratio`..`x3_spacing_ratio`, `boundary_conditions` (comma list of `periodic`, `outflow`, `reflecting`, `axis`, `coarse_fine`, `dynamic`, `neumann`, `robin`) |
| excision | `excision_rho_scale` and `excision_pre_scale`, both or neither |
| crash files | `restartable` |

### Coupled predictor state

On a coupled run `/metadata` contains `coupled_rk3 = true`. Three counters classify accepted
root steps in the current run segment. `coupled_predicted` counts steps using predicted
transfers, `coupled_ordinary` counts steps using ordinary RK3 transfers, and
`coupled_corrected` counts steps with first-order correction. Each step appears in one count.
`coupled_retries` counts retries separately. The counters start over after a restart.

Each level stores the residuals of the compensated sums in
`/level_{i}/coupled_rk3_carry_v1_<x>_<y>`. The suffix gives the grid origin in cell indices.
A collective checkpoint assembles the whole level under `coupled_rk3_carry_v1_0_0`.
The shape is `[ny, nx, 6]` in field precision, with six adjacent values per interior cell.
These residuals are part of the restart state.

### Conservation ledger

| Attribute | Content |
|---|---|
| `conservation_ledger` | accepted totals, each double written as 16 hexadecimal digits of its bit pattern |
| `conservation_attempted` | totals over all attempts, including rejected ones |
| `conservation_window` | the per-stage minima since the previous checkpoint |
| `conservation_corrections` | corrected cells as `i,j,k,n` entries |
| `conservation_receipts_from`, `conservation_receipts_verified`, `conservation_receipts_requested` | coverage of the receipts |
| `conservation_receipts` | `"absent: <reason>"` when the run booked none |

A restart reloads the totals from the bit patterns, so the ledger continues exactly.

## Levels

Each `/level_{i}` carries the level's own clock as attributes (`time`, `dt`, `iteration` as `u64`,
`scale_factor_a`, `scale_factor_adot`).

### `mesh`

- Attribute `halo_width` (`u64`), the ghost width $n_g$.
- Dataset `global_cells`, the interior cell counts, `u64`, reversed.
- Group `geometry` with attribute `metric` (the coordinate system name) and one group `dim_{slot}` per
  axis. **Slot $s$ holds physical axis $D - 1 - s$**, so `dim_0` is the slowest storage axis ($x_3$ in
  3D, $x_1$ in 1D). Each carries:
  - `start`, `end`: the physical coordinates of the first and last interior faces, scaled by the
    mesh scale factor on moving axes;
  - `type`: `"linear"`, `"log"`, or `"geometric"`;
  - `ratio`: the growth ratio of a geometric axis, 1 otherwise.

  A reader rebuilds the face coordinates from `start`, `end`, the cell count, `type`, and `ratio`.

### `partition_0`

A level is stored as one partition however many tiles or workers wrote it.

- `owned_start` (all zeros) and `owned_fin` (the cell counts), `i64`, reversed. They describe the whole
  level.
- `unread_core/{start, fin}` (optional): a box of covered cells whose primitives are written as NaN on
  purpose, because the recovery under a finer patch rejected them and the run excludes them from its
  decisions.
- `hydro/primitives/`: `rho`, `v1`..`v{DOF}`, `pre` (when the regime has a pressure), the cell field
  `b1`..`b{DOF}` (MHD), and `chi` (passive scalar). Shape: the reversed cell counts plus $2n_g$ on
  each axis.
- `hydro/magnetic/B{d}/` for $d = 1..D$, when the face field has been initialized:
  - `domain/start`, `domain/fin`: the index box of the faces normal to axis $d$, `i64`, in **physical**
    axis order (not reversed). `fin - start` is the cell count, plus one along axis $d$;
  - `data`: the face values with that box's extent, reversed.

### `conserved`

`den`, `m1`..`m{DOF}`, `nrg` (when energy is evolved), `b1`..`b{DOF}` (the cell field again), and `chi`,
with the same shape as the primitives. The velocity and momentum components follow the stored basis
of the run: physical orthonormal components on flat spacetimes, contravariant velocity and covariant
momentum on curved ones (see [Governing equations](equations.md#the-stored-vector-basis)).

`iso_cs2` sits directly under the level when the run has an isothermal closure field.

### What the halo holds

Before writing, the conserved ghost cells are replaced by the conserved image of the ghost
primitives that the boundary conditions and exchanges filled, and restored afterward. A run's
continuation therefore does not depend on when it wrote a checkpoint.

### Who writes what

Each element has one writer. A tile owns its interior, extended into the global halo on the sides
where it touches the domain boundary. A tile owns the faces on the low side of its cells, and the last
tile along an axis also owns the closing face.

In a launched run, `SIMBI_CHECKPOINT_WRITERS=coordinator` (the default) has every worker send its
blocks to worker 0, which names the file only when every owned box has arrived exactly once. With
`owners`, the coordinator creates the file under a shared temporary name, each worker writes its own
boxes, and the workers vote on completeness.

## Other groups

- `bodies/`: immersed body state.
- `tracers/`, `continuous_tracers/`: Monte Carlo and Itô tracer populations, with their identifiers,
  positions, weights, and generator state.
- `body_diagnostics/`: attribute `n_bodies`; datasets `time`, `dt`, `mass_delta[n, nb]`,
  `energy_delta`, `force[n, nb, D]`, `force_normal`, `torque[n, nb, 3]`.
- `census/{name}`: attributes `n_segments`, `n_values`, `value_names`, `op`, `node_count`,
  `accumulated`, `cadence`, `axis{k}_name`; datasets `time`, `values`, and the restart datasets
  `dropped`, `level`, `n_samples`, `t_start`.
- `census_schedule/{name}`: attributes `levels` and `last_sample_{level}`.

Clock and identity come from the first tile of each level; bodies come from the finest level that
has them.

## Restart rules

A restart checks every store before it changes any of them, so a refused restart leaves the run
untouched. It refuses, with a message naming the mismatch:

- a different `conserved_densitization`;
- `restartable = false` (a diagnostic snapshot of a failed step). An unmarked crash file loads with a
  warning;
- a different `regime`;
- a different `field_precision`, or a dataset whose stored type differs from the run's;
- a different `global_cells` on a level, or a level covering a region that differs by more than a
  relative $10^{-9}$;
- a different `halo_width`;
- a run with a passive scalar against a file without `conserved/chi`;
- for RMHD, a change in `poynting_energy_flux` or `coupled_rk3` (absent flags read as false);
- for coupled RK3, a different refinement depth, incomplete magnetic faces, or missing,
  misshapen, or nonfinite predictor residuals;
- excision scales given singly, or not positive and finite.

On a successful restart, the clock comes from the level (`dt` from the level or, failing that, from
`metadata`). The retry guard's streak carries over. Primitives load from the file instead of being
recovered again. A resumed run writes no opening checkpoint, and `max_steps` counts the restored
iterations. The ordinary driver can initialize additional levels from their parents on restart.
Coupled RK3 requires the recorded levels and their residuals.

## Reading a checkpoint by hand

```python
import h5py, numpy as np

with h5py.File("256x256.chkpt.000_500.h5") as f:
    meta = dict(f["metadata"].attrs)
    lvl = f["level_0"]
    ng = int(lvl["mesh"].attrs["halo_width"])
    rho = lvl["partition_0/hydro/primitives/rho"][...]   # (ny + 2 ng, nx + 2 ng)
    interior = rho[ng:-ng, ng:-ng]                       # (ny, nx), x fastest
    dim_x = lvl["mesh/geometry/dim_1"].attrs              # slot 1 is x in 2D
    x_faces = np.linspace(dim_x["start"], dim_x["end"], interior.shape[1] + 1)  # linear axis
```

For a `log` axis the faces are uniform in $\log_{10}$; for a `geometric` axis each width is `ratio` times
the previous one. `simbi.reader.read_checkpoint` does all of this, including refinement levels and
curved-spacetime frames.
