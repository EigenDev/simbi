# Profiles, tracers, and offline analysis

## In-situ profiles (census)

Sometimes what you want from a run is a scaling law or radial profile, and writing a thousand full
snapshots to get one is wasteful. A census is a binned reduction: you declare the bin axes and what
to accumulate as expressions, and the run reduces them on the device at each cadence and stores the
result in the checkpoint.

```python
from simbi import expression as expr

@computed_field
@property
def census_expressions(self) -> list[ExpressionDict]:
    x1, x2, x3 = expr.coords(3)
    r = expr.sqrt(x1 * x1 + x2 * x2 + x3 * x3)
    vx, vy, vz = (expr.velocity(ii, x1) for ii in (0, 1, 2))
    v_r = (x1 * vx + x2 * vy + x3 * vz) / r
    rho, dv = expr.density(x1), expr.cell_volume(x1)
    m = rho * dv
    return [
        expr.Census(
            name="shells",
            axes=[expr.BinAxis("r", r, expr.log_edges(1e-3, 1.0, 64))],
            values={"volume": dv, "mass": m, "mass_vr": m * v_r},
            op=expr.ReductionOp.ADD,
            sample_interval=0.05,
            cadence=expr.Cadence.PER_LEVEL_STEP,
        ).serialize()
    ]
```

Census values are stored as sums because sums combine cleanly across refinement levels,
decomposed tiles, and restart segments. The reader computes means and variances from ratios of
those sums:

```python
from simbi.reader import census_names, read_census

census_names("run.chkpt.final.h5")     # ('shells',)
c = read_census("run.chkpt.final.h5", "shells")
c.bin_centers(0)                       # the radial axis
c.favre("mass_vr", "mass")             # mass-weighted <v_r> per shell
c.assert_fully_binned()                # raises if cells fell outside the bins
```

Every row carries its level, sample count, time span, and a `dropped` count for cells outside the
bins. Check this count before interpreting a profile because incomplete bin coverage can resemble
physical structure. `PER_LEVEL_STEP` samples each refinement level on its own clock. This gives the
inner shells more samples than root-step sampling, which is useful when fitting their slopes.

The history covers one run segment and starts empty after a restart. For a restart chain, read the
last checkpoint from each segment and stitch the histories offline. Accumulating rows combine as a
count-weighted sum through `n_samples`.

## Tracer particles

Set `n_tracers` to seed a mass-weighted tracer population. `tracer_scheme="discrete"` uses the
flux-based Monte Carlo method of [Genel et al. (2013)](https://doi.org/10.1093/mnras/stt1383): each
accepted finite-volume mass flux defines the probability of a tracer moving between cells. `ito2`
and `ito3` use the continuous-trajectory [Itô method of
Moseley, Teyssier & Abel (2026)](https://arxiv.org/abs/2604.23041), matching the drift, diffusion,
and, for `ito3`, dispersion of the numerical mass transport. The Itô schemes keep continuous
particle positions while accounting for the diffusion introduced by the Eulerian solver.

Tracer state is written into each checkpoint. The `traced-kh` example uses `ito3` and shows the
configuration fields in context.

## Offline analysis

Immersed-body runs write a `body_diagnostics` time series (Mdot, drag, torque) into every
checkpoint. `simbi.analysis` reads it back and, for an accretor, finds when the flow settled:

```python
from simbi.analysis import load_body_diagnostics, steady_state_time

diag = load_body_diagnostics("run.chkpt.final.h5")
t0 = steady_state_time(diag.time, diag.mdot[:, 0])   # steady-state onset for body 0
```

---

[Previous · Checkpoints, restarts, and the live view](checkpoints.md)  |  [Next · Plots and movies](visualization.md)
