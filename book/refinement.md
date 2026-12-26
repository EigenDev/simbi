# Static mesh refinement

SIMBI uses the conservative level-transfer, subcycling, and flux-register construction of
[Berger & Colella (1989)](https://doi.org/10.1016/0021-9991(89)90035-1). Refinement regions are
specified explicitly in the problem configuration.

```python
# turn refinement on
refinement_enabled: Annotated[bool, ProblemParam(True)]
refinement_max_levels: Annotated[int, ProblemParam(3)]
# each region is a FLAT list of 2*ndim floats: [x_lo, x_hi, y_lo, y_hi, ...]
refinement_regions: Annotated[
    list[list[float]],
    ProblemParam([[-0.1, 0.1, -0.1, 0.1], [-0.05, 0.05, -0.05, 0.05]]),
]
refinement_ratios: Annotated[list[int], ProblemParam([2, 2])]
refinement_subcycling_mode: Annotated[
    SubCycleMode, ProblemParam(SubCycleMode.STANDARD)
]
```

**Subcycling modes:**
- `STANDARD` / `NONE`, the fixed-ratio schedule: level `l` takes `2^l` steps per root step, and the
  root step is picked so every level stays inside its own CFL. These two are the same thing.
- `ADAPTIVE` / `MANUAL` are unsupported and raise `NotImplementedError` during
  configuration validation.

---

[Previous · Numerical methods](numerics.md)  |  [Next · Parallel runs](parallel.md)
