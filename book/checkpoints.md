# Checkpoints, restarts, and the live view

Checkpoints are named `<res>.chkpt.<time>.h5` — resolution as the per-axis interior counts joined
with `x`, then the sim time with the decimal rendered as `_` and zero-padded so a directory listing
sorts chronologically. So `128x128.chkpt.000_400.h5`, `64x64x64.chkpt.009_000.h5`. Instead of a
time you may see `final` (clean finish), `interrupted` (Ctrl-C, a scheduler eviction, or `q` in the
TUI), or `crashed` (the solver stopped after an error). All three can be used to restart a run, so
a job that reaches its wall-clock limit still leaves a usable checkpoint.

> If you use globs, note that `*.chkpt.final*.h5` only exists after a clean finish. A job stopped at
> its wall-clock limit writes an `interrupted` checkpoint instead.

Resuming with `--checkpoint` picks up the sim clock and the checkpoint numbering, so you get
`031, 032, ...` alongside the earlier files. `end_time` becomes the larger of yours and
the checkpoint's, so a restart can only extend a run. Fields marked `checkpoint_safe=True`
you can override on the command line; pass a conflicting flag that lacks that mark and the run
stops with a `ConfigError`, leaving the choice to you.

One thing to know: the `body_diagnostics` and census series inside a checkpoint cover the current
run segment only and start empty again after a restart. Stitch the segments offline.

Each checkpoint carries `metadata` (time, dt, iteration, gamma, cfl, regime, spacetime, solver,
spacing, ...) plus the compiled backend's `build_git_sha`, `build_git_dirty`, and
`build_source_id`, and the defining Python file's `config_source` and `config_sha256`. A dirty
backend is labeled `<commit>-dirty` rather than claiming that the clean commit reproduces it.
The same short identities appear in the startup table. Each `level_<N>` group holds the primitives
and conserved state, and — when the run has them — the file also carries `bodies`,
`body_diagnostics`, `tracers`, and `census/<name>`.
Immersed-body runs also append a plain-text `diagnostics.dat` (time, position, velocity, force,
torque, mass, accreted mass, accretion rate per body) if you set `--diagnostic-interval`; it's off
by default.

**Live TUI keys:** `space` pause, `s` single-step, `w` checkpoint now, `q`/`Esc` quit (writes an
`interrupted` checkpoint), `Tab`/arrows to move between panels, `f` cycle field, `c` cycle colormap,
`l` toggle log color, `o` cycle the 3D slice plane, `+`/`-` zoom about the center.

`simbi attach <data_dir>` gives you the same view of a headless run over a shared filesystem — it
polls the snapshot `--live` writes, over the shared filesystem alone. The view is read-only by
design, so `f`/`c`/`l` and the panel keys work (the snapshot ships every field) while
pause/step/checkpoint stay with the owning process. It needs the run to still be going: the
snapshot is removed when the run ends.

## Checkpoints on many GPUs

A decomposed run writes the same file a single grid writes: every tile streams its own block of each global dataset through a host staging buffer capped by `SYMBI_CHECKPOINT_STAGING_MB` (64 MB by default, a hard cap: blocks are cut across as many axes as it takes), the file is built under a temporary name and takes its final name only after every write succeeded, and a failed write fails the run. The file carries the global grid alone, so a run resumes from it under any partition: one GPU to eight, eight to one, or eight to a different set of cuts. One exception to the no-whole-grid rule remains: a run with tracers builds the whole grid once at initialization to seed and split the population, then drops it.

---

[Previous · Parallel runs](parallel.md)  |  [Next · Profiles, tracers, and offline analysis](diagnostics.md)
