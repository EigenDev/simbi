# Plots and movies

```bash
# plot a few fields from a checkpoint
simbi plot data/128x128.chkpt.000_400.h5 --setup "Problem Name" --fields rho v p

# draw the immersed bodies on top (silhouette at the evolved pose; cartesian only)
simbi plot data/128x128.chkpt.000_400.h5 --fields rho --draw-bodies

# stitch a stack of checkpoints into an animation
simbi plot data/*.h5 --animate --fields rho

# get a starter config to customize
simbi plot data/*.h5 --generate-config
```

## What are the field lines doing?

Say you've run `magnetic-blast` and put the checkpoints in `data/blast/`. You can draw the magnetic field lines right on top of the density.

```bash
simbi plot data/blast/*.h5 --animate --fields rho --vector-type stream --vector-fields b1 b2
```

Want to see which way the gas is moving? Use the velocity components and draw an arrow every fifth cell.

```bash
simbi plot data/blast/*.h5 --animate --fields rho --vector-type quiver --vector-fields v1 v2 --props quiver.skip=5
```

You can use either pair with either kind of plot. Each frame uses that checkpoint's in-plane field. To follow a parcel of gas from one frame to the next, use [tracer particles](diagnostics.md#tracer-particles).

On a refined 2D Cartesian grid, SIMBI averages the fine values covering each base cell for the vector overlay. The arrows sit at the base cell centers. If a patch misses the base cell edges or doesn't divide evenly into blocks, SIMBI warns you and keeps the underlying values.

---

[Previous · Profiles, tracers, and offline analysis](diagnostics.md)  |  [Next · Afterglow analysis](afterglow.md)
