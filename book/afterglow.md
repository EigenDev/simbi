# Afterglow analysis

Turn hydro snapshots into synthetic observables:

```bash
# build a photon event catalog from the snapshots
simbi afterglow generate data/*.h5 --output events.h5 --max-events 1000000

# observer lightcurve (angle in DEGREES; the frequencies live in the observer yaml,
# which is auto-discovered next to the data or passed with --observer)
simbi afterglow lightcurve events.h5 --observer-angle 6.0

# sky intensity map (--time is in DAYS)
simbi afterglow skymap events.h5 --time 1.0

# polarization evolution
simbi afterglow polarization events.h5 --observer-angle 6.0

# spectrum
simbi afterglow spectrum events.h5 --time 1.0

# sweep the observer time into a sky-map movie
simbi afterglow movie events.h5 --output skymap.mp4
```

---

[Previous · Plots and movies](visualization.md)  |  [Next · SYMBI and the Rust backend](symbi.md)
