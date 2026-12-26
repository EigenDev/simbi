# symbi-geometry

Coordinate maps, metric tensors, and finite-volume geometry: cell volumes, face
areas, centroids, and the connection terms that appear as sources in curvilinear
coordinates.

The metrics use the 3+1 ADM decomposition. Cartesian, spherical, and cylindrical
coordinates in flat spacetime use the same machinery as Schwarzschild and Kerr.
To add a spacetime, implement `Metric`; the discretization can then use that
metric definition.

## Dependencies

Uses `symbi-algebra` and `symbi-ir`. The physics crates build on this one.

## Start here

[metric.rs](src/metric.rs) defines the metric traits and exports the chart types. `coord_map.rs` maps grid
indices to positions, including logarithmic and geometric spacing. `centroid.rs`
computes volume-weighted cell centers.

## Choosing a metric implementation

Start with the coordinate chart, then select the background. The Kerr-Schild modules contain the curved implementations for each chart.

| Operation | Implementation |
| --- | --- |
| Cartesian | [cartesian.rs](src/metric/cartesian.rs), [cartesian_ks.rs](src/metric/cartesian_ks.rs) |
| Cylindrical | [cylindrical.rs](src/metric/cylindrical.rs), [cylindrical_ks.rs](src/metric/cylindrical_ks.rs) |
| Spherical | [spherical.rs](src/metric/spherical.rs), [spherical_ks.rs](src/metric/spherical_ks.rs) |

## Notes

Christoffel symbols are computed by automatic differentiation with `Dual`. Keep
that calculation tied to the metric definition when adding a chart, so there's
no separate set of hand-derived connection coefficients to maintain.
