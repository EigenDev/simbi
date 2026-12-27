# From cells to faces

Paint the left half of a box red. Give all the gas the same velocity to the right. Which way does the dye move? Now put a tile boundary right through the paint line. Does your answer change?

## Follow one face

The cell carries a density and a dye concentration. The conserved dye density is their product. At each face, the gas solver supplies a signed mass flux. The sign selects the donor cell, and the dye flux is the mass flux times that cell's concentration.

```text
              positive mass flux
   left cell  ----------------->  right cell
   chi = 0.25        face         chi = 0.75
```

A mass flux of 2 carries 0.5 units of dye flux to the right. A mass flux of -2 carries 1.5 to the left. The two cells use the same transfer with opposite signs. On a nonuniform mesh, compare the total dye in each cell by including its volume. Two equal and opposite changes in density alone can give the wrong budget.

If first-order flux correction replaces a face flux, the donor can switch sides. Recompute the dye flux from the corrected mass flux and the stage-entry concentrations. Rescaling the old dye flux by the ratio of mass fluxes would retain the old donor. It also fails when the old mass flux is zero.

## Read the dependency

Start at `symbi-discretize/src/gv/godunov/chi.rs` under `src/crates`. The inputs tell you where the work belongs. A face needs the mass flux and the concentrations on its two sides. A cell update needs all its bounding dye fluxes. Concentration recovery needs the updated density and dye density.

```text
stage-entry concentrations   gas mass flux
                 |             |
                 +------v------+
                     dye flux
                        |
                  dye divergence
                        |
             updated dye density   updated gas density
                        |                |
                        +--------v-------+
                        new concentration
```

When the face sits on a cut, a neighbor supplies the missing concentration. A fine patch introduces another requirement. The coarse face must account for transport through the fine faces covering it. In the refinement test, the dye front must enter the patch before the composite conservation check can pass.

From `src`, run

```sh
cargo test --profile sci -p symbi --test recovery_plan --test refinement_dye
```

## Carry the measure with the flux

A face flux density, an integrated flux and an update per unit volume have different meanings. Keep track of what the field stores before multiplying by an area or dividing by a volume. On a cylindrical mesh, an angular interval and its physical arc length differ by a radius. Which factors belong in the face weight depends on the components used for the flux. A useful check is to repeat the same physical configuration in different length units and compare the dimensionless rates.

Magnetic transport adds another location to the picture. In constrained transport, the magnetic flux lives on faces. The faces incident on an edge must use a common edge electric field in their curl updates. Each edge then contributes twice with opposite orientations to the net flux out of a cell. This cancellation checks the magnetic divergence. Energy transport and the admissibility of the recovered gas each need their own checks.

[Previous · A gas that cools](laws.md) | [Next · The computation graph](graph.md)
