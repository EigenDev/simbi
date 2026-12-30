# Constrained transport

The induction equation $\partial_t\mathbf B = -\nabla\times\mathbf E$ preserves $\nabla\cdot\mathbf B = 0$ exactly. A
cell-centered finite-volume update preserves it only to truncation error, and the resulting
monopoles drive unphysical forces along the field. Constrained transport (CT; Evans & Hawley 1988)
keeps the discrete divergence at machine zero by construction. The magnetic field is stored as
fluxes through cell faces and updated by the circulation of the electric field around each face.

## Where the field lives

| Quantity | Location | Field |
|---|---|---|
| normal magnetic field $B_d$ | the faces normal to axis $d$ | `bface[d]` |
| electric field $E$ | cell edges | `efield` |
| cell-centered field | cell centers, derived | `bcell` |
| induction fluxes | faces, from the Riemann solver | `bflux[d]` |

The face fields are the evolved quantity. The cell field is
$B_{\rm cell} = \tfrac12(B_{\rm face,lo} + B_{\rm face,hi})$ along each axis, recomputed after every curl,
and is what reconstruction and recovery read.

## The update

Stokes' theorem on a face gives

$$\partial_t\Phi_{\rm face} = -\oint_{\partial\,\rm face}\mathbf E\cdot d\boldsymbol\ell,$$

discretized with the edge lengths and face areas of the chart. In Cartesian coordinates, for a face
normal to axis $a$ with transverse axes $p_1, p_2$,

$$B_a \mathrel{+}= \Delta t\left[\frac{E_{p_1}(c + e_{p_2}) - E_{p_1}(c)}{\Delta x_{p_2}} -
\frac{E_{p_2}(c + e_{p_1}) - E_{p_2}(c)}{\Delta x_{p_1}}\right].$$

Each edge appears in the update of exactly the faces around it, with opposite orientation in
neighboring faces. Summing the face updates over the boundary of a cell therefore cancels every
edge term, and the discrete divergence of the update is zero. The same holds in every chart:
cylindrical $(R, z)$ and $(R, \phi)$, and spherical with the $r\sin\theta$ length on azimuthal edges. On a
curved spacetime the densitized edge field is divided by the face $\sqrt\gamma$. Faces of zero area, on
the axis or at the origin, keep their value.

The test suite checks the identity $\nabla\cdot(\nabla\times\cdot) = 0$ symbolically. A checker in
`symbi-ir/src/proof/` extracts the curl kernel as a linear form in the edge values, applies the
divergence stencil symbolically, and checks that the result is the zero polynomial. Bug-injection
tests confirm that a broken stencil fails it.

## Edge electric fields

The ideal electric field is $\mathbf E = -\mathbf v\times\mathbf B$. The Riemann solver supplies it at faces
through the induction flux. The edge value has to combine the four faces and four cells around the
edge, and that combination decides the stability and dissipation of the scheme. SIMBI has two
constructions, selected with `ct_method`.

### Contact (Gardiner & Stone 2005), the default

With the four face values $E_{n,s,e,w}$ around an edge and the cell values
$E = v_yB_x - v_xB_y$,

$$E_{\rm edge} = \tfrac14(E_s + E_n + E_w + E_e) + \tfrac18\left[(\delta_W - \delta_E) + (\delta_S -
\delta_N)\right].$$

Each correction $\delta = \tfrac12\left[(a + b) + \sigma(a - b)\right]$ chooses between the two candidates
$a, b = 2(E_{\rm face} - E_{\rm cell})$ on either side of the edge by the sign of the mass flux $f$ through
the face: upwind with respect to the contact. The sign is the soft switch
$\sigma = f/(|f| + \epsilon)$ with $\epsilon = 32\,\epsilon_{\rm mach}\max|f|$. Newtonian MHD on Cartesian grids also
sets $\sigma = 0$ when $|f|$ is within round-off, so a static field is not upwinded on noise.

### UCT (Mignone & Del Zanna 2021)

Upwind constrained transport builds the edge field from the transverse field reconstructed to the
edge from each side, weighted by the wave speeds:

$$E_z = -v_x\left(a^x_LB_y^W + a^x_RB_y^E\right) + \left(d^x_RB_y^E - d^x_LB_y^W\right) + v_y\left(a^y_LB_x^S +
a^y_RB_x^N\right) - \left(d^y_RB_x^N - d^y_LB_x^S\right).$$

With the HLL coefficients

$$a_L = \frac{a^+}{a^+ + a^-},\qquad a_R = \frac{a^-}{a^+ + a^-},\qquad d = \frac{a^+a^-}{a^+ + a^-},$$

and edge speeds $a^\pm$ taken as the maximum over the four surrounding cells. The staggered field is
reconstructed half a cell to the edge by a one-sided limited slope, which needs two transverse ghost
layers. The `WaveSpeeds` phase stores the per-cell speeds this construction reads.

The edge-field family follows the gas solver (`edge_emf_kernel_name` in
`symbi-substrate/src/regimes/mhd_substrate/edges.rs`):

| Spacetime | `ct_method` | Solver | Regime | Edge field |
|---|---|---|---|---|
| flat | `contact` | any | NMHD, IMHD, Cartesian | `{nmhd,imhd}_edge_emf`, with the round-off band on $\sigma$ |
| flat | `contact` | any | otherwise | `rmhd_edge_emf`, the regime-generic contact form |
| flat | `uct` | HLLD | NMHD | five-wave HLLD edge field (Mignone & Del Zanna, eqs. 44-46) |
| flat | `uct` | HLLD | IMHD | four-wave isothermal HLLD edge field (their Appendix A): no contact mode, the central state from the HLL average |
| flat | `uct` | HLLD | RMHD | the five-wave wave sum of Mignone, Ugliano & Bodo (2009) |
| flat | `uct` | HLLE, HLLC, HLLC+ | any | `rmhd_edge_emf_uct`, the regime-generic HLL edge field |
| curved | `uct` | HLLD | RMHD | the wave sum in a local orthonormal frame, densitized |
| curved | `uct` | other | RMHD | the densitized HLL edge field |
| curved | `contact` | any | RMHD | the densitized contact form |

The five-wave description applies to the adiabatic regimes. Isothermal MHD has no energy equation
and so no contact wave; its HLLD fan has four waves. HLLC and HLLC+ use the HLL edge field: for
$B_n \ne 0$ the HLLC contact does not resolve the transverse field, so its induction flux equals the
HLL one. A UCT-HLLC kernel for NMHD (`nmhd_edge_emf_uct_hllc_gv`) is baked, and no dispatch route
selects it.

## Constrained transport in the stage

The stage table has three CT phases after the Godunov update:

1. **`StageEmf`** completes the edge field, adding the resistive contribution $\eta\mathbf J$.
2. **`AxisEmf`** reconciles edges that lie on a coordinate axis (a spherical pole or the
   cylindrical $R = 0$ line). Several cells around the axis carry their own copy of such an edge.
   All copies receive the weighted mean
   $$E = \frac{\sum_k w_kE_k}{\sum_kw_k},\qquad w_k = \tfrac12(\Delta\phi_{k-1} + \Delta\phi_k),$$
   summed in ascending azimuth, independent of how the azimuth is partitioned across tiles. A
   driver that splits a ring across tiles stops the stage here and reconciles across them. The curl
   requires a `RingsReconciled` token, which only a reconciliation can create.
3. **`StageCurl`** applies the curl to the faces and recomputes the cell field.

```mermaid
flowchart LR
    flux["flux<br/>face fluxes and<br/>induction fluxes"] --> ef["efield<br/>edge field from<br/>faces and cells"]
    flux --> god["godunov_stage<br/>gas update"]
    ef --> semf["stage_emf<br/>resistive part"]
    god --> semf
    semf --> aemf["axis_emf<br/>one value per<br/>axis edge"]
    aemf -->|"RingsReconciled"| curl["stage_curl<br/>faces, then<br/>cell field"]
```

*The magnetic path through a stage. Faces are advanced only by the curl of a single, complete,
reconciled edge field.*

With RK2, the predictor saves its edge field $E^n$ and the step-entry faces $B^n$, and curls to $B^*$.
The corrector averages $E = \tfrac12(E^n + E^*)$ and curls once from $B^n$. Forward Euler curls directly.

Constrained transport supports forward Euler and SSP-RK2. The stage tag (`stage_tag` in
`symbi-march/src/step.rs`) is 0 for Euler, 1 for the predictor, 2 for the corrector, and 3 for any
stage between them. The anchor and averaging rules above are defined for tags 0, 1, and 2 only. An
SSP-RK3 table would need the convex stage combination applied to the face fields as well, with $B^n$
kept as the anchor across all three stages. An MHD run with RK3 stops at a runtime assertion
before it can produce a field; a named refusal at admission is the intended behavior.

## Energy transport through the edge field

In RMHD the energy equation carries the electromagnetic energy flux. On a supported configuration
SIMBI can take that flux from the same edge field that drives the induction, so the magnetic energy
the curl moves and the energy the gas equation records agree. Each in-plane induction contribution
to the face energy flux is replaced,

$$F_E \leftarrow F_E^{\rm fan} + \sum_t\left(\bar E_{\rm oriented} - F^{\rm fan}[B_t]\right)B_t^{\rm resolved},$$

where $\bar E$ is the mean of the two edge fields incident on the face and $B_t^{\rm resolved}$ the field
the Riemann solver resolved at the face. The stage then uses `POYNTING_PIPELINE`, in which the edge
solve is the last writer of the face flux. A first-order correction rebuilds the energy flux from
the spliced faces and edges.

The rule is applied automatically, and only, on a single unrefined, stationary Cartesian CPU grid in
2D or 3D, double precision, flat spacetime, ideal gas with $\gamma = 4/3$, HLLE or HLLD, PLM, RK2, undriven
boundaries, and no sources, perturbations, equilibrium target, diffusion, or bodies (`symbi-py/src/poynting.rs`). The checkpoint
attribute `poynting_energy_flux` records whether it was used, and a restart refuses a change.

## Refinement

At a coarse-fine interface the coarse edge field and the time-integrated fine edge fields disagree.
An EMF register accumulates the mismatch,

$$\delta\Phi_{\rm edge} = \sum_{\rm substeps}\Delta t_f\,\bar E_f - \Delta t\,E_c,$$

and corrects the adjacent coarse faces with the curl coefficients, so the composite divergence stays
at machine zero. Fine faces created by prolongation use the divergence-free reconstruction of
Balsara (2001). Refined MHD is Cartesian.

## Where it lives

| Piece | Code |
|---|---|
| Face, edge, and curl geometry | `symbi-discretize/src/constrained_transport.rs`, `symbi-discretize/src/gv/ct_emf/curl.rs` |
| Cell field from faces | `symbi-discretize/src/gv/ct_emf/cell_field.rs` |
| Contact EMF | `symbi-discretize/src/constrained_transport/emf.rs`, `symbi-discretize/src/gv/ct_emf/contact.rs` |
| UCT | `symbi-discretize/src/gv/ct_emf/` (`uct_master_emf`, `uct_hll_coeffs`) |
| Kernel selection | `symbi-substrate/src/regimes/mhd_substrate/edges.rs` |
| RK2 predictor and corrector | `symbi-substrate/src/regimes/mhd_substrate/predictor.rs` |
| Axis rings | `symbi-sim/src/axis_ring.rs` |
| Resistivity | `symbi-discretize/src/gv/ct_emf/resistive.rs` |
| EMF register | `symbi-refinement/src/refinement/emf_register.rs` |
| Symbolic divergence proof | `symbi-ir/src/proof/` |
