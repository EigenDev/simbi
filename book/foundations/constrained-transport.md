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

Relativistic MHD with HLLE on a flat 2D Cartesian grid replaces the switch with a continuous blend
(`continuous_contact_emf` in `symbi-discretize/src/constrained_transport/contact.rs`). With
$x = f/\max(|f|, w)$ the weight is the quintic

$$\sigma = \tfrac18\,x\left(15 - 10x^2 + 3x^4\right),$$

For $w > 0$ the weight reaches full upwinding at $|f| = w$ with zero slope and curvature.
At zero width, nonzero flux gives full upwinding and zero flux gives a centered average.

The two-wave speed factor is the geometric mean of the nonnegative leftward and rightward
signal speeds. Multiply it by the Euclidean norm of two terms to get $w$:

- half the mass-flux difference between opposite faces at the edge,
- the gap $\tfrac12(a-b)$ times the fourth root of the product of the two adjacent lab-frame
  mass densities.

The gap keeps the blend continuous when all four mass fluxes vanish together. With Poynting
transport, the curl and the energy flux use the same edge value.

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
| flat | `contact` | HLLE | RMHD, 2D Cartesian | `rmhd_edge_emf_continuous_2d_2`, the continuous blend |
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
    ef -.->|Poynting flux| god
    ef --> semf["stage_emf<br/>resistive part"]
    god --> semf
    semf --> aemf["axis_emf<br/>one value per<br/>axis edge"]
    aemf -->|"RingsReconciled"| curl["stage_curl<br/>faces, then<br/>cell field"]
```

*The dashed edge applies when CT also supplies the electromagnetic energy flux. The curl
advances the faces from one complete, reconciled edge field.*

### Stage weights

The faces follow the same Shu-Osher rows as the gas. Every stage curls one accumulated edge field
$W_i$ from the step-entry faces $B^n$:

$$B_i = B^n - \Delta t\,\nabla\times W_i,\qquad W_i = a_{c,i}\left(E_i + W_{i-1}\right),\qquad W_0 = 0.$$

Substituting $B_{i-1} = B^n - \Delta t\,\nabla\times W_{i-1}$ into the stage row
$B_i = a_{0,i}B^n + a_{c,i}(B_{i-1} - \Delta t\,\nabla\times E_i)$ and using $a_{0,i} + a_{c,i} = 1$ gives
this form exactly, because the discrete curl is linear. Each stage therefore adds one curl to $B^n$,
and the divergence stays at its initial value at every stage. The final weights are the gas flux
weights $w_i$ of [the discretization](discretization.md):

| Scheme | Accepted edge field |
|---|---|
| Euler | $E_1$ |
| RK2 | $\tfrac12 E_1 + \tfrac12 E_2$ |
| RK3 | $\tfrac16 E_1 + \tfrac16 E_2 + \tfrac23 E_3$ |

The stage completes its edge field, forms $W_i$ (`accumulate_emf`), saves the sum if another
stage follows (`save_stage_emf`), and curls it from the step-entry faces (`curl_stage_emf`).
A first-order correction recomputes the affected transfers. A retry starts from the restored
step entry. Only the accepted interval contributes to the refinement registers. In 2.5D the
cell-centered out-of-plane field takes its transverse induction with the same weights.

The ordinary SSP-RK3 driver accepts CT on flat Cartesian CPU grids in 2D and 3D, including
fixed refinement and decomposed grids. Relativistic MHD also requires the energy flux below.
`Timestepping::validate_for` in `symbi-sim/src/state/workspace.rs` checks this combination.

## Energy transport through the edge field

The Riemann solver and CT can give different induction fluxes at the same face. In RMHD the
Poynting rule replaces the in-plane induction contributions to the electromagnetic energy flux
with those derived from the CT edges. The face flux becomes

$$F_E \leftarrow F_E^{\rm fan} + \sum_t\left(\bar E_{\rm oriented} - F^{\rm fan}[B_t]\right)B_t^{\rm resolved},$$

where $\bar E$ is the mean of the two edge fields incident on the face and $B_t^{\rm resolved}$ the field
the Riemann solver resolved at the face. The stage then uses `POYNTING_PIPELINE`, in which the edge
solve is the last writer of the face flux. A first-order correction rebuilds the energy flux from
the spliced faces and edges.

The ordinary driver selects this flux in `symbi-py/src/poynting.rs` for Euler, RK2, and RK3
under the following conditions:

- Stationary, uniformly spaced Cartesian CPU grid in flat spacetime, in 2D or 3D.
- RMHD with an ideal gas at $\gamma=4/3$, PCM or PLM, HLLE or HLLD, and contact CT or UCT.
- Undriven boundaries and no configured sources, initial perturbation, equilibrium target,
  viscosity, resistivity, alpha transport, or immersed bodies.

The selection applies to both field precisions, including on refined grids, tiles, and workers.
Other admission checks still apply to each combination. Outside this scope ordinary Euler and
RK2 keep the Riemann flux. Ordinary RMHD with RK3 refuses the run. An edge-consistent energy
flux still requires a check that the updated state has physical primitives.

## Coupled prediction

`coupled_rk3` requests a separate RK3 execution plan. It predicts the fluid state, staggered
induction, and corner work over a common interval. The root clock advances after all levels
and workers accept the interval. A one-sided fan or invalid predictor sample selects ordinary RK3 transfers.
First-order correction takes precedence when a stage needs it. The
[checkpoint counters](checkpoint-format.md#coupled-predictor-state) distinguish those outcomes
from a retry.

This method uses source-free ideal RMHD with $\gamma=4/3$ on a periodic Cartesian square
with equal cell widths and at least four cells per side. It uses HLLE, contact CT, and PLM
with `plm_theta=1.5`. Both the CPU and GPU paths use Poynting transport. Dye, tracers, registered
reductions, conservation receipts, and the live monitor are outside this method's scope.

Nested rectangles refine by a factor of two. On a resident grid, each patch needs three parent
cells of clearance on each side for PPM prolongation. On a partitioned grid the launch plan
checks the required stencil against each owner's halos. Launched runs support up to three
levels including the root.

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
| Continuous contact blend | `symbi-discretize/src/constrained_transport/contact.rs` |
| Stage accumulation of the edge field | `symbi-substrate/src/regimes/mhd_substrate/predictor.rs` |
| Axis rings | `symbi-sim/src/axis_ring.rs` |
| Resistivity | `symbi-discretize/src/gv/ct_emf/resistive.rs` |
| EMF register | `symbi-refinement/src/refinement/emf_register.rs` |
| Symbolic divergence proof | `symbi-ir/src/proof/` |
