// =============================================================================
// uct_gr.rs
//
// supply curved face states and transport weights to the relativistic HLLD wave sum.
//
// usage:
//   use crate::gv::rmhd_edge_emf_uct_hlld_gr_gv;
// =============================================================================

use symbi_algebra::algebra::Numeric;

use super::super::{
    Coords, Gv, HlldStates, IdealGas, MhdPrim, NodeId, Spacetime, Spacing, Tensor, TraceCx,
    gv_axis_face_at, hlld_rmhd_states_gr_ortho,
};
use super::uct_rmhd::rmhd_edge_emf_uct_hlld_impl;
use super::{EmfFace, WaveSumChart, gr_adm_at, gr_ct_plane, gr_plane_pos, gr_spatial_metric_at};
use symbi_ir::{KernelProgram, SweepAxis};

/// the curved-spacetime 2.5D poloidal-plane chart (schwarzschild + spinning kerr): per-face
/// orthonormal-frame MUB09 fans at each riemann's own face metric, moving-interface speeds
/// beta^n/alpha from the face ADM data, and the corner sqrt(gamma) densitization. the prim is
/// assembled in world order (v[pc] = ..), the fan solves along the world normal (dir = pc), and
/// the shift/transverse fields address the physical axes; offsets/reconstructions stay in grid
/// space via (g1, g2). contiguous axes [0,1] give (pc1,pc2,g1,g2) = (0,1,0,1); the gapped (R,z)
/// set [0,2] gives (2,0,1,0) and rides the same indexing. positions are (grid-0, grid-1)
/// coordinate pairs mapped to world points via [`gr_plane_pos`].
struct Gr2dWaveSum<'a> {
    spacetime: Spacetime,
    coords: Coords,
    spacing: &'a [Spacing],
    axes: &'a [usize],
    g1: usize,
    g2: usize,
    pc1: usize,
    pc2: usize,
    out: usize,
    // traced positions stashed as raw graph node ids; readers rebrand them with cx.gv.
    corner: Option<(NodeId, NodeId)>,
    face_pos: [Option<(NodeId, NodeId)>; 4],
}

impl WaveSumChart for Gr2dWaveSum<'_> {
    fn components(&self) -> (usize, usize, usize) {
        (self.pc1, self.pc2, self.out)
    }
    // the corner (grid-0 face, grid-1 face) — the advective-EMF densitization point.
    fn corner_prelude<'t>(&mut self, cx: TraceCx<'t>, _half: Gv<'t>) {
        let r_f = gv_axis_face_at(cx, 0, self.spacing[0], 0);
        let th_f = gv_axis_face_at(cx, 1, self.spacing[1], 0);
        self.corner = Some((r_f.node(), th_f.node()));
    }
    // the world position of the face point: the face's grid axis sits on the face (offset 0), the
    // other grid axis on a cell center — the ADM data and the fan's metric are read at each
    // riemann's own face center, matching the gas HLLD flux. vf = beta^n/alpha is zero for the
    // zero-shift schwarzschild chart and for the theta-direction fan (beta^theta = 0).
    fn face_vf<'t>(&mut self, cx: TraceCx<'t>, face: EmfFace, half: Gv<'t>) -> Gv<'t> {
        let (fa, co) = face.grid(self.g1, self.g2);
        let ca = 1 - fa;
        let cell = |d: usize, o: i64| {
            (gv_axis_face_at(cx, d, self.spacing[d], o)
                + gv_axis_face_at(cx, d, self.spacing[d], o + 1))
                * half
        };
        let mut c = [Gv::ZERO; 2];
        c[fa] = gv_axis_face_at(cx, fa, self.spacing[fa], 0);
        c[ca] = cell(ca, co);
        let (alpha, _, beta) = gr_adm_at(
            cx,
            self.spacetime,
            self.coords,
            gr_plane_pos(self.coords, self.axes, c[0], c[1]),
        );
        self.face_pos[face.idx()] = Some((c[0].node(), c[1].node()));
        beta[face.normal(self.pc1, self.pc2)] / alpha
    }
    fn face_states<'t>(
        &mut self,
        cx: TraceCx<'t>,
        face: EmfFace,
        eos: &IdealGas<Gv<'t>>,
        l: &MhdPrim<Gv<'t>, 3>,
        r: &MhdPrim<Gv<'t>, 3>,
    ) -> HlldStates<Gv<'t>, 3> {
        let (c0, c1) = self.face_pos[face.idx()].expect("face_vf traces the face position first");
        let m = gr_spatial_metric_at(
            cx,
            self.spacetime,
            self.coords,
            gr_plane_pos(self.coords, self.axes, cx.gv(c0), cx.gv(c1)),
        );
        hlld_rmhd_states_gr_ortho(eos, l, r, face.normal(self.pc1, self.pc2), &m)
    }
    fn transport<'t>(&mut self, cx: TraceCx<'t>) -> (Gv<'t>, Gv<'t>, Gv<'t>, Gv<'t>) {
        let (r_f, th_f) = self.corner.expect("corner_prelude traces the corner first");
        let (alpha_c, sqrtg_c, beta_c) = gr_adm_at(
            cx,
            self.spacetime,
            self.coords,
            gr_plane_pos(self.coords, self.axes, cx.gv(r_f), cx.gv(th_f)),
        );
        (alpha_c, sqrtg_c, beta_c[self.pc1], beta_c[self.pc2])
    }
}

/// the curved-spacetime UCT-HLLD edge EMF (the wave-sum dissipative form, M&DZ Eq. 39) for the
/// 2.5D (r, theta) poloidal plane — the sharp, alfven-resolving GR-UCT EMF. mirrors the flat
/// `rmhd_edge_emf_uct_hlld_gv` with three GR generalizations (gr-hlld): (1) the per-face
/// HLLD riemann uses the orthonormal-frame MUB09 solver `hlld_rmhd_states_gr_ortho(.., &face_metric)`
/// — the flat star fields + speeds map back to the coordinate frame (fields /sqrt(g_i), speeds
/// /sqrt(g_n)) so the wave-sum telescopes exactly to the coordinate HLLD B_t flux (proven,
/// riemann/hlld.rs); (2) the advective velocity is the transport velocity vtilde = alpha v - beta
/// (spinning kerr carries a radial shift; schwarzschild is zero-shift), and the wave-sum fan speeds
/// enter relative to the moving interface vf = beta^r/alpha, matching the shifted gas HLLD flux;
/// (3) the whole coordinate EMF is densitized by sqrt(gamma)(corner) -> Etilde_phi (the same corner-
/// densitization as the gr-uct-hll EMF; the corner-averaged Phi (Eq. 34) is a corner quantity).
/// schwarzschild + spinning kerr — the kerr-schild 2D MHD row is unbaked. the per-face metrics sit at
/// each riemann's face center, matching the gas HLLD flux. baked per spacing.
pub fn rmhd_edge_emf_uct_hlld_gr_gv(
    spacetime: Spacetime,
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
) -> KernelProgram {
    let (pc1, pc2, g1, g2) = gr_ct_plane(axes);
    let out = 3 - pc1 - pc2;
    rmhd_edge_emf_uct_hlld_impl(
        2,
        g1,
        g2,
        Some(&mut Gr2dWaveSum {
            spacetime,
            coords,
            spacing,
            axes,
            g1,
            g2,
            pc1,
            pc2,
            out,
            corner: None,
            face_pos: [None; 4],
        }),
    )
}

/// the curved-spacetime full-3D chart along edge axis `dir` (identity chart: world component ==
/// grid axis, so pc1/pc2 = g1/g2 and the out-of-plane prim component is `dir`). positions are
/// world 3-vectors: the edge is cell-centered along `dir` and cornered on the transverse pair;
/// per-face fans, moving-interface speeds and the corner densitization follow the 2.5D chart.
struct Gr3dWaveSum<'a> {
    dir: usize,
    spacetime: Spacetime,
    coords: Coords,
    spacing: &'a [Spacing],
    g1: usize,
    g2: usize,
    // traced positions stashed as raw graph node ids; readers rebrand them with cx.gv.
    corner: Option<[NodeId; 3]>,
    face_pos: [Option<[NodeId; 3]>; 4],
}

impl Gr3dWaveSum<'_> {
    fn a_f<'t>(&self, cx: TraceCx<'t>, ax: usize, o: i64) -> Gv<'t> {
        gv_axis_face_at(cx, ax, self.spacing[ax], o)
    }
    fn a_c<'t>(&self, cx: TraceCx<'t>, ax: usize, o: i64, half: Gv<'t>) -> Gv<'t> {
        (self.a_f(cx, ax, o) + self.a_f(cx, ax, o + 1)) * half
    }
}

impl WaveSumChart for Gr3dWaveSum<'_> {
    fn components(&self) -> (usize, usize, usize) {
        (self.g1, self.g2, self.dir)
    }
    // the edge midpoint: cell-centered along `dir`, faces on the transverse pair — the
    // advective-EMF densitization point.
    fn corner_prelude<'t>(&mut self, cx: TraceCx<'t>, half: Gv<'t>) {
        let mut xc = [Gv::ZERO; 3];
        xc[self.dir] = self.a_c(cx, self.dir, 0, half);
        xc[self.g1] = self.a_f(cx, self.g1, 0);
        xc[self.g2] = self.a_f(cx, self.g2, 0);
        self.corner = Some(xc.map(|v| v.node()));
    }
    // the 3d position of the face point: the face's grid axis on the face, the other transverse
    // axis on a cell center, the edge axis cell-centered.
    fn face_vf<'t>(&mut self, cx: TraceCx<'t>, face: EmfFace, half: Gv<'t>) -> Gv<'t> {
        let (fa, co) = face.grid(self.g1, self.g2);
        let ca = if fa == self.g1 { self.g2 } else { self.g1 };
        let mut c = [Gv::ZERO; 3];
        c[self.dir] = self.a_c(cx, self.dir, 0, half);
        c[fa] = self.a_f(cx, fa, 0);
        c[ca] = self.a_c(cx, ca, co, half);
        let pos = Tensor::new(c);
        let (alpha, _, beta) = gr_adm_at(cx, self.spacetime, self.coords, pos);
        self.face_pos[face.idx()] = Some(c.map(|v| v.node()));
        beta[face.normal(self.g1, self.g2)] / alpha
    }
    fn face_states<'t>(
        &mut self,
        cx: TraceCx<'t>,
        face: EmfFace,
        eos: &IdealGas<Gv<'t>>,
        l: &MhdPrim<Gv<'t>, 3>,
        r: &MhdPrim<Gv<'t>, 3>,
    ) -> HlldStates<Gv<'t>, 3> {
        let ids = self.face_pos[face.idx()].expect("face_vf traces the face position first");
        let pos = Tensor::new(ids.map(|id| cx.gv(id)));
        let m = gr_spatial_metric_at(cx, self.spacetime, self.coords, pos);
        hlld_rmhd_states_gr_ortho(eos, l, r, face.normal(self.g1, self.g2), &m)
    }
    fn transport<'t>(&mut self, cx: TraceCx<'t>) -> (Gv<'t>, Gv<'t>, Gv<'t>, Gv<'t>) {
        let ids = self.corner.expect("corner_prelude traces the corner first");
        let corner = Tensor::new(ids.map(|id| cx.gv(id)));
        let (alpha_c, sqrtg_c, beta_c) = gr_adm_at(cx, self.spacetime, self.coords, corner);
        (alpha_c, sqrtg_c, beta_c[self.g1], beta_c[self.g2])
    }
}

/// the curved-spacetime UCT-HLLD edge EMF for the full 3D grid, along edge axis `dir` — the
/// wave-sum dissipative form (M&DZ Eq. 39) with the three GR generalizations of the 2D builder
/// (`rmhd_edge_emf_uct_hlld_gr_gv`): per-face orthonormal-frame MUB09 fans at each riemann's own
/// face metric, the transport velocity vtilde = alpha v - beta with the fan speeds relative to the
/// moving interface vf = beta^n/alpha, and the corner sqrt(gamma) densitization. identity chart
/// only (physical component == grid axis): the edge is cell-centered along `dir` and cornered on
/// the transverse pair (g1, g2) = (dir+1, dir+2) mod 3; the out-of-plane prim component is `dir`.
pub fn rmhd_edge_emf_uct_hlld_gr_3d_gv(
    dir: SweepAxis,
    spacetime: Spacetime,
    coords: Coords,
    spacing: &[Spacing],
) -> KernelProgram {
    assert!(
        coords == Coords::Cartesian,
        "the 3d GR UCT-HLLD EMF is baked for the cartesian charts"
    );
    let dir = dir.index();
    rmhd_edge_emf_uct_hlld_impl(
        3,
        (dir + 1) % 3,
        (dir + 2) % 3,
        Some(&mut Gr3dWaveSum {
            dir,
            spacetime,
            coords,
            spacing,
            g1: (dir + 1) % 3,
            g2: (dir + 2) % 3,
            corner: None,
            face_pos: [None; 4],
        }),
    )
}
