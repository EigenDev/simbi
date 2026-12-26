// =============================================================================
// build.rs
//
// trace the kernel families in bake/ and emit CPU Rust functions and
// backend-neutral IR into OUT_DIR. the registry pairs each kernel name
// with the generated code and serialized graph used by the runtime.
//
// usage:
//   cargo build -p symbi-aot
// =============================================================================

use std::fs;

use std::path::Path;

use std::sync::Mutex;

use symbi_ir::SweepAxis;

// collects (cpu_include_file, kernel_name) for every kernel emitted this run, so
// main() writes one registry module, sparing this crate from
// hand-maintaining include!/const lines. populated by write_both — the single
// emission chokepoint (write_kernel is only ever called through it). build.rs is
// single-threaded; the Mutex is just to satisfy `static` mutability.
static REGISTRY: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());

// every kernel's construction lives in symbi-discretize as a builder (iso_c2p,
// hlle_flux, rhd_hlle_flux, godunov_euler/snapshot/rk2, ...). build.rs only
// drives them: build the graph via a builder, then emit CPU Rust and IR.
use symbi_discretize::coords::FaceMotion;

use symbi_discretize::{
    Coords, EosArm, GeoSource, Recon, Spacetime, Spacing, body_feedback_drain_gv,
    body_feedback_grav_gv, body_feedback_gv, body_feedback_iso_gv, body_source_face_work_gv,
    body_source_gv,
    body_source_iso_gv, chi_c2p_gv, chi_flux_gv, chi_godunov_gv, chi_snapshot_gv,
    fofc_bflux_splice_gv, fofc_copy_gv, fofc_emf_splice_gv, fofc_exterior_flag_gv,
    fofc_flag_from_status_gv, fofc_select_gv, fofc_select_with_body_gv, fofc_splice_gv,
    geometric_momentum_source_probe_gv, geometry_probe_gv, godunov_mass_gv,
    imhd_edge_emf_gv, imhd_edge_emf_uct_hlld_gv, nmhd_edge_emf_gv, imhd_wave_speeds_cell_gv, inertial_momentum_probe_gv,
    iso_ghost_fill_gv, iso_wave_speed_map_gv, neumann_ghost_fill_gv, nmhd_edge_emf_uct_hllc_gv,
    nmhd_edge_emf_uct_hlld_gv, nmhd_wave_speed_map_gv, nmhd_wave_speeds_cell_gv,
    rhd_wave_speed_map_gv, rmhd_average_efield_gv, rmhd_bcell_from_bface_gv,
    rmhd_bcell_godunov_euler_gv, rmhd_bcell_godunov_rk2_gv, rmhd_ct_curl_2d_dir_gv,
    rmhd_ct_curl_2d_sph_gv, rmhd_ct_curl_3d_dir_gv, rmhd_ct_curl_cyl_rphi_gv,
    rmhd_ct_curl_cyl_rz_gv, rmhd_edge_emf_gv, rmhd_edge_emf_uct_gv, rmhd_edge_emf_uct_hlld_gv,
    rmhd_ghost_fill_gv, rmhd_resistive_emf_2d_gv, rmhd_resistive_emf_3d_dir_gv,
    rmhd_resistive_emf_cyl_rz_gv, rmhd_resistive_emf_ortho_gv, rmhd_save_efield_gv,
    rmhd_wave_speed_map_gv, rmhd_wave_speeds_cell_gv, robin_ghost_fill_gv, snapshot_gv,
    state_finite_probe_gv, wb_ghost_fill_gv,
};

use symbi_ir::emit::{Precision, Target, TargetConfig};

use symbi_ir::graph::Graph;

use symbi_ir::{
    KernelEmitInputs, emit_kernel_cpu, emit_kernel_cpu_serial, prepare,
    prepared_to_ir,
};

// the immersed-body kernels pack one slot per body; the count is owned by the
// runtime (symbi-ib) and imported here so codegen and runtime share one definition.
use symbi_ib::collection::MAX_SOURCE_BODIES;

// isothermal Euler godunov, in-place conserved update,
// dimension-generic. mass + one scalar law per momentum component, looped over
// `ndim` — each momentum component's flux is a vector whose divergence sums over
// the sweep axes (`finite_volume_scheme` lowers that D-generically). codegen
// instantiates this one builder per ndim rather than hardcoding a per-dimension
// scalar-momentum shortcut (the func_nd anti-pattern the original
// `iso_godunov_euler_1d` fell into); the dimension is only a generated
// kernel-instance name.
// the kernel-name suffix for a coordinate system (matches the runtime `coord_suffix` in
// regimes/substrate_kernels.rs): Cartesian is unsuffixed, spherical/cylindrical get
// `_sph`/`_cyl` (the area-weighted divergence + geometric source + per-cell CFL widths).
fn coords_suffix(coords: Coords) -> &'static str {
    symbi_discretize::kernel_slug::coord_suffix(coords.to_geometry())
}

// =============================================================================
// data-driven AOT bake matrix.
//
// `RegimeBuild` + `FamilyKind` declare every point in the fused-kernel bake
// matrix as data. the codegen loop in main() walks
// these tables x ndim and dispatches to the one `gen_godunov_euler_unified`
// chokepoint. adding a regime or a family is a row addition; adding a
// geometry is a column. zero copy-paste. RHD/RMHD + curvilinear extensions
// follow once their fused-source builders validate against the GPU.
// =============================================================================

/// one row in the regime bake table — the kernel-name prefix, whether the
/// regime carries an energy conservation law, and the regime spec the fused
/// specs are admitted against. iso (mass + mom only) sets `has_energy =
/// false`; adiabatic / RHD / RMHD set `true`.
struct RegimeBuild {
    prefix: &'static str,
    has_energy: bool,
    spec: &'static symbi_hydro::RegimeSpec,
}

/// every regime with AOT-baked fused-source kernels. RHD + RMHD slot in
/// as additional rows once their fused-source path validates on the GPU.
const REGIMES: &[RegimeBuild] = &[
    RegimeBuild {
        prefix: "iso",
        has_energy: false,
        spec: &symbi_hydro::ISO_NEWTONIAN_SPEC,
    },
    RegimeBuild {
        prefix: "adiabatic",
        has_energy: true,
        spec: &symbi_hydro::NEWTONIAN_SPEC,
    },
];

/// build-time identity of a fused-source family — one variant per AOT slug.
/// mirrors the runtime `symbi_source_compile::FusedSourceFamily` as a bare enum, carrying
/// zero runtime params: `source_specs(d, has_energy)` materializes the spec list
/// build.rs needs from the symbi-hydro factory functions, parameterized by
/// ndim + the regime's energy flag.
#[derive(Clone, Copy)]
enum FamilyKind {
    UniformAccel,
    PointMassGrav,
}

impl FamilyKind {
    fn slug(self) -> &'static str {
        match self {
            Self::UniformAccel => "uniform_accel",
            Self::PointMassGrav => "point_mass_grav",
        }
    }

    fn source_specs(
        self,
        d: usize,
        has_energy: bool,
    ) -> Vec<symbi_source_compile::source_spec::SourceSpec> {
        match self {
            Self::UniformAccel => {
                symbi_source_compile::source_spec::uniform_acceleration_sources(d, has_energy)
            }
            Self::PointMassGrav => {
                symbi_source_compile::source_spec::point_mass_gravity_sources(d, has_energy)
            }
        }
    }
}

/// every AOT-baked fused-source family. adding a family (accretion sink,
/// immersed-body gravity, ...) is one row here once the corresponding
/// `*_sources` factory + `FusedSourceFamily` variant exist.
const FUSED_FAMILIES: &[FamilyKind] = &[FamilyKind::UniformAccel, FamilyKind::PointMassGrav];

// a kernel instance's discretization config — the three facts that travel together per
// instance: the coordinate system, the vector-component count `ncomp`
// (the momentum/velocity DOF), and the grid-axis -> coordinate-role map `axes`. cartesian
// and spherical use the identity axes + ncomp = ndim (the grid axes are the coordinates);
// cylindrical r-z axisymmetric decouples them — a 2-axis (r,z) grid carrying a 3-component
// velocity (v_r, v_phi, v_z), phi folded as a symmetry coordinate that carries the swirl.
#[derive(Clone)]
struct Geom {
    coords: Coords,
    ncomp: u8,
    axes: Vec<usize>,
    // per-grid-axis spacing (len == naxes == ndim). defaults to all-uniform;
    // override with `with_spacing` for the log-radial spherical instances.
    spacing: Vec<Spacing>,
    // the spacetime background. defaults to Minkowski (flat); `.schwarzschild()` selects the curved
    // variant -> the densitization/lapse kernel branch + a `_schw` slug tag.
    spacetime: Spacetime,
    // a cartesian plane carrying a third velocity component in the lifted newtonian families; the
    // MHD families on the same layout keep their own names
    newtonian_lift: bool,
}

impl Geom {
    // the common shape: identity-or-decoupled axes with all-uniform spacing, flat spacetime.
    fn make(coords: Coords, ncomp: u8, axes: Vec<usize>) -> Self {
        let spacing = vec![Spacing::Uniform; axes.len()];
        Self {
            coords,
            ncomp,
            axes,
            spacing,
            spacetime: Spacetime::Minkowski,
            newtonian_lift: false,
        }
    }

    // select the ingoing Kerr-Schild spacetime (horizon-penetrating: lapse 1/sqrt(1+2M/r), radial
    // shift beta^r = 2M/(r+2M), gamma_rr = 1+2M/r); the spatial `coords` stay Spherical. selects the
    // shift-advection-flux + KS densitization/wavespeed kernel branch + a `_ks` slug tag. relativistic
    // regimes only.
    fn schwarzschild_ks(mut self) -> Self {
        self.spacetime = Spacetime::SchwarzschildKS;
        self
    }

    // select the spinning kerr spacetime (ingoing kerr-schild coords: theta-dependent lapse
    // 1/sqrt(1 + 2Mr/Sigma), radial shift, non-diagonal gamma_{r phi}); swirl (DOF = 3) only —
    // the frame dragging needs the azimuthal momentum. `_kerr` slug; `kerr_spin` kernel scalar.
    fn kerr(mut self) -> Self {
        self.spacetime = Spacetime::KerrKS;
        self
    }

    // the spacetime slug tag appended to the kernel name (after the spatial geom suffix), so the
    // bake name matches the runtime select. flat -> "" (existing kernels unchanged).
    fn spacetime_suffix(&self) -> &'static str {
        symbi_discretize::kernel_slug::spacetime_slug(self.spacetime.to_spacetime())
    }

    fn cart(ndim: u8) -> Self {
        Self::make(Coords::Cartesian, ndim, (0..ndim as usize).collect())
    }
    fn sph(ndim: u8) -> Self {
        Self::make(Coords::Spherical, ndim, (0..ndim as usize).collect())
    }
    // a cartesian plane with an out-of-plane velocity, the lifted newtonian layout
    fn cart_lift() -> Self {
        let mut geom = Self::make(Coords::Cartesian, 3, vec![0, 1]);
        geom.newtonian_lift = true;
        geom
    }
    // spherical axisymmetric swirl: 2-axis grid (r, theta) -> coords [0, 1], 3-component
    // momentum (the azimuthal v_phi is the out-of-plane DOF — rotating GR flows: tori,
    // spinning-hole accretion). ncomp > naxes -> "_sph_swirl".
    fn sph_swirl() -> Self {
        Self::make(Coords::Spherical, 3, vec![0, 1])
    }
    // identity-axis instance at an arbitrary coordinate system (ncomp == ndim, the
    // grid axes are the coordinates) — the body-source / geometry-probe shape.
    fn identity(coords: Coords, ndim: u8) -> Self {
        Self::make(coords, ndim, (0..ndim as usize).collect())
    }
    // cylindrical r-z axisymmetric: 2-axis grid (r,z) -> coords [0,2], 3-component velocity
    // (the swirl v_phi is carried as the out-of-plane DOF). ncomp > naxes -> "_cyl_rz".
    fn cyl_rz() -> Self {
        Self::make(Coords::Cylindrical, 3, vec![0, 2])
    }
    // cylindrical r-z axisymmetric without swirl: 2-axis grid (r,z) -> coords [0,2], 2-component
    // velocity (v_r, v_z) in slots (0, 1). the declared plane selects the geometry ->
    // "_cyl_rz_compact".
    fn cyl_rz_compact() -> Self {
        Self::make(Coords::Cylindrical, 2, vec![0, 2])
    }
    // cylindrical r-phi disk: 2-axis grid (r,phi) -> coords [0,1], 2-component velocity
    // (the natural cylindrical 2D plane). ncomp == naxes -> "_cyl".
    fn cyl_rphi() -> Self {
        Self::make(Coords::Cylindrical, 2, vec![0, 1])
    }
    // cylindrical r-phi disk MHD: 2-axis grid (r,phi) -> coords [0,1], 3-component B/velocity
    // (the out-of-plane vertical B_z / v_z is the lifted DOF). ncomp > naxes but axes=[0,1]
    // -> "_cyl_rphi" (distinct from r-z [0,2]; both are DOF=3 so the suffix keys on the axes).
    fn cyl_rphi_mhd() -> Self {
        Self::make(Coords::Cylindrical, 3, vec![0, 1])
    }
    // cylindrical 1D radial: r only (coords [0]), 1-component velocity. the radial
    // hoop-pressure source + area ~ r divergence. ncomp == naxes -> "_cyl".
    fn cyl_1d() -> Self {
        Self::make(Coords::Cylindrical, 1, vec![0])
    }
    // cylindrical 3D (r,phi,z): full natural plane, coords [0,1,2], 3-component velocity.
    // ncomp == naxes -> "_cyl" (NDIM=3 disambiguates from the 2D _cyl in the name).
    fn cyl_3d() -> Self {
        Self::make(Coords::Cylindrical, 3, vec![0, 1, 2])
    }
    // override the default all-uniform spacing (e.g., a log-radial spherical grid).
    fn with_spacing(mut self, spacing: Vec<Spacing>) -> Self {
        self.spacing = spacing;
        self
    }
    // the cylindrical 2D plane is keyed on the axis set (matching the runtime mhd_geom_suffix):
    // r-z axisymmetric [0,2] -> "_cyl_rz" (out-of-plane phi); r-phi disk MHD [0,1] with the DOF
    // lift (ncomp>naxes) -> "_cyl_rphi" (out-of-plane z). the natural hydro disk [0,1] DOF==naxes
    // and 1D/3D stay "_cyl" (DOF==ndim, matching the hydro geom_suffix). both 2D MHD planes are
    // DOF=3, so it is the axes — not ncomp-vs-naxes alone — that tell them apart.
    fn suffix(&self) -> &'static str {
        if self.newtonian_lift {
            return symbi_discretize::kernel_slug::newtonian_lift_suffix(
                self.coords.to_geometry(),
                self.ncomp as usize,
                self.axes.len(),
            );
        }
        symbi_discretize::kernel_slug::plane_suffix(
            self.coords.to_geometry(),
            self.ncomp as usize,
            &self.axes,
        )
    }
}

// the MHD kernel-name geometry slug — mirrors the runtime dispatch's `mhd_geom_suffix`
// (substrate). MHD B is always a 3-vector, so a spherical 2D MHD grid is the normal
// MHD case, named "_sph" (matching the dispatch), not the hydro "_sph_swirl" DOF-lift. only
// the GR hydro swirl (rhd prefix) uses "_sph_swirl". keeps the flat 2D spherical MHD bake+dispatch
// consistent (cartesian/cylindrical/3D-spherical are identical to geom.suffix()).
fn mhd_geom_slug(geom: &Geom) -> &'static str {
    symbi_discretize::kernel_slug::mhd_geom_suffix(geom.coords.to_geometry(), &geom.axes)
}

// instantiate a const-generic gv builder at a runtime dimension count (grid ndim or
// momentum ncomp, 1..=3): the builders carry the count as a const parameter, so the
// runtime value is matched once onto the three monomorphizations.
macro_rules! gv_dim {
    ($n:expr, $($seg:ident)::+ $(, $arg:expr)* $(,)?) => {
        match $n {
            1 => $($seg)::+::<1>($($arg),*),
            2 => $($seg)::+::<2>($($arg),*),
            3 => $($seg)::+::<3>($($arg),*),
            n => panic!("{}: unsupported dimension {n}", stringify!($($seg)::+)),
        }
    };
}

// every gen_* emits a GV-traced kernel through `emit_gv` — Gv is the sole IR front end.

// the emit chokepoint for a gv-traced kernel (symbi-hydro physics instantiated at S=Gv): the
// `GvKernel` already carries the graph + the ABI manifest (field inputs, scalar params, coord
// axes), so the gen just asserts the graph is clean and write_both's it with the recorded
// manifest.
fn emit_gv(out_dir: &str, kernel_name: &str, ndim: u8, program: &symbi_ir::KernelProgram) {
    let k = program.kernel();
    let device_preamble = symbi_discretize::kernel_device_preamble(kernel_name);
    let writes: &[symbi_ir::KernelWrite] = program.writes();
    assert!(
        !k.graph().has_errors(),
        "{kernel_name} (gv) graph errors: {:?}",
        k.graph().errors()
    );
    // the smem tile intent (per-axis slab declared by the
    // builder via with_tile_spec) is opt-in behind SYMBI_GPU_SMEM, so the default
    // build stays byte-identical (flat) until the GPU smem path is hardware-validated.
    // the `rerun-if-env-changed` in `main` keeps the A/B honest — without it cargo
    // would silently reuse a cached build and invalidate a smem-on-vs-off comparison.
    let tile_spec = if std::env::var_os("SYMBI_GPU_SMEM").is_some() {
        k.infer_tile_spec()
    } else {
        None
    };
    write_both_with_support(
        out_dir,
        k.graph(),
        &KernelEmitInputs {
            kernel_name,
            ndim,
            target: TargetConfig {
                target: Target::Cuda,
                precision: Precision::F64,
            },
            coalesce_layout: symbi_discretize::kernel_coalesces_layout(kernel_name),
            field_inputs: k.field_inputs(),
            scalar_params: k.scalar_params(),
            field_writes: &writes,
            coord_components: k.coord_components(),
            device_preamble: &device_preamble,
            tile_spec: tile_spec.as_ref(),
        },
        k.output_support(),
        k.numerical_policy(),
    );
}

fn main() {
    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR not set");
    base_kernels::emit(&out_dir);
    curved_kernels::emit(&out_dir);
    hydro_kernels::emit(&out_dir);
    magnetic_kernels::emit(&out_dir);
    chart_kernels::emit(&out_dir);

    // log-radial curvilinear MHD needs no separate bake: the uniform curvilinear MHD kernels above
    // (1D sph/cyl, 2D r-theta / cyl r-z / cyl r-phi) branch on the per-axis `map_kind` runtime
    // scalar, so a log-radial grid selects the log face map in the same kernel.

    // emit the single registry from everything generated above — replaces the
    // hand-maintained include!/const lines in lib.rs.
    write_registry(&out_dir);
    // staleness fix: the emitted kernels are a pure function of the substrate physics
    // (symbi-hydro carrier fns + symbi-discretize gv builders + symbi-ir emitter), none
    // of which live in this package. a build script's default `rerun-if` scope covers
    // only this package's own files (Cargo book); a build-dependency recompile falls
    // outside that scope, contrary to the prior comment here. that left the generated CPU+CUDA
    // kernels stale after any gv-builder / physics edit (GPU-vs-CPU mismatch / gpu=0 until
    // a manual `cargo clean -p symbi-aot`). watch the substrate source explicitly so any
    // physics change regenerates the kernels. emitting any rerun-if-changed disables
    // the default whole-package watch, so build.rs is listed too.
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=bake");
    // GPU smem tiling opt-in. same A/B-honesty reason.
    println!("cargo:rerun-if-env-changed=SYMBI_GPU_SMEM");
    // part-1 loop-lowering: bounds-check-free field access (the ~8x spike win).
    println!("cargo:rerun-if-env-changed=SYMBI_UNCHECKED_LOADS");
    // debug-emit-knobs gates the three a/b env knobs; only track them for rebuild when the feature is on. off (default) = the build reads none of these envs, so no need to invalidate on change.
    if std::env::var_os("CARGO_FEATURE_DEBUG_EMIT_KNOBS").is_some() {
        println!("cargo:rerun-if-env-changed=SYMBI_TILE_CPU");
        println!("cargo:rerun-if-env-changed=SYMBI_VEC_LOOP");
        println!("cargo:rerun-if-env-changed=SYMBI_GEN_SERIAL");
        println!("cargo:rerun-if-env-changed=SYMBI_MASK_FORM");
    }
    for dep_src in [
        "../symbi-ir/src",
        "../symbi-discretize/src",
        "../symbi-hydro/src",
        "../symbi-geometry/src",
        "../symbi-grid/src",
        "../symbi-algebra/src",
    ] {
        println!("cargo:rerun-if-changed={dep_src}");
    }
}

#[path = "bake/base_kernels.rs"]
mod base_kernels;

#[path = "bake/bodies.rs"]
mod bodies;
use bodies::{
    gen_body_source_wb, gen_body_source, gen_fofc_body_select, gen_penalize_dyed, gen_penalize,
    gen_body_feedback, gen_body_source_iso, gen_body_source_iso_closure, gen_body_feedback_iso,
};

#[path = "bake/boundaries.rs"]
mod boundaries;
use boundaries::{
    gen_wb_ghost_fill, gen_iso_ghost_fill, gen_neumann_ghost_fill, gen_robin_ghost_fill,
    gen_rhd_kerr_ghost_fill, gen_rmhd_kerr_ghost_fill, gen_godunov_mass_sph_1d,
    gen_inertial_momentum_probe_sph_2d, gen_iso_wave_speed_map_sph_log_1d,
    gen_rmhd_geometric_source, gen_geometry_probe,
};

#[path = "bake/chart_kernels.rs"]
mod chart_kernels;

#[path = "bake/curved_kernels.rs"]
mod curved_kernels;

#[path = "bake/curved_mhd.rs"]
mod curved_mhd;
use curved_mhd::{
    gen_rmhd_fofc_project_gr, gen_rmhd_constraint_projection, gen_rmhd_source_cfl_gr,
    gen_rmhd_godunov_gr, gen_rmhd_c2p_gr, gen_rmhd_face_flux_gr, gen_rmhd_face_flux_gr_mode,
    gen_rmhd_gr_gas_family,
};

#[path = "bake/gas.rs"]
mod gas;
use gas::{
    gen_godunov_stage, gen_godunov_with_body_source, gen_source_apply, gen_iso_face_flux,
    gen_adiabatic_face_flux, gen_iso_c2p, gen_iso_pre, gen_iso_wave_speed_map, gen_snapshot,
    gen_fofc, gen_state_finite, gen_fofc_tagged, gen_curvilinear_hydro, gen_adiabatic_c2p,
    gen_adiabatic_hllc_face_flux, gen_adiabatic_wb_face_flux, gen_adiabatic_hllc_plus_face_flux,
};

#[path = "bake/hydro_kernels.rs"]
mod hydro_kernels;

#[path = "bake/induction.rs"]
mod induction;
use induction::{
    gen_rmhd_bcell_godunov_euler, gen_rmhd_bcell_godunov_rk2, gen_rmhd_ct_curl_3d_dir,
    gen_rmhd_ct_curl_cyl_rz, gen_rmhd_resistive_emf_cyl_rz, gen_rmhd_resistive_emf_ortho,
    gen_rmhd_ct_curl_2d_sph, gen_rmhd_ct_gr_3d, gen_rmhd_bcell_from_bface_gr,
    gen_rmhd_gr_uct_hlld, gen_rmhd_gr_wave_speeds_cell, gen_rmhd_gr_uct, gen_rmhd_gr_uct_3d,
    gen_rmhd_ct_gr, gen_rmhd_ct_curl_cyl_rphi, gen_rmhd_ghost_fill, gen_imhd_ghost_fill,
    gen_rmhd_bcell_from_bface, gen_imhd_bcell_from_bface, gen_rmhd_save_efield,
    gen_rmhd_average_efield,
};

#[path = "bake/magnetic_kernels.rs"]
mod magnetic_kernels;

#[path = "bake/mhd.rs"]
mod mhd;
use mhd::{
    gen_rmhd_c2p, emit_rmhd_flux_gv, gen_rmhd_poynting, gen_rmhd_face_flux,
    gen_rmhd_hllc_face_flux, gen_rmhd_hlld_face_flux, gen_rmhd_ct_curl, gen_rmhd_face_flux_3d,
    gen_rmhd_edge_emf, EdgeEmfBuilder, gen_edge_emf_variant, gen_rmhd_wave_speed_map,
    gen_rmhd_wave_speeds_cell, gen_nmhd_wave_speeds_cell, gen_imhd_wave_speeds_cell,
    gen_nmhd_c2p, gen_nmhd_face_flux_3d, gen_nmhd_hllc_face_flux, gen_nmhd_hlld_face_flux,
    gen_nmhd_wave_speed_map, gen_imhd_c2p, gen_imhd_c2p_probes, gen_imhd_face_flux_3d,
    gen_imhd_hlld_face_flux, gen_imhd_wave_speed_map,
};

#[path = "bake/registry.rs"]
mod registry;
use registry::{write_both_with_support, write_registry};

#[path = "bake/relativity.rs"]
mod relativity;
use relativity::{
    gen_rhd_c2p, gen_rhd_face_flux, gen_rhd_gr_family, gen_rhd_hllc_plus_face_flux,
    gen_rhd_hllc_face_flux, gen_rhd_wave_speed_map, gen_rhd_wave_speed_map_eos,
};

#[path = "bake/transfers.rs"]
mod transfers;
use transfers::{gen_scalar_ghost_fill, gen_refine_transfer, gen_chi_kernels, gen_godunov_mass_1d};
