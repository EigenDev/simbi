// =============================================================================
// single.rs
//
// select the single-precision worker builders by regime, dimension and chart.
//
// usage:
//  single::dispatch!(worker, 2)
// =============================================================================

macro_rules! dispatch {
    ($worker:ident, $d:tt) => {{
        let cfg = $worker.cfg;
        let prims = $worker.prims;
        let bufs = $worker.bufs;
        let owned = $worker.owned;
        let whole = &$worker.layout.whole;

        macro_rules! held_tiles {
            (|$flat:ident, $place:ident| $tile:expr) => {{
                let mut tiles = Vec::with_capacity($worker.layout.mine.len());
                for &$flat in &$worker.layout.mine {
                    let $place = $worker.layout.place($flat);
                    tiles.push($tile);
                }
                grid_worker_session($worker, tiles)
            }};
        }
        macro_rules! narrow_tiles {
            ($regime:expr, $regime_ty:ty, $geom:expr, $geom_ty:ty) => {{
                held_tiles!(|flat, place| {
                    let sim = assembly::magnetized_state!(cfg, prims, bufs, $regime, $regime_ty, $d, $geom, $geom_ty, f32, whole, &place, owned, flat);
                    let kernels = sim
                        .substrate()
                        .theta(kernels::build_theta(cfg))
                        .with_solver(cfg.solver)
                        .map_err(|e| format!("substrate/solver: {e:?}"))?
                        .ct_method(cfg.ct_method);
                    (sim, kernels)
                })
            }};
        }
        // the schwarzschild hole on the three-dimensional kerr-schild box: each tile's kernels
        // evaluate the metric at the whole grid's coordinates of its cells, the mass in the
        // fields' precision
        macro_rules! narrow_box {
            (3) => {
                narrow_tiles!(Rmhd, Rmhd, SchwarzschildKSCartesian { mass: cfg.schwarzschild_mass as f32 }, SchwarzschildKSCartesian<f32>)
            };
            ($other:tt) => {
                Err(format!("field_precision = f32 on launched workers on the {} spacetime in {} dimensions runs in f64", cfg.spacetime, $other))
            };
        }
        // the flat grid of a gas: each tile from the gas builder the one-host run uses
        macro_rules! narrow_plane {
            (Newtonian, 1) => {
                narrow_plane!(@tiles Newtonian, 1)
            };
            (Newtonian, 3) => {
                narrow_plane!(@tiles Newtonian, 3)
            };
            ($regime:ident, 2) => {
                narrow_plane!(@tiles $regime, 2)
            };
            (@tiles $regime:ident, $n:literal) => {
                narrow_plane!(@tiles $regime, $n, Cartesian, Cartesian)
            };
            // the spherical (r, theta) shell of the newtonian gas
            (@shell 2) => {
                narrow_plane!(@tiles Newtonian, 2, Spherical, Spherical)
            };
            (@shell $other:tt) => {
                Err(format!("field_precision = f32 on launched workers on the spherical chart in {} dimensions runs in f64", $other))
            };
            // the axisymmetric cylindrical (r, z) plane of the newtonian or special-relativistic gas
            (@rz $regime:ident, 2) => {
                narrow_plane!(@tiles $regime, 2, Cylindrical, Cylindrical)
            };
            (@rz $regime:ident, $other:tt) => {
                Err(format!("field_precision = f32 on launched workers on the cylindrical chart in {} dimensions runs in f64", $other))
            };
            (@tiles $regime:ident, $n:literal, $geom:expr, $geom_ty:ty) => {{
                held_tiles!(|flat, place| assembly::gas_tile!(cfg, prims, $regime, $n, f32, $geom, $geom_ty, whole, &place, owned, flat))
            }};
            ($regime:ident, $other:tt) => {
                Err(format!("field_precision = f32 on launched workers with the {} regime in {} dimensions runs in f64", cfg.regime, $other))
            };
        }
        // a plane of an isothermal gas, flat or the cylindrical (r, z) one: each tile from the
        // builder the one-host run uses
        macro_rules! narrow_isothermal_plane {
            (2) => {
                narrow_isothermal_plane!(2, Cartesian, Cartesian)
            };
            (2, $geom:expr, $geom_ty:ty) => {{
                held_tiles!(|flat, place| assembly::isothermal_plane_tile!(cfg, prims, f32, $geom, $geom_ty, whole, &place, owned, flat))
            }};
            ($other:tt) => {
                Err(format!("field_precision = f32 on launched workers with the isothermal regime in {} dimensions runs in f64", $other))
            };
            ($other:tt, $geom:expr, $geom_ty:ty) => {
                narrow_isothermal_plane!($other)
            };
        }
        match (cfg.regime.as_str(), cfg.spacetime.as_str()) {
            ("rmhd", "minkowski") => narrow_tiles!(Rmhd, Rmhd, Cartesian, Cartesian),
            ("nmhd", "minkowski") => narrow_tiles!(NewtonianMhd, NewtonianMhd, Cartesian, Cartesian),
            ("rmhd", "schwarzschild_ks") => narrow_box!($d),
            ("newtonian", "minkowski") if cfg.coord_system == "spherical" => narrow_plane!(@shell $d),
            ("newtonian", "minkowski") if cfg.coord_system == "cylindrical" => narrow_plane!(@rz Newtonian, $d),
            ("newtonian", "minkowski") => narrow_plane!(Newtonian, $d),
            ("rhd", "minkowski") if cfg.coord_system == "cylindrical" => narrow_plane!(@rz Rhd, $d),
            ("rhd", "minkowski") => narrow_plane!(Rhd, $d),
            ("isothermal", "minkowski") if cfg.coord_system == "cylindrical" => narrow_isothermal_plane!($d, Cylindrical, Cylindrical),
            ("isothermal", "minkowski") => narrow_isothermal_plane!($d),
            (regime, spacetime) => Err(format!("field_precision = f32 on launched workers with the {regime} regime on the {spacetime} spacetime runs in f64")),
        }
    }};
}

pub(super) use dispatch;
