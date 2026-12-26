// =============================================================================
// dispatch.rs
//
// select the double-precision tile builder and momentum width for each worker chart.
//
// usage:
//  dispatch::double!(worker, 2)
// =============================================================================

macro_rules! double {
    ($worker:ident, $d:tt) => {{
        let cfg = $worker.cfg;
        let prims = $worker.prims;
        // newtonian mhd conserves the density its rows state
        macro_rules! nmhd_tiles {
            ($geom:expr, $geom_ty:ty) => {
                magnetized_gas_tiles!($worker, $d, $geom, $geom_ty, NewtonianMhd, |address: usize| prims[address][0])
            };
        }
        // relativistic mhd conserves the stated density times the lorentz factor of the row's
        // velocity whatever the field: the density of the regime's own conversion of the row, taken
        // at zero field
        macro_rules! rmhd_tiles {
            ($geom:expr, $geom_ty:ty) => {
                magnetized_gas_tiles!($worker, $d, $geom, $geom_ty, Rmhd, {
                    let eos = kernels::host_eos(cfg);
                    move |address: usize| tracers::zero_field_density!(Rmhd, Rmhd, &eos, &prims[address])
                })
            };
        }
        // the meridional plane of a black hole on the horizon-penetrating chart, built only on a
        // two-dimensional grid: the rows choose one momentum per axis or the swirl's three, as the
        // single grid's dispatch chooses (spinning kerr always carries the swirl)
        macro_rules! kerr_schild_plane {
            (2, $regime:ident) => {{
                let dof = primitive_row_dof(cfg, prims.first().map_or(0, |row| row.len()))?;
                match (cfg.spacetime.as_str(), dof) {
                    ("kerr_ks", _) => gas_tiles!($worker, $d, KerrKS { mass: cfg.schwarzschild_mass, spin: cfg.kerr_spin }, KerrKS<f64>, $regime, 3),
                    (_, 3) => gas_tiles!($worker, $d, SchwarzschildKS { mass: cfg.schwarzschild_mass }, SchwarzschildKS<f64>, $regime, 3),
                    _ => gas_tiles!($worker, $d, SchwarzschildKS { mass: cfg.schwarzschild_mass }, SchwarzschildKS<f64>, $regime, 2),
                }
            }};
            ($other:tt, $regime:ident) => {
                Err(format!("the {} spacetime on the {}-dimensional spherical chart is outside the distributed first release", cfg.spacetime, $other))
            };
        }
        // the relativistic magnetized gas on the horizon-penetrating charts, built as the single grid's
        // `mhd_dispatch` builds it: the radial line, the spinning (r, theta) plane, the three-dimensional
        // box and the cylindrical planes, each only on its own dimension
        macro_rules! kerr_schild_mhd {
            (1) => {
                match (cfg.coord_system.as_str(), cfg.spacetime.as_str()) {
                    ("spherical", "schwarzschild_ks") => rmhd_tiles!(SchwarzschildKS { mass: cfg.schwarzschild_mass }, SchwarzschildKS<f64>),
                    (chart, spacetime) => Err(format!("the {spacetime} spacetime on the 1-dimensional {chart} chart is outside the distributed first release")),
                }
            };
            (2) => {
                match (cfg.coord_system.as_str(), cfg.spacetime.as_str(), cfg.cyl_plane) {
                    ("spherical", "kerr_ks", _) => rmhd_tiles!(KerrKS { mass: cfg.schwarzschild_mass, spin: cfg.kerr_spin }, KerrKS<f64>),
                    ("cylindrical", "schwarzschild_ks", CylPlane::RPhi) => {
                        rmhd_tiles!(SchwarzschildKSCylindrical { mass: cfg.schwarzschild_mass }, SchwarzschildKSCylindrical<f64>)
                    }
                    ("cylindrical", "schwarzschild_ks", CylPlane::Rz) => {
                        rmhd_tiles!(SchwarzschildKSCylindricalRz { mass: cfg.schwarzschild_mass }, SchwarzschildKSCylindricalRz<f64>)
                    }
                    (chart, spacetime, _) => Err(format!("the {spacetime} spacetime on the 2-dimensional {chart} chart is outside the distributed first release")),
                }
            };
            (3) => {
                match (cfg.coord_system.as_str(), cfg.spacetime.as_str()) {
                    ("cartesian", "schwarzschild_ks") => {
                        rmhd_tiles!(SchwarzschildKSCartesian { mass: cfg.schwarzschild_mass }, SchwarzschildKSCartesian<f64>)
                    }
                    ("cartesian", "kerr_ks") => {
                        rmhd_tiles!(KerrKSCartesian { mass: cfg.schwarzschild_mass, spin: cfg.kerr_spin }, KerrKSCartesian<f64>)
                    }
                    (chart, spacetime) => Err(format!("the {spacetime} spacetime on the 3-dimensional {chart} chart is outside the distributed first release")),
                }
            };
        }
        // a black hole on the horizon-penetrating cylindrical chart, built as the single grid builds
        // it: the (R, phi) plane with one momentum per axis, the (R, z) plane with the azimuthal
        // momentum, the full three-dimensional chart, schwarzschild or spinning
        macro_rules! kerr_schild_cylinder {
            (2, $regime:ident) => {
                match (cfg.spacetime.as_str(), cfg.cyl_plane) {
                    ("schwarzschild_ks", CylPlane::RPhi) => {
                        gas_tiles!($worker, $d, SchwarzschildKSCylindrical { mass: cfg.schwarzschild_mass }, SchwarzschildKSCylindrical<f64>, $regime, 2)
                    }
                    ("schwarzschild_ks", CylPlane::Rz) => {
                        gas_tiles!($worker, $d, SchwarzschildKSCylindricalRz { mass: cfg.schwarzschild_mass }, SchwarzschildKSCylindricalRz<f64>, $regime, 3)
                    }
                    (spacetime, _) => Err(format!("the {spacetime} spacetime on the 2-dimensional cylindrical chart is outside the distributed first release")),
                }
            };
            (3, $regime:ident) => {
                match cfg.spacetime.as_str() {
                    "kerr_ks" => gas_tiles!($worker, $d, KerrKSCylindrical { mass: cfg.schwarzschild_mass, spin: cfg.kerr_spin }, KerrKSCylindrical<f64>, $regime, 3),
                    _ => gas_tiles!($worker, $d, SchwarzschildKSCylindrical { mass: cfg.schwarzschild_mass }, SchwarzschildKSCylindrical<f64>, $regime, 3),
                }
            };
            ($other:tt, $regime:ident) => {
                Err(format!("the {} spacetime on the {}-dimensional cylindrical chart is outside the distributed first release", cfg.spacetime, $other))
            };
        }
        // a flat curvilinear plane, built only on a two-dimensional grid: the rows choose one momentum
        // per axis or the azimuthal momentum's three, as the single grid's dispatch chooses
        macro_rules! flat_axisymmetric_plane {
            (2, $geom:expr, $geom_ty:ty, $regime:ident) => {{
                match primitive_row_dof(cfg, prims.first().map_or(0, |row| row.len()))? {
                    3 => gas_tiles!($worker, $d, $geom, $geom_ty, $regime, 3),
                    _ => gas_tiles!($worker, $d, $geom, $geom_ty, $regime),
                }
            }};
            ($other:tt, $geom:expr, $geom_ty:ty, $regime:ident) => {
                gas_tiles!($worker, $d, $geom, $geom_ty, $regime)
            };
        }
        // the isothermal tiles on a chart, built only as a plane on a two-dimensional grid: the
        // declared rows choose one momentum per axis or three
        macro_rules! iso_plane {
            (2, $geom:expr, $geom_ty:ty) => {{
                match primitive_row_dof(cfg, prims.first().map_or(0, |row| row.len()))? {
                    3 => iso_tiles!($worker, $d, $geom, $geom_ty, 3),
                    _ => iso_tiles!($worker, $d, $geom, $geom_ty),
                }
            }};
            ($other:tt, $geom:expr, $geom_ty:ty) => {
                iso_tiles!($worker, $d, $geom, $geom_ty)
            };
        }
        macro_rules! imhd {
            ($geom:expr, $geom_ty:ty) => {
                imhd_tiles!($worker, $d, $geom, $geom_ty)
            };
        }
        macro_rules! charted {
            ($arm:ident) => {
                match cfg.coord_system.as_str() {
                    "cartesian" => $arm!(Cartesian, Cartesian),
                    "spherical" => $arm!(Spherical, Spherical),
                    "cylindrical" => $arm!(Cylindrical, Cylindrical),
                    other => Err(format!("the {other} chart is outside the distributed first release")),
                }
            };
            // a gas regime also on the horizon-penetrating charts of a black hole: the three-dimensional
            // kerr-schild box and the radial line, charts the single grid bakes with one momentum per axis
            (gas $regime:ident) => {
                match (cfg.coord_system.as_str(), cfg.spacetime.as_str(), $d) {
                    ("cartesian", "minkowski", _) => flat_axisymmetric_plane!($d, Cartesian, Cartesian, $regime),
                    ("spherical", "minkowski", _) => flat_axisymmetric_plane!($d, Spherical, Spherical, $regime),
                    ("cylindrical", "minkowski", _) => flat_axisymmetric_plane!($d, Cylindrical, Cylindrical, $regime),
                    ("cartesian", "schwarzschild_ks", 3) => gas_tiles!($worker, $d,
                        SchwarzschildKSCartesian { mass: cfg.schwarzschild_mass },
                        SchwarzschildKSCartesian<f64>,
                        $regime
                    ),
                    ("cartesian", "kerr_ks", 3) => gas_tiles!($worker, $d,
                        KerrKSCartesian { mass: cfg.schwarzschild_mass, spin: cfg.kerr_spin },
                        KerrKSCartesian<f64>,
                        $regime
                    ),
                    ("spherical", "schwarzschild_ks", 1) => gas_tiles!($worker, $d,
                        SchwarzschildKS { mass: cfg.schwarzschild_mass },
                        SchwarzschildKS<f64>,
                        $regime
                    ),
                    ("spherical", "schwarzschild_ks" | "kerr_ks", 2) => kerr_schild_plane!($d, $regime),
                    ("cylindrical", "schwarzschild_ks" | "kerr_ks", _) => kerr_schild_cylinder!($d, $regime),
                    (chart, "minkowski", _) => Err(format!("the {chart} chart is outside the distributed first release")),
                    (chart, spacetime, d) => Err(format!(
                        "the {spacetime} spacetime on the {d}-dimensional {chart} chart is outside the distributed first release"
                    )),
                }
            };
        }
        // the tiles this worker holds, built as the single path builds them, per regime and chart
        match cfg.regime.as_str() {
            "newtonian" => charted!(gas Newtonian),
            "rhd" => charted!(gas Rhd),
            "nmhd" => charted!(nmhd_tiles),
            "rmhd" if cfg.spacetime != "minkowski" => kerr_schild_mhd!($d),
            "rmhd" => charted!(rmhd_tiles),
            "isothermal" => match cfg.coord_system.as_str() {
                "cartesian" => iso_plane!($d, Cartesian, Cartesian),
                "spherical" => iso_plane!($d, Spherical, Spherical),
                "cylindrical" => iso_plane!($d, Cylindrical, Cylindrical),
                other => Err(format!("the {other} chart is outside the distributed first release")),
            },
            "imhd" => charted!(imhd),
            other => Err(format!("the {other} regime is outside the distributed first release")),
        }
    }};
}

pub(super) use double;
