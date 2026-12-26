// =============================================================================
// cells.rs
//
// convert between stored component fields and the state at a cell.
// the regime selects the conversion and the metric supplies the local frame.
//
// usage:
//   sim.seed_cells(initial);
//   let state = sim.cons_at(index);
// =============================================================================

use symbi_algebra::{OrderedNumeric, Tensor};
use symbi_carrier::Scalar;
use symbi_geometry::Metric;
use symbi_hydro::regime::Regime;
use symbi_xpu::{ExecutionSpace, MemorySpace, MemoryStorage};

use super::{FieldStore, Physics, SimStateGeneric};

impl<const D: usize, const DOF: usize, Mem: MemoryStorage, Sc: Scalar + OrderedNumeric>
    FieldStore<D, DOF, Mem, Sc>
{
    /// the regime's primitive at a cell from the stored primitive fields: density, the velocity
    /// components, the pressure where the gas carries energy, and on a magnetized store the cell
    /// field
    pub fn prim_at_as<R>(&self, coord: [isize; D]) -> <R as Regime<Sc, DOF>>::Prim
    where
        R: Regime<Sc, DOF>,
        <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
        Mem: MemorySpace,
    {
        use symbi_hydro::state::PrimFromSlots;
        let prim = &self.fields.prim;
        let mut slots: Vec<Sc> = Vec::with_capacity(2 + 2 * DOF);
        slots.push(*prim.rho.view().at(coord));
        for kk in 0..DOF {
            slots.push(*prim.vel[kk].view().at(coord));
        }
        if let Some(pre) = prim.pre_field() {
            slots.push(*pre.view().at(coord));
        }
        if let Some(mhd) = self.fields.mhd.as_ref() {
            for kk in 0..DOF {
                slots.push(*mhd.bcell[kk].view().at(coord));
            }
        }
        <R as Regime<Sc, DOF>>::Prim::from_slots(&slots)
    }

    /// `SimStateGeneric::seed_cell` on a store under the given physics: the conserved gas state
    /// (and on a magnetized store the cell field) of a primitive at one cell
    pub fn seed_cell_with<R, M, E>(
        &self,
        physics: &Physics<R, M, E>,
        coord: [isize; D],
        prim: &<R as Regime<Sc, DOF>>::Prim,
    ) where
        R: Regime<Sc, D> + Regime<Sc, DOF>,
        M: Metric<Sc, D> + Metric<Sc, DOF>,
        E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, DOF>>::Energy>,
        <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
        Mem: MemorySpace,
    {
        use symbi_hydro::spatial_metric::{Gamma, GammaInv, SpatialMetric};
        use symbi_hydro::state::SeedableCons;
        let cons = if self.geom.spacetime.component_basis()
            == symbi_geometry::ComponentBasis::Orthonormal
        {
            <R as Regime<Sc, DOF>>::to_conserved(&physics.regime, &physics.eos, prim)
        } else {
            // the metric point matches the point the in-kernel geometry evaluates at
            // (`cell_geometry_gv`), so the covariant storage <-> metric-aware c2p round-trip
            // is exact per cell. the spelling is chart-dependent:
            //   cartesian  — the face midpoint (lo + hi)/2 on every gridded axis; slot 0 is
            //                a plain length coordinate (treating it as a radius and applying the
            //                spherical volume-weighted formula to x mislocates the metric by
            //                O(dx^2/x), and degenerates on a sign-straddling cell of an
            //                origin-containing box).
            //   spherical  — the volume-weighted radial centroid r_vw = (3/4)(rh^4 - rl^4)/
            //                (rh^3 - rl^3) from the cell's radial faces (map-aware, so
            //                log-radial grids match too); angular slots take cell centers.
            let x_dof: Tensor<Sc, DOF> = if matches!(
                <M as Metric<Sc, DOF>>::geometry(&physics.metric),
                symbi_geometry::Geometry::Cartesian
            ) {
                Tensor::new(std::array::from_fn(|k| {
                    if k < D {
                        let lo = self.geom.face_coord(coord, k)[k];
                        let mut coord_hi = coord;
                        coord_hi[k] += 1;
                        let hi = self.geom.face_coord(coord_hi, k)[k];
                        Sc::from_f64((lo + hi) * 0.5)
                    } else {
                        // the cartesian kerr-schild D = 2 instantiation is the z = 0
                        // equatorial slice; an ungridded slot sits on the plane.
                        Sc::ZERO
                    }
                }))
            } else {
                let chart = <M as Metric<Sc, DOF>>::geometry(&physics.metric);
                // every gridded slot takes its moment from the shared owner the in-kernel
                // geometry uses — under the chart's volume element the radial weight differs
                // between spherical (r^2 dr) and cylindrical (R dR), and the spherical polar slot
                // is sin-weighted rather than centered.
                // grid axis `d` carries coordinate slot `axes[d]`, which departs from the identity
                // on the cylindrical r-z plane (axes = [0, 2]: grid axis 1 is the z coordinate,
                // slot 2). indexing the slot by the grid axis puts z in the azimuthal slot and
                // leaves slot 2 at zero, so a metric forming the spherical radius from the
                // cylindrical pair, r = sqrt(R^2 + z^2), reads r = R everywhere off the
                // midplane. the centroid moment is likewise a property of the coordinate, and
                // the grid axis reaches it through `axes`.
                // the moment depends on the measure the scheme's cell average is taken against.
                // the area-weighted law integrates the chart's volume element and reads the
                // volume-weighted centroid; the densitized relativistic-hydro law integrates the
                // plain coordinate volume (its measure rides inside the conserved variable) and
                // reads the arithmetic midpoint, which is what the in-kernel c2p undensitizes at.
                let densitized = self.fields.mhd.is_none();
                let centroid_of = |d: usize, slot: usize| -> f64 {
                    let lo = self.geom.face_coord(coord, d)[d];
                    let mut coord_hi = coord;
                    coord_hi[d] += 1;
                    let hi = self.geom.face_coord(coord_hi, d)[d];
                    if densitized {
                        (lo + hi) * 0.5
                    } else {
                        symbi_geometry::volume_weighted_centroid(chart, slot, lo, hi)
                    }
                };
                Tensor::new(std::array::from_fn(|slot| {
                    match self.geom.axes.iter().position(|&a| a == slot) {
                        Some(d) => Sc::from_f64(centroid_of(d, slot)),
                        // an ungridded polar slot (DOF-lifted vectors on a 1D radial grid) takes
                        // the exact equatorial pi/2; zero would degenerate
                        // gamma_{phi phi} = r^2 sin^2(theta). every other ungridded slot is a
                        // symmetry direction, so the metric is independent of its value.
                        None if slot == 1 && chart == symbi_geometry::Geometry::Spherical => {
                            Sc::from_f64(std::f64::consts::FRAC_PI_2)
                        }
                        None => Sc::ZERO,
                    }
                }))
            };
            let sm = SpatialMetric::new(
                Gamma::new(<M as Metric<Sc, DOF>>::spatial_metric(
                    &physics.metric,
                    x_dof,
                )),
                GammaInv::new(<M as Metric<Sc, DOF>>::spatial_metric_inv(
                    &physics.metric,
                    x_dof,
                )),
            );
            let alpha = <M as Metric<Sc, DOF>>::lapse(&physics.metric, x_dof);
            let shift = <M as Metric<Sc, DOF>>::shift(&physics.metric, x_dof);
            // the full-chart spatial measure, including the directions the momentum block
            // suppresses: `volume_factor` is r^2 sin(theta)/sqrt(f) on a 1D radial spherical grid
            // where the 1x1 determinant would give only 1/sqrt(f). paired with the lapse it is the
            // sqrt(-g) the densitized relativistic state carries.
            let sqrt_gamma = <M as Metric<Sc, DOF>>::volume_factor(&physics.metric, x_dof);
            <R as Regime<Sc, DOF>>::to_conserved_covariant(
                &physics.regime,
                &physics.eos,
                prim,
                &sm,
                alpha,
                shift,
                sqrt_gamma,
            )
        };
        self.fields.cons.scatter_from(coord, cons.hydro_part());
        if let Some(mag) = cons.mag_part() {
            if let Some(mhd) = self.fields.mhd.as_ref() {
                for k in 0..DOF {
                    mhd.bcell[k].view_mut().set(coord, mag[k]);
                }
            }
        }
    }
}

impl<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>
    SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>
where
    R: Regime<Sc, D> + Regime<Sc, DOF>,
    M: Metric<Sc, D> + Metric<Sc, DOF>,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, DOF>>::Energy>,
    S: ExecutionSpace,
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
    <R as Regime<Sc, DOF>>::Cons: symbi_hydro::state::SeedableCons<Sc, DOF>,
{
    /// seed one cell from a primitive: conserved gas state <- to_conserved(prim) (scattered
    /// via the EnergyModel-generic scatter_from), and — for MHD regimes — the cell-centered B
    /// <- the primitive's magnetic 3-vector. the staggered bface is seeded separately by the
    /// IC, since a face value is a property of the face rather than of a single cell's primitive.
    ///
    /// on a curved spacetime the conserved momentum is the Valencia covariant `S_i = rho h W^2
    /// gamma_ij v^j`, so the seed evaluates the spatial metric at the cell and stores the covariant
    /// state (via `to_conserved_covariant`) — the metric radius is the volume-weighted radial
    /// centroid, the point the metric-aware c2p inverts at, so the storage<->recovery round-trip
    /// is exact per cell. flat (Minkowski) keeps the orthonormal `to_conserved`.
    pub fn seed_cell(&self, coord: [isize; D], prim: &<R as Regime<Sc, DOF>>::Prim)
    where
        Mem: MemorySpace,
    {
        self.store.seed_cell_with(&self.physics, coord, prim);
    }

    /// seed every interior cell from a closure over its physical center position — the
    /// index->coordinate loop every IC otherwise hand-rolls. `sim.seed_cells(|x| prim_at(x))`
    /// replaces `for c in interior { let x = ...; sim.seed_cell(c, &prim_at(x)); }`. for MHD,
    /// pair with `seed_face` for the staggered face B (the CT ground truth).
    pub fn seed_cells(&self, f: impl Fn([f64; D]) -> <R as Regime<Sc, DOF>>::Prim)
    where
        Mem: MemorySpace,
    {
        for c in self.geom.interior.iter() {
            let x = self.geom.cell_coord(c);
            self.seed_cell(c, &f(x));
        }
    }

    /// rewrite every interior cell in primitive space: `f` receives the cell's physical
    /// center and its recovered primitive (c2p) and returns the primitive to store (p2c).
    /// the perturbation seam for an already-seeded state — a velocity field laid over a
    /// hydrostatic base, for instance — where re-deriving the base profile at the call
    /// site would duplicate the seeding path.
    pub fn perturb_cells(
        &self,
        f: impl Fn([f64; D], <R as Regime<Sc, DOF>>::Prim) -> <R as Regime<Sc, DOF>>::Prim,
    ) where
        Mem: MemorySpace,
    {
        for c in self.geom.interior.iter() {
            let x = self.geom.cell_coord(c);
            let p = self.expect_prim_at(c);
            self.seed_cell(c, &f(x, p));
        }
    }

    /// gather the regime's conserved state at a cell — the inverse of `seed_cell`'s scatter, with
    /// the cell-centered B folded in for MHD, so a caller receives a ready
    /// `MhdCons { hydro: Cons { den: *..view().at(c), mom: Tensor::new([..]), nrg: .. }, mag: .. }`.
    pub fn cons_at(&self, coord: [isize; D]) -> <R as Regime<Sc, DOF>>::Cons
    where
        Mem: MemorySpace,
    {
        use symbi_hydro::state::SeedableCons;
        type Energy<R, const DOF: usize, Sc> =
            <<R as Regime<Sc, DOF>>::Cons as SeedableCons<Sc, DOF>>::Energy;
        let hydro = self.fields.cons.gather_as::<Energy<R, DOF, Sc>>(coord);
        let mag = self.fields.mhd.as_ref().map(|mhd| {
            Tensor::<Sc, DOF>::new(std::array::from_fn(|k| *mhd.bcell[k].view().at(coord)))
        });
        <<R as Regime<Sc, DOF>>::Cons as SeedableCons<Sc, DOF>>::from_parts(hydro, mag)
    }

    /// recover the regime's primitive at a cell (c2p) — `sim.recover_at(c)` replaces building the
    /// Cons by hand + calling the regime recover. rejection is ordinary `Result` control flow:
    /// the caller matches the `Recovery` and decides.
    pub fn recover_at(
        &self,
        coord: [isize; D],
    ) -> symbi_hydro::Recovery<<R as Regime<Sc, DOF>>::Prim>
    where
        Mem: MemorySpace,
    {
        <R as Regime<Sc, DOF>>::to_primitive(
            &self.physics.regime,
            &self.physics.eos,
            &self.cons_at(coord),
        )
    }

    /// gather the regime's primitive at a cell from the stored primitive fields — density, the
    /// velocity components, the pressure where the gas carries energy, and for MHD the cell
    /// magnetic field — the state a ghost fill leaves in a ghost cell
    pub fn prim_at(&self, coord: [isize; D]) -> <R as Regime<Sc, DOF>>::Prim
    where
        <R as Regime<Sc, DOF>>::Prim: symbi_hydro::state::PrimFromSlots<Sc, DOF>,
        Mem: MemorySpace,
    {
        self.store.prim_at_as::<R>(coord)
    }

    /// the panicking probe over `recover_at`, named for what it does: a cell whose recovery is
    /// rejected panics with its issue set. for tests and diagnostics that assert the cell is
    /// physical by reading it.
    pub fn expect_prim_at(&self, coord: [isize; D]) -> <R as Regime<Sc, DOF>>::Prim
    where
        Mem: MemorySpace,
    {
        self.recover_at(coord)
            .unwrap_or_else(|failure| panic!("expect_prim_at({coord:?}): {failure}"))
            .into_inner()
    }
}

impl<R, const D: usize, const DOF: usize, M, E, S, Mem, Sc>
    SimStateGeneric<R, D, DOF, M, E, S, Mem, Sc>
where
    R: Regime<Sc, D>,
    M: Metric<Sc, D>,
    E: symbi_hydro::eos::EosFor<Sc, <R as Regime<Sc, D>>::Energy>,
    S: ExecutionSpace,
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    /// seed a staggered face-normal B component `bface[d]` from a closure over the face's
    /// physical position, and mark the staggered field initialized. dissolves the per-IC loop
    /// `for c in bface[d].domain() { set(c, f(face_coord)); } + bface_initialized.store(...)`.
    /// the CT ground truth: seed the faces with `seed_face*`, the cells with `seed_cells`.
    pub fn seed_face_with(&self, d: usize, f: impl Fn([f64; D]) -> Sc)
    where
        Mem: MemorySpace,
    {
        let mhd = self
            .fields
            .mhd
            .as_ref()
            .expect("seed_face requires MHD fields");
        for c in mhd.bface[d].domain().clone().iter() {
            mhd.bface[d]
                .view_mut()
                .set(c, f(self.geom.face_coord(c, d)));
        }
        mhd.bface_initialized
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// seed a staggered face-normal B component to a uniform value (the common case — e.g., a
    /// uniform Bx / vertical B_z / toroidal B_phi threading the domain).
    pub fn seed_face(&self, d: usize, value: Sc)
    where
        Mem: MemorySpace,
    {
        self.seed_face_with(d, |_| value);
    }

    /// seed a staggered face-normal B component `bface[d]` from a flat buffer in axis-0-fastest
    /// order over the interior face domain (`interior` extended +1 on axis `d`) — the layout the
    /// python `staggered_bfields` generators yield. the index analog of [`Self::seed_face_with`] for
    /// array-sourced ICs (the CT divergence-free ground truth).
    pub fn seed_face_indexed(&self, d: usize, data: &[Sc])
    where
        Mem: MemorySpace,
    {
        let mhd = self
            .fields
            .mhd
            .as_ref()
            .expect("seed_face requires MHD fields");
        let dom = self.geom.interior.extend(d, 0, 1);
        assert_eq!(
            data.len(),
            dom.volume(),
            "seed_face_indexed[{d}]: {} values for a {}-face domain",
            data.len(),
            dom.volume()
        );
        let mut coord: [isize; D] = std::array::from_fn(|ax| dom.spaces[ax].lo);
        for &val in data {
            mhd.bface[d].view_mut().set(coord, val);
            for ax in 0..D {
                coord[ax] += 1;
                if coord[ax] < dom.spaces[ax].hi {
                    break;
                }
                coord[ax] = dom.spaces[ax].lo;
            }
        }
        mhd.bface_initialized
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::{FieldStore, SimStateGeneric};
    use symbi_geometry::Cartesian;
    use symbi_hydro::eos::{IdealGas, Isothermal};
    use symbi_hydro::isothermal_mhd::IsothermalMhd;
    use symbi_hydro::newtonian_mhd::NewtonianMhd;
    use symbi_xpu::{CpuSpace, HostMemory};

    type Plane<R, E> = SimStateGeneric<R, 2, 3, Cartesian, E, CpuSpace, HostMemory, f64>;
    const GHOST: [isize; 2] = [-1, 1];
    const VELOCITY: [f64; 3] = [0.125, -0.25, 0.5];
    const FIELD: [f64; 3] = [4.0, -5.0, 6.0];

    fn fill_ghost(store: &FieldStore<2, 3, HostMemory, f64>) {
        assert!(store.geom.allocated.contains(GHOST));
        assert!(!store.geom.interior.contains(GHOST));
        let prim = &store.fields.prim;
        let mhd = store.fields.mhd.as_ref().unwrap();
        prim.rho.view_mut().set(GHOST, 2.0);
        for kk in 0..3 {
            prim.vel[kk].view_mut().set(GHOST, VELOCITY[kk]);
            mhd.bcell[kk].view_mut().set(GHOST, FIELD[kk]);
        }
    }

    #[test]
    fn adiabatic_ghost_keeps_pressure_and_all_three_magnetic_components() {
        let sim = Plane::build(NewtonianMhd, IdealGas { gamma: 1.4 }, Cartesian)
            .cells([4, 3])
            .bounds([0.0; 2], [1.0; 2])
            .finish()
            .unwrap();
        fill_ghost(&sim.store);
        sim.fields
            .prim
            .pre_field()
            .unwrap()
            .view_mut()
            .set(GHOST, 3.0);

        for cell in [
            sim.prim_at(GHOST),
            sim.store.prim_at_as::<NewtonianMhd>(GHOST),
        ] {
            assert_eq!(cell.rho(), 2.0);
            assert_eq!(cell.pre(), 3.0);
            for kk in 0..3 {
                assert_eq!(cell.vel()[kk], VELOCITY[kk]);
                assert_eq!(cell.mag()[kk], FIELD[kk]);
            }
        }
    }

    #[test]
    fn isothermal_ghost_places_the_magnetic_components_directly_after_velocity() {
        let sim = Plane::build(IsothermalMhd, Isothermal { cs: 1.0 }, Cartesian)
            .cells([4, 3])
            .bounds([0.0; 2], [1.0; 2])
            .finish()
            .unwrap();
        fill_ghost(&sim.store);
        assert!(sim.fields.prim.pre_field().is_none());

        for cell in [
            sim.prim_at(GHOST),
            sim.store.prim_at_as::<IsothermalMhd>(GHOST),
        ] {
            assert_eq!(cell.rho(), 2.0);
            for kk in 0..3 {
                assert_eq!(cell.vel()[kk], VELOCITY[kk]);
                assert_eq!(cell.mag()[kk], FIELD[kk]);
            }
        }
    }
}
