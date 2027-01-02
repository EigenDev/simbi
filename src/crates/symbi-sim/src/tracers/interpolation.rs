// =============================================================================
// interpolation.rs
//
// build cloud-in-cell stencils and evaluate the transport coefficients from stage
// receipts.
//
// usage:
//   use crate::tracers::cic_stencil;
// =============================================================================

use crate::state::FieldStore;
use symbi_xpu::MemorySpace;

/// cell-centered flux-derived coefficients interpolated by continuous tracers.
pub struct ItoCoefficientFields<const D: usize, Mem: symbi_xpu::MemoryStorage> {
    pub drift: [symbi_grid::Field<f64, D, Mem>; D],
    pub variance: [symbi_grid::Field<f64, D, Mem>; D],
    pub third: [symbi_grid::Field<f64, D, Mem>; D],
}

/// accepted full-step mass transfers from which continuous-tracer moments derive.
pub struct ItoTransportReceipt<const D: usize, Mem: symbi_xpu::MemoryStorage> {
    pub source_mass: symbi_grid::Field<f64, D, Mem>,
    pub face_mass: [symbi_grid::Field<f64, D, Mem>; D],
    pub step_scale: f64,
}

impl<const D: usize, Mem: symbi_xpu::MemorySpace> ItoTransportReceipt<D, Mem> {
    pub fn zeros(domain: &symbi_algebra::Domain<D>) -> Result<Self, String> {
        Ok(Self {
            source_mass: symbi_grid::Field::zeros(domain).map_err(|err| err.to_string())?,
            face_mass: crate::state::array_field_zeros(domain).map_err(|err| err.to_string())?,
            step_scale: 1.0,
        })
    }
}

impl<const D: usize, Mem: symbi_xpu::MemorySpace> ItoCoefficientFields<D, Mem> {
    pub fn zeros(domain: &symbi_algebra::Domain<D>) -> Result<Self, String> {
        Ok(Self {
            drift: crate::state::array_field_zeros(domain).map_err(|err| err.to_string())?,
            variance: crate::state::array_field_zeros(domain).map_err(|err| err.to_string())?,
            third: crate::state::array_field_zeros(domain).map_err(|err| err.to_string())?,
        })
    }

    /// interpolate every directional moment rate to a physical particle position.
    pub fn interpolate(
        &self,
        geometry: &crate::state::PartitionGeometry<D>,
        position: [f64; D],
    ) -> Result<[crate::mass_transport::JumpMomentRates; D], String> {
        let stencil = cic_stencil(geometry, self.drift[0].domain(), position)?;
        Ok(std::array::from_fn(|dd| {
            crate::mass_transport::JumpMomentRates {
                drift: stencil.interpolate(&self.drift[dd]),
                variance: stencil.interpolate(&self.variance[dd]),
                third: stencil.interpolate(&self.third[dd]),
            }
        }))
    }
}

/// tensor-product linear interpolation from cell centers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CicStencil<const D: usize> {
    lower: [isize; D],
    upper_weight: [f64; D],
}

impl<const D: usize> CicStencil<D> {
    pub fn interpolate<Mem: symbi_xpu::MemorySpace>(
        &self,
        field: &symbi_grid::Field<f64, D, Mem>,
    ) -> f64 {
        let mut sum = 0.0;
        for corner in 0..(1usize << D) {
            let mut coord = self.lower;
            let mut weight = 1.0;
            for dd in 0..D {
                let upper = (corner & (1 << dd)) != 0;
                if upper {
                    coord[dd] += 1;
                    weight *= self.upper_weight[dd];
                } else {
                    weight *= 1.0 - self.upper_weight[dd];
                }
            }
            sum += weight * *field.view().at(coord);
        }
        sum
    }
}

/// construct the enclosing cell-center stencil on uniform or mapped axes.
pub fn cic_stencil<const D: usize>(
    geometry: &crate::state::PartitionGeometry<D>,
    domain: &symbi_algebra::Domain<D>,
    position: [f64; D],
) -> Result<CicStencil<D>, String> {
    let mut lower = [0isize; D];
    let mut upper_weight = [0.0; D];
    for dd in 0..D {
        // local indices; positions at the whole-grid index, so a tile placed by index offset
        // interpolates the whole grid's cells
        let containing = geometry.cell_at(dd, position[dd]);
        let center = |ii: isize| {
            let mut idx = [0isize; D];
            idx[dd] = ii;
            geometry.cell_coord(idx)[dd]
        };
        let base = if position[dd] < center(containing) {
            containing - 1
        } else {
            containing
        };
        let space = &domain.spaces[dd];
        if base < space.lo || base + 1 >= space.hi {
            return Err(format!(
                "particle coordinate {} on axis {} lies outside the interpolation domain",
                position[dd], dd
            ));
        }
        let lo = center(base);
        let hi = center(base + 1);
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return Err(format!(
                "invalid cell-center interval [{lo}, {hi}] on axis {dd}"
            ));
        }
        lower[dd] = base;
        upper_weight[dd] = ((position[dd] - lo) / (hi - lo)).clamp(0.0, 1.0);
    }
    Ok(CicStencil {
        lower,
        upper_weight,
    })
}

/// start a continuous-tracer receipt from the step-entry cell masses.
pub fn begin_ito_transport_store<
    const D: usize,
    const DOF: usize,
    M,
    Mem,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
>(
    sim: &mut FieldStore<D, DOF, Mem, Sc>,
    geometry: &symbi_geometry::BlockGeometry<M, Sc, D>,
) -> Result<(), String>
where
    M: symbi_geometry::Metric<Sc, D> + Copy,
    Mem: MemorySpace,
{
    let scale = if sim.motion.homologous {
        sim.motion.a
    } else {
        1.0
    };
    let mut receipt = ItoTransportReceipt::zeros(&sim.geom.allocated)?;
    receipt.step_scale = scale;
    for coord in sim.geom.interior.iter() {
        let mass = sim.fields.cons.den.view().at(coord).to_f64()
            * geometry
                .labframe_volume(coord, Sc::from_f64(scale))
                .to_f64();
        receipt.source_mass.view_mut().set(coord, mass);
    }
    sim.ito_transport = Some(receipt);
    Ok(())
}

/// fold one hydro stage's signed face masses into the accepted-step receipt.
pub fn accumulate_ito_transport_stage_store<
    const D: usize,
    const DOF: usize,
    M,
    Mem,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
>(
    sim: &mut FieldStore<D, DOF, Mem, Sc>,
    geometry: &symbi_geometry::BlockGeometry<M, Sc, D>,
    ac: f64,
) -> Result<(), String>
where
    M: symbi_geometry::Metric<Sc, D> + Copy,
    Mem: MemorySpace,
{
    let receipt = sim
        .ito_transport
        .as_ref()
        .ok_or_else(|| "ito transport receipt was not initialized".to_string())?;
    let scale = if sim.motion.homologous {
        sim.motion.a
    } else {
        1.0
    };
    for dd in 0..D {
        for coord in sim.geom.interior.iter() {
            let stage_mass = sim.fields.flux[dd].den.view().at(coord).to_f64()
                * geometry
                    .labframe_face_area(coord, dd, Sc::from_f64(scale))
                    .to_f64()
                * sim.dt;
            let history = *receipt.face_mass[dd].view().at(coord);
            receipt.face_mass[dd].view_mut().set(
                coord,
                crate::mass_transport::fold_accepted_face_mass(history, stage_mass, ac)?,
            );
            if coord[dd] == sim.geom.interior.spaces[dd].hi - 1 {
                let mut high = coord;
                high[dd] += 1;
                let stage_mass = sim.fields.flux[dd].den.view().at(high).to_f64()
                    * geometry
                        .labframe_face_area(high, dd, Sc::from_f64(scale))
                        .to_f64()
                    * sim.dt;
                let history = *receipt.face_mass[dd].view().at(high);
                receipt.face_mass[dd].view_mut().set(
                    high,
                    crate::mass_transport::fold_accepted_face_mass(history, stage_mass, ac)?,
                );
            }
        }
    }
    Ok(())
}

/// materialize continuous-tracer moment rates from the accepted-step receipt.
pub fn materialize_ito_coefficients_store<
    const D: usize,
    const DOF: usize,
    M,
    Mem,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric,
>(
    sim: &mut FieldStore<D, DOF, Mem, Sc>,
    geometry: &symbi_geometry::BlockGeometry<M, Sc, D>,
) -> Result<(), String>
where
    M: symbi_geometry::Metric<Sc, D> + Copy,
    Mem: MemorySpace,
{
    let interior = sim.geom.interior.clone();
    let coefficients = ItoCoefficientFields::zeros(&sim.geom.allocated)?;
    let receipt = sim
        .ito_transport
        .as_ref()
        .ok_or_else(|| "ito transport receipt was not initialized".to_string())?;
    for coord in interior.iter() {
        let source_mass = *receipt.source_mass.view().at(coord);
        for dd in 0..D {
            let mut high = coord;
            high[dd] += 1;
            let low_mass = *receipt.face_mass[dd].view().at(coord);
            let high_mass = *receipt.face_mass[dd].view().at(high);
            let mass_to_minus = (-low_mass).max(0.0);
            let mass_to_plus = high_mass.max(0.0);
            let width = geometry.cell_width(coord, dd).to_f64() * receipt.step_scale;
            let rates = crate::mass_transport::accepted_face_moment_rates(
                source_mass,
                mass_to_minus,
                mass_to_plus,
                width,
                sim.dt,
            )?;
            coefficients.drift[dd].view_mut().set(coord, rates.drift);
            coefficients.variance[dd]
                .view_mut()
                .set(coord, rates.variance);
            coefficients.third[dd].view_mut().set(coord, rates.third);
        }
    }
    sim.ito_coefficients = Some(coefficients);
    Ok(())
}
