// =============================================================================
// ports.rs
//
// bind traced fluxes to the active face sweep and to stored fields by axis.
// trace keys preserve the positional kernel interface. FieldRef selects storage.
//
// usage:
//   let mass = GasFlux::Mass.on(sweep);
// =============================================================================

use super::{FieldRef, Gv, TraceCx, gv_field_at, gv_register_field};
use symbi_ir::{KernelWrite, KernelWrites, PhysComp, SweepAxis};

pub(super) struct Port {
    key: String,
    field: FieldRef,
}

impl Port {
    fn new(key: impl Into<String>, field: FieldRef) -> Self {
        Self {
            key: key.into(),
            field,
        }
    }

    fn canonical(field: FieldRef) -> Self {
        Self::new(field.name(), field)
    }

    pub(super) fn read<'t>(&self, cx: TraceCx<'t>) -> Gv<'t> {
        cx.field(&self.key, self.field)
    }

    pub(super) fn shifted<'t>(&self, cx: TraceCx<'t>, ndim: u8, dir: u8, offset: i32) -> Gv<'t> {
        cx.field_shifted(&self.key, self.field, ndim, dir, offset)
    }

    pub(super) fn at<'t>(&self, cx: TraceCx<'t>, offsets: &[i32]) -> Gv<'t> {
        gv_field_at(cx, &self.key, self.field, offsets.len(), offsets)
    }

    pub(super) fn register(&self, cx: TraceCx) {
        gv_register_field(cx, &self.key, self.field);
    }

    pub(super) fn write(self, value: Gv<'_>) -> KernelWrite {
        KernelWrite::new(self.key, self.field, value.node())
    }

    pub(super) fn replace(self, value: Gv<'_>) -> KernelWrite {
        KernelWrite::new(format!("{}_new", self.key), self.field, value.node())
    }
}

/// cell inputs to the face reconstruction, in physical component order.
#[derive(Clone, Copy)]
pub(super) enum Primitive {
    Density,
    Velocity(PhysComp),
    Pressure,
    Magnetic(PhysComp),
}

impl Primitive {
    pub(super) fn port(self) -> Port {
        match self {
            Self::Density => Port::new("prim_rho", FieldRef::PrimRho),
            Self::Pressure => Port::new("prim_pre", FieldRef::PrimPre),
            Self::Velocity(component) => {
                let cc = component.index() as u8;
                Port::new(format!("prim_v{cc}"), FieldRef::PrimVel(cc))
            }
            Self::Magnetic(component) => {
                let cc = component.index() as u8;
                Port::new(format!("prim_b{cc}"), FieldRef::PrimMag(cc))
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum GasFlux {
    Mass,
    Momentum(PhysComp),
    Energy,
}

impl GasFlux {
    fn field(self) -> FieldRef {
        match self {
            Self::Mass => FieldRef::flux_den(),
            Self::Momentum(component) => FieldRef::flux_mom(component.index() as u8),
            Self::Energy => FieldRef::flux_nrg(),
        }
    }

    pub(super) fn active(self) -> Port {
        let key = match self {
            Self::Mass => "flux_den".into(),
            Self::Momentum(component) => format!("flux_mom_{}", component.index()),
            Self::Energy => "flux_nrg".into(),
        };
        Port::new(key, self.field())
    }

    pub(super) fn on(self, sweep: SweepAxis) -> Port {
        let axis = sweep.index();
        let key = match self {
            Self::Mass => format!("mass_flux_{axis}"),
            Self::Momentum(component) => format!("mom_flux_{}_{axis}", component.index()),
            Self::Energy => format!("nrg_flux_{axis}"),
        };
        Port::new(key, self.field().bind_flux(sweep))
    }

    pub(super) fn faces<'t>(self, cx: TraceCx<'t>, ndim: usize, sweep: SweepAxis) -> [Gv<'t>; 2] {
        let port = self.on(sweep);
        let read = |shift| port.shifted(cx, ndim as u8, sweep.index() as u8, shift);
        [read(0), read(1)]
    }
}

/// emit the conserved gas block in manifest order for every closure.
pub(super) fn gas_writes<'t>(
    mass: Gv<'t>,
    momentum: &[Gv<'t>],
    energy: Option<Gv<'t>>,
) -> KernelWrites {
    let mut writes = vec![GasFlux::Mass.active().write(mass)];
    for (cc, &value) in momentum.iter().enumerate() {
        writes.push(GasFlux::Momentum(PhysComp::new(cc)).active().write(value));
    }
    if let Some(value) = energy {
        writes.push(GasFlux::Energy.active().write(value));
    }
    writes
}

/// the fan resolves a field and transports its induction flux on the same face.
#[derive(Clone, Copy)]
pub(super) struct Magnetic(pub(super) PhysComp);

impl Magnetic {
    pub(super) fn flux(self) -> Port {
        let cc = self.0.index() as u8;
        Port::new(format!("flux_mag_{cc}"), FieldRef::FluxMag(cc))
    }

    pub(super) fn resolved(self) -> Port {
        let cc = self.0.index() as u8;
        Port::new(format!("face_mag_{cc}"), FieldRef::FaceMag(cc))
    }

    pub(super) fn flux_on(self, sweep: SweepAxis) -> Port {
        Port::canonical(FieldRef::FluxMag(self.0.index() as u8).bind_flux(sweep))
    }

    pub(super) fn cell(self) -> Port {
        Port::canonical(FieldRef::BCell(self.0.index() as u8))
    }

    pub(super) fn snapshot(self) -> Port {
        Port::canonical(FieldRef::BCellN(self.0.index() as u8))
    }
}

pub(super) fn dye_flux(sweep: SweepAxis) -> Port {
    let axis = sweep.index() as u8;
    Port::new(format!("chi_flux_{axis}"), FieldRef::ChiFlux(axis))
}
