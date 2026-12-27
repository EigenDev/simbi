// =============================================================================
// recovery.rs
//
// launch the emitted gas and dye kernels on one shared cell layout.
// usage:
//   let [separate, fused] = recovery::plans(true);
// =============================================================================

use symbi_aot::{
    CpuField, CpuFieldMut, KernelFn, OrderedNumeric, Scalar, adiabatic_c2p_2d,
    adiabatic_c2p_2d_serial, adiabatic_dye_c2p_2d, adiabatic_dye_c2p_2d_serial, chi_c2p_2d,
    chi_c2p_2d_serial,
};

pub enum Plan<S> {
    Separate { gas: KernelFn<S>, dye: KernelFn<S> },
    Fused(KernelFn<S>),
}

pub fn plans<S: Scalar + OrderedNumeric>(parallel: bool) -> [Plan<S>; 2] {
    use Plan::{Fused, Separate};
    if parallel {
        [
            Separate {
                gas: adiabatic_c2p_2d,
                dye: chi_c2p_2d,
            },
            Fused(adiabatic_dye_c2p_2d),
        ]
    } else {
        [
            Separate {
                gas: adiabatic_c2p_2d_serial,
                dye: chi_c2p_2d_serial,
            },
            Fused(adiabatic_dye_c2p_2d_serial),
        ]
    }
}

impl<S: Scalar> Plan<S> {
    pub fn run(&self, grid: [u32; 2], input: &[Vec<S>; 5], output: &mut [Vec<S>; 6], gamma: S) {
        let lo = [0, 0];
        let fields = input
            .each_ref()
            .map(|data| CpuField::from_layout(data, &lo, &grid));
        let mut writes = output
            .each_mut()
            .map(|data| CpuFieldMut::from_layout(data, &lo, &grid));
        match self {
            Plan::Separate { gas, dye } => {
                gas(&fields[..4], &mut writes[..5], &grid, &lo, &[], &[gamma]);
                dye(
                    &[fields[4], fields[0]],
                    &mut writes[5..],
                    &grid,
                    &lo,
                    &[],
                    &[],
                );
            }
            Plan::Fused(kernel) => kernel(&fields, &mut writes, &grid, &lo, &[], &[gamma]),
        }
    }
}
