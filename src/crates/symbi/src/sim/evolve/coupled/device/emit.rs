// =============================================================================
// emit.rs
//
// render pointwise SYMBI programs as functions over one lane's local arrays.
// the predictor chooses sample clocks and binds columns by physical role.
//
// usage:
//   let source = operators(target);
// =============================================================================
use super::super::{EOS, THETA};
use std::fmt::Write;
use symbi_discretize::constrained_transport::{Axis, Face, Induction};
use symbi_discretize::gv::sampled::{self, SampleKernel};
use symbi_ir::{
    FieldBind, FieldRef, StateComp, StateSlot,
    backends::{
        kernel::{CRenderer, prepared_from_ir},
        render::KernelRenderer,
    },
    emit::TargetConfig,
};

fn point(
    source: &mut String,
    renderer: &CRenderer,
    name: &str,
    inputs: &[FieldBind],
    outputs: &[FieldBind],
) {
    let ir = symbi_aot::ir_by_name(name).expect("registered coupled point operator");
    let op = prepared_from_ir(ir);
    render_point(source, renderer, name, inputs, outputs, &op);
}

fn render_point(
    source: &mut String,
    renderer: &CRenderer,
    name: &str,
    inputs: &[FieldBind],
    outputs: &[FieldBind],
    op: &symbi_ir::backends::render::Prepared,
) {
    assert!(op.coord_components.is_empty() && op.device_preamble.is_empty());
    assert_eq!(op.field_writes.len(), outputs.len());
    writeln!(
        source,
        "__device__ inline void {name}(const Real* src, Real* dst) {{"
    )
    .unwrap();
    for (key, role) in &op.field_inputs {
        let index = inputs
            .iter()
            .position(|port| port == role)
            .expect("point input port");
        writeln!(source, "    Real {} = src[{index}];", key.as_str()).unwrap();
    }
    for scalar in &op.scalar_params {
        let slot = scalar.name();
        let value = match slot.as_str() {
            "gamma" => EOS.gamma,
            "theta" => THETA,
            _ => panic!("unknown scalar {slot} in {name}"),
        };
        writeln!(source, "    Real {slot} = Real({value});").unwrap();
    }
    for stmt in &op.scalarized.body {
        writeln!(source, "{}", renderer.render_stmt(stmt)).unwrap();
    }
    for (index, role) in outputs.iter().enumerate() {
        let pos = op
            .field_writes
            .iter()
            .position(|port| port == role)
            .expect("point output port");
        let expression = renderer.render_output(&op.scalarized.outputs[pos]);
        writeln!(source, "    dst[{index}] = {expression};").unwrap();
    }
    source.push_str("}\n");
}

pub(super) fn operators(target: TargetConfig) -> String {
    use FieldRef::*;
    use StateComp::*;
    let mut source = format!("using Real = {};\n", target.precision.c_type());
    let renderer = CRenderer { target };
    for (name, normal) in [("seam_energy_x", Axis::X), ("seam_energy_y", Axis::Y)] {
        let program = symbi_ir::trace_kernel(|cx| {
            let row: [_; 5] =
                std::array::from_fn(|ii| cx.field(&format!("sample_in_{ii}"), sampled::input(ii)));
            let face = Face { normal, at: [0; 3] };
            let flux = face.compatible_energy_flux(
                2,
                row[0],
                |edge| row[if edge.at == face.at { 1 } else { 2 }],
                |_| Induction {
                    flux: row[3],
                    resolved: row[4],
                },
            );
            vec![symbi_ir::KernelWrite::new(
                "sample_out_0",
                sampled::output(0),
                flux.node(),
            )]
        });
        let kernel = program.kernel();
        let op = symbi_ir::prepare(
            kernel.graph(),
            &symbi_ir::KernelEmitInputs {
                kernel_name: name,
                ndim: 1,
                target: renderer.target.clone(),
                coalesce_layout: true,
                field_inputs: kernel.field_inputs(),
                scalar_params: kernel.scalar_params(),
                field_writes: program.writes(),
                coord_components: kernel.coord_components(),
                device_preamble: &[],
                tile_spec: None,
            },
        );
        render_point(
            &mut source,
            &renderer,
            name,
            &(0..5).map(sampled::input).collect::<Vec<_>>(),
            &[sampled::output(0)],
            &op,
        );
    }
    for kernel in SampleKernel::ALL {
        let (reads, writes) = kernel.shape();
        point(
            &mut source,
            &renderer,
            kernel.name(),
            &(0..reads).map(sampled::input).collect::<Vec<_>>(),
            &(0..writes).map(sampled::output).collect::<Vec<_>>(),
        );
    }
    let conserved = |comp| State {
        slot: StateSlot::Cons,
        comp,
    };
    let gas = [PrimRho, PrimPre, PrimVel(0), PrimVel(1), PrimVel(2)];
    let fields = |roles: &[FieldRef]| {
        roles
            .iter()
            .copied()
            .map(FieldBind::Ref)
            .collect::<Vec<_>>()
    };
    let magnetized = |gas: &[FieldRef], magnetic: fn(u8) -> FieldRef| {
        fields(&[gas, &[magnetic(0), magnetic(1), magnetic(2)]].concat())
    };
    let cons = [Den, Nrg, Mom(0), Mom(1), Mom(2)].map(conserved);
    point(
        &mut source,
        &renderer,
        "rmhd_c2p_2d",
        &magnetized(&cons, ConsMag),
        &fields(&[&gas[..], &[Scratch]].concat()),
    );
    point(
        &mut source,
        &renderer,
        "rmhd_wave_speeds_cell_2d",
        &magnetized(&gas, PrimMag),
        &fields(&[WaveSpeedL(0), WaveSpeedR(0), WaveSpeedL(1), WaveSpeedR(1)]),
    );
    source
}
