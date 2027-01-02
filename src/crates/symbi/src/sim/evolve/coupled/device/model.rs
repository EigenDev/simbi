// =============================================================================
// model.rs
//
// exercise generated predictor launches serially on host allocations.
// usage: compare full stage transfers with the independent CPU driver.
// =============================================================================
use super::{
    Frame,
    dispatch::{Pass, Program, source},
};
use libloading::Library;
use std::{fs, process::Command, sync::OnceLock};
use symbi_ir::emit::{Precision, Target, TargetConfig};

const HOST: &str = r#"
#include <cmath>
#include <cstring>
static double __longlong_as_double(long long bits) {
    double out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}
static float __int_as_float(int bits) {
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

using namespace std;
#define __global__
#define __device__
static thread_local struct Dim {unsigned x;} blockIdx, blockDim, threadIdx;
static unsigned long long atomicAdd(unsigned long long* p, unsigned long long inc) {
    unsigned long long past = *p;
    *p += inc;
    return past;
}
"#;

pub(super) struct Module(Library);

impl Module {
    pub(super) fn program(precision: Precision) -> Program {
        static DOUBLE: OnceLock<Module> = OnceLock::new();
        static SINGLE: OnceLock<Module> = OnceLock::new();
        let (cache, target) = match precision {
            Precision::F32 => (&SINGLE, Target::Hip),
            Precision::F64 => (&DOUBLE, Target::Cuda),
        };
        Program::Local(
            cache.get_or_init(|| Self::build(TargetConfig { target, precision })),
            None,
        )
    }

    fn build(target: TargetConfig) -> Self {
        let scratch = std::env::temp_dir().join(format!(
            "symbi-coupled-{}-{}",
            std::process::id(),
            target.precision.c_type()
        ));
        fs::create_dir(&scratch).unwrap();
        let input = scratch.join("model.cpp");
        let output = scratch.join("model.so");
        let mut text = HOST.to_string();
        text.push_str(&source(target));
        text.push_str(
            r#"
extern "C" void run(unsigned pass, Frame* grid, unsigned count) {
    using Launch = void (*)(Frame, unsigned);
    Launch table[] = {
"#,
        );
        for ii in 0..=Pass::Accumulate as usize {
            text.push_str(&format!("coupled_{ii},"));
        }
        text.push_str(
            r#"
    };
    blockDim.x = 64;
    for (unsigned ii = 0; ii < (count+63)/64; ++ii) {
        blockIdx.x = ii;
        for (unsigned jj = 0; jj < 64; ++jj) {
            threadIdx.x = jj;
            table[pass](*grid,count);
        }
    }
}
"#,
        );
        fs::write(&input, text).unwrap();
        let result = Command::new("c++")
            .args([
                "-std=c++17",
                "-O1",
                "-ffp-contract=off",
                "-fno-fast-math",
                "-shared",
                "-fPIC",
            ])
            .arg(&input)
            .arg("-o")
            .arg(&output)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        // this library is the freshly compiled test module in a private directory.
        // safety: the library is built from the local generated kernel and test wrapper. its
        // static initialization runs with those dependencies loaded.
        let module = Self(unsafe { Library::new(&output).unwrap() });
        fs::remove_file(input).unwrap();
        fs::remove_file(output).unwrap();
        fs::remove_dir(scratch).unwrap();
        module
    }

    pub(super) fn run(&self, mut frame: Frame, lanes: u32, pass: Pass) {
        type Launch = unsafe extern "C" fn(u32, *mut Frame, u32);
        // the wrapper takes the exact C layout of the frame for this launch.
        // safety: the wrapper exports run with the C ABI of Launch. the library and the frame
        // allocations outlive this synchronous call.
        unsafe { self.0.get::<Launch>(b"run").unwrap()(pass as u32, &mut frame, lanes) }
    }
}
