// =============================================================================
// hiprtc.rs
//
// hipRTC: amd's runtime HIP compiler (libhiprtc.so, often folded into libamdhip64).
// compiles a HIP/cuda-c++ source string straight to a code object in-process -- the
// hip analog of nvrtc. same rule: every
// accelerator compiles at runtime via its own runtime compiler, no shelled toolchain.
//
// unlike nvrtc (source -> virtual ptx, re-jitted by the driver at load), hiprtc emits
// a final code object for a specific gpu arch. so the target arch matters: it comes
// from `SYMBI_HIP_ARCH` (e.g. `gfx90a`, `gfx942`) when set, else hiprtc defaults to the
// attached device. set the env var on the cluster only if auto-detect is insufficient
// (cross-arch build, or a driver with no default arch).
//
// link: -lhiprtc (set in build.rs under the hip feature).
// =============================================================================

#![allow(non_camel_case_types)]

use crate::error::{self, XpuError};
use std::ffi::{CString, c_char, c_int, c_void};

type hiprtcResult = c_int;
type hiprtcProgram = *mut c_void;

const HIPRTC_SUCCESS: hiprtcResult = 0;

// safety: the bindings use the HIPRTC C ABI for program handles, sizes and option arrays.
unsafe extern "C" {
    fn hiprtcCreateProgram(
        prog: *mut hiprtcProgram,
        src: *const c_char,
        name: *const c_char,
        num_headers: c_int,
        headers: *const *const c_char,
        include_names: *const *const c_char,
    ) -> hiprtcResult;
    fn hiprtcCompileProgram(
        prog: hiprtcProgram,
        num_options: c_int,
        options: *const *const c_char,
    ) -> hiprtcResult;
    fn hiprtcGetCodeSize(prog: hiprtcProgram, size: *mut usize) -> hiprtcResult;
    fn hiprtcGetCode(prog: hiprtcProgram, code: *mut c_char) -> hiprtcResult;
    fn hiprtcGetProgramLogSize(prog: hiprtcProgram, size: *mut usize) -> hiprtcResult;
    fn hiprtcGetProgramLog(prog: hiprtcProgram, log: *mut c_char) -> hiprtcResult;
    fn hiprtcDestroyProgram(prog: *mut hiprtcProgram) -> hiprtcResult;
}

/// the options every kernel compiles with: `--offload-arch=<SYMBI_HIP_ARCH>` when the variable is
/// set, and none otherwise, where hiprtc targets the attached device under its own defaults
pub fn compile_options() -> Vec<String> {
    std::env::var("SYMBI_HIP_ARCH").ok().map(|a| format!("--offload-arch={a}")).into_iter().collect()
}

/// compile a HIP/cuda-c++ source string to a code object via hipRTC. on a compile error, the
/// hipRTC program log (the actual compiler diagnostics) is returned in the error detail. the
/// returned bytes are a binary code object -- `HipSpace::load_module` loads them as-is.
pub fn compile_code(source: &str, kernel_name: &str) -> error::Result<Vec<u8>> {
    let arch_opt: Vec<CString> = compile_options()
        .into_iter()
        .map(|o| CString::new(o).expect("a compile option has no interior NUL"))
        .collect();

    let src = CString::new(source).map_err(|_| XpuError {
        operation: "hiprtc source",
        code: -1,
        detail: "kernel source has an interior NUL".into(),
    })?;
    let name = CString::new(format!("{kernel_name}.hip")).map_err(|_| XpuError {
        operation: "hiprtc name",
        code: -1,
        detail: "kernel name has an interior NUL".into(),
    })?;

    let mut prog: hiprtcProgram = std::ptr::null_mut();
    check(
        // safety: the source and program name are live C strings. the compiler receives a writable
        // program handle and zero headers.
        unsafe {
            hiprtcCreateProgram(
                &mut prog,
                src.as_ptr(),
                name.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            )
        },
        "hiprtcCreateProgram",
    )?;

    let opts: Vec<*const c_char> = arch_opt.iter().map(|c| c.as_ptr()).collect();
    // safety: the option count matches the array of live C string pointers for this program.
    let res = unsafe {
        hiprtcCompileProgram(
            prog,
            opts.len() as c_int,
            if opts.is_empty() {
                std::ptr::null()
            } else {
                opts.as_ptr()
            },
        )
    };
    if res != HIPRTC_SUCCESS {
        let log = program_log(prog);
        // safety: the failed program remains owned here and is destroyed once after reading its
        // log.
        unsafe {
            let _ = hiprtcDestroyProgram(&mut prog);
        }
        return Err(XpuError {
            operation: "hiprtcCompileProgram",
            code: res,
            detail: format!("hipRTC failed to compile '{kernel_name}':\n{log}"),
        });
    }

    let mut size: usize = 0;
    check(
        // safety: the successfully compiled program remains live and the byte count output is
        // writable.
        unsafe { hiprtcGetCodeSize(prog, &mut size) },
        "hiprtcGetCodeSize",
    )?;
    let mut code = vec![0u8; size];
    check(
        // safety: the output buffer holds the byte count reported by this same compiled program.
        unsafe { hiprtcGetCode(prog, code.as_mut_ptr() as *mut c_char) },
        "hiprtcGetCode",
    )?;
    // safety: the image has been copied and this caller still owns the live program handle.
    unsafe {
        let _ = hiprtcDestroyProgram(&mut prog);
    }
    dump_kernel(kernel_name, source, &code);
    Ok(code)
}

/// with SIMBI_DUMP_KERNELS=<dir>, the source and the compiled code object of every kernel this
/// process compiles, as <dir>/<kernel>.hip and <dir>/<kernel>.co (an amdgpu ELF, readable with
/// llvm-objdump -d); unset, nothing is written
fn dump_kernel(kernel_name: &str, source: &str, code: &[u8]) {
    let Ok(dir) = std::env::var("SIMBI_DUMP_KERNELS") else {
        return;
    };
    let dir = std::path::Path::new(&dir);
    let written = std::fs::create_dir_all(dir)
        .and_then(|()| std::fs::write(dir.join(format!("{kernel_name}.hip")), source))
        .and_then(|()| std::fs::write(dir.join(format!("{kernel_name}.co")), code));
    if let Err(e) = written {
        eprintln!("SIMBI kernel dump: {kernel_name} into {dir:?}: {e}");
    }
}

/// read the hipRTC program log (compiler diagnostics) for a failed compile.
fn program_log(prog: hiprtcProgram) -> String {
    let mut size: usize = 0;
    // safety: the log size output is a writable size_t slot and the program is still live.
    if unsafe { hiprtcGetProgramLogSize(prog, &mut size) } != HIPRTC_SUCCESS || size <= 1 {
        return String::new();
    }
    let mut buf = vec![0u8; size];
    // safety: the writable buffer has the exact log capacity just reported for this program.
    if unsafe { hiprtcGetProgramLog(prog, buf.as_mut_ptr() as *mut c_char) } != HIPRTC_SUCCESS {
        return String::new();
    }
    if buf.last() == Some(&0) {
        buf.pop();
    }
    String::from_utf8_lossy(&buf).into_owned()
}

fn check(res: hiprtcResult, op: &'static str) -> error::Result<()> {
    if res == HIPRTC_SUCCESS {
        Ok(())
    } else {
        Err(XpuError::new(op, res))
    }
}
