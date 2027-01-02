// =============================================================================
// test_env.rs
//
// runs a named test with a process-local startup setting.
// usage:
//   if test_env::rerun("my_test", "SYMBI_PROFILE") { return; }
// =============================================================================

use std::process::Command;

/// each process initializes its own cached policy before any worker starts.
pub fn rerun(test: &str, setting: &str) -> bool {
    let fused = setting == "SYMBI_FUSE";
    if std::env::var(setting).as_deref() == Ok("1")
        && (!fused || std::env::var_os("SYMBI_UNFUSE").is_none())
    {
        return false;
    }
    let mut child = Command::new(std::env::current_exe().expect("test binary path"));
    child.args(["--exact", test, "--nocapture", "--color=never"]).env(setting, "1");
    if fused {
        child.env_remove("SYMBI_UNFUSE");
    }
    let result = child.output().expect("start isolated test");
    let stdout = String::from_utf8_lossy(&result.stdout);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        result.status.success() && stdout.contains("test result: ok. 1 passed; 0 failed;"),
        "{test} with {setting}=1 returned {}\n{stdout}\n{stderr}",
        result.status
    );
    print!("{stdout}");
    eprint!("{stderr}");
    true
}
