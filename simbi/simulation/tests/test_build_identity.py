# =============================================================================
# test_build_identity.py
#
# the build-identity verdict every simulation session applies before its first test
# (parity_harness.stale_binary), on a scratch git repository laid out as this one:
# - a build of the head with the compiled sources unchanged is current, and stays current after
#   a python-only edit, committed or not
# - an edit to the compiled sources (a crate source or a cargo manifest), committed or not,
#   makes it stale and names the changed file
# - an untracked file under the compiled sources makes it stale and names the file; an ignored
#   one leaves it current
# - a build from uncommitted compiled sources, or from a commit the repository lacks, is stale
# - a git command that fails while the sources are compared makes it stale, naming the command
#
# the extension's build script (src/crates/symbi-py/build.rs) stamps the `-dirty` suffix that
# verdict reads. compiled alone and run in the scratch repository, it marks a build clean on
# committed compiled sources and through a python-only edit, and dirty when an untracked file
# sits under the compiled sources or git status fails
#
# run: pytest simbi/simulation/tests/test_build_identity.py
# =============================================================================
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from simbi.simulation.tests import parity_harness as ph


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout.strip()


def scratch_repository(root: Path) -> str:
    """a repository holding a crate source, the cargo manifests and a python module; its head"""
    git(root, "init", "-q")
    git(root, "config", "user.email", "test@example.invalid")
    git(root, "config", "user.name", "test")
    for path, text in (("src/crates/kernel/src/lib.rs", "pub fn a() {}\n"), ("src/Cargo.toml", "[workspace]\n"),
                       ("src/Cargo.lock", "# lock\n"), ("simbi/module.py", "A = 1\n"),
                       (".gitignore", "*.orig\n")):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "base")
    return git(root, "rev-parse", "HEAD")


def verdict(built: str, root: Path) -> str | None:
    return ph.stale_binary({"built": built, "head": git(root, "rev-parse", "HEAD")}, root=root)


def test_a_build_of_the_head_stays_current_through_python_only_edits(tmp_path: Path) -> None:
    base = scratch_repository(tmp_path)
    assert verdict(base, tmp_path) is None, "a build of the unchanged head is stale"
    (tmp_path / "simbi/module.py").write_text("A = 2\n")
    assert verdict(base, tmp_path) is None, "an uncommitted python edit made the build stale"
    git(tmp_path, "commit", "-q", "-am", "python only")
    assert verdict(base, tmp_path) is None, "a committed python edit made the build stale"


def test_an_edit_to_the_compiled_sources_makes_the_build_stale(tmp_path: Path) -> None:
    for path in ("src/crates/kernel/src/lib.rs", "src/Cargo.toml", "src/Cargo.lock"):
        root = tmp_path / path.replace("/", "_")
        root.mkdir()
        base = scratch_repository(root)
        (root / path).write_text((root / path).read_text() + "// changed\n")
        uncommitted = verdict(base, root)
        assert uncommitted is not None and path in uncommitted, f"an uncommitted edit to {path}: {uncommitted!r}"
        git(root, "commit", "-q", "-am", "compiled source")
        committed = verdict(base, root)
        assert committed is not None and path in committed, f"a committed edit to {path}: {committed!r}"


def test_a_dirty_build_or_an_unknown_commit_is_stale(tmp_path: Path) -> None:
    base = scratch_repository(tmp_path)
    dirty = verdict(f"{base}-dirty", tmp_path)
    assert dirty is not None and "uncommitted sources" in dirty, dirty
    unknown = verdict("0" * 40, tmp_path)
    assert unknown is not None and "not in this repository" in unknown, unknown


def test_an_untracked_compiled_source_makes_the_build_stale(tmp_path: Path) -> None:
    base = scratch_repository(tmp_path)
    (tmp_path / "src/crates/kernel/src/scratch.rs.orig").write_text("pub fn b() {}\n")
    assert verdict(base, tmp_path) is None, "an ignored file made the build stale"
    (tmp_path / "src/crates/kernel/src/module.rs").write_text("pub fn b() {}\n")
    untracked = verdict(base, tmp_path)
    assert untracked is not None and "src/crates/kernel/src/module.rs" in untracked, untracked


def test_a_failed_comparison_makes_the_build_stale(tmp_path: Path, monkeypatch) -> None:
    base = scratch_repository(tmp_path)
    assert verdict(base, tmp_path) is None, "the comparison's premise: a current build"
    git_command = ph._git
    for failing in ("diff", "ls-files"):
        def failed(*args: str, root: Path = ph.REPO_ROOT, failing: str = failing) -> subprocess.CompletedProcess:
            if args[0] == failing:
                return subprocess.CompletedProcess(["git", *args], 128, stdout="", stderr="fatal: injected")
            return git_command(*args, root=root)

        monkeypatch.setattr(ph, "_git", failed)
        stale = verdict(base, tmp_path)
        assert stale is not None and f"git {failing} exited 128" in stale and "injected" in stale, stale


def stamped_dirty(probe: Path, root: Path, path: str | None = None) -> str:
    """the dirty flag the build script stamps for the repository at `root`, with the build's
    identity overrides unset and `path` searched for git when given"""
    env = {k: v for k, v in os.environ.items() if k not in ("SIMBI_BUILD_GIT_SHA", "SIMBI_BUILD_GIT_DIRTY")}
    env["CARGO_MANIFEST_DIR"] = str(root / "src/crates/kernel")
    if path is not None:
        env["PATH"] = path
    out = subprocess.run([str(probe)], capture_output=True, text=True, check=True, env=env).stdout
    flags = [line.split("=")[-1] for line in out.splitlines() if line.startswith("cargo:rustc-env=SIMBI_BUILD_GIT_DIRTY=")]
    assert len(flags) == 1, out
    return flags[0]


@pytest.fixture(scope="module")
def identity_probe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    rustc = shutil.which("rustc")
    if rustc is None:
        pytest.skip("the build script is compiled alone; this environment has no rustc")
    probe = tmp_path_factory.mktemp("build_identity") / "probe"
    subprocess.run([rustc, "--edition", "2021", "-o", str(probe), str(ph.REPO_ROOT / "src/crates/symbi-py/build.rs")],
                   capture_output=True, text=True, check=True)
    return probe


def test_stamping_a_clean_source_keeps_the_watched_index_unchanged(
    tmp_path: Path, identity_probe: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    scratch_repository(root)
    # a restored source can have the original contents and a different timestamp.
    # refreshing its cached stat data invalidates the next Cargo build.
    source = root / "src/crates/kernel/src/lib.rs"
    os.utime(source, (1_600_000_000, 1_600_000_000))
    index = root / ".git/index"
    before = index.stat().st_mtime_ns, index.read_bytes()
    monkeypatch.setenv("GIT_OPTIONAL_LOCKS", "1")
    assert stamped_dirty(identity_probe, root) == "0"
    assert (index.stat().st_mtime_ns, index.read_bytes()) == before
    source.write_text("pub fn changed() {}\n")
    assert stamped_dirty(identity_probe, root) == "1"


def test_the_build_script_stamps_untracked_sources_and_a_failed_status_dirty(
    tmp_path: Path, identity_probe: Path
) -> None:
    probe = identity_probe
    real_git = shutil.which("git")
    root = tmp_path / "repo"
    root.mkdir()
    scratch_repository(root)
    assert stamped_dirty(probe, root) == "0", "committed compiled sources were stamped dirty"
    (root / "simbi/module.py").write_text("A = 2\n")
    assert stamped_dirty(probe, root) == "0", "a python-only edit was stamped dirty"
    # a git whose status exits 128 and whose other commands are the real git's
    shim = tmp_path / "shim"
    shim.mkdir()
    (shim / "git").write_text(f'#!/bin/sh\ncase " $* " in *" status "*) exit 128;; esac\nexec {real_git} "$@"\n')
    (shim / "git").chmod(0o755)
    assert stamped_dirty(probe, root, path=f"{shim}{os.pathsep}{os.environ['PATH']}") == "1", "a failed git status was stamped clean"
    (root / "src/crates/kernel/src/module.rs").write_text("pub fn b() {}\n")
    assert stamped_dirty(probe, root) == "1", "an untracked compiled source was stamped clean"


def test_a_missing_backend_names_the_required_extension(monkeypatch):
    from simbi.simulation import runner

    monkeypatch.setattr(runner, "_load_backend", lambda mode: None)
    with pytest.raises(ValueError, match=f"{ph.BACKEND} extension is missing"):
        ph.source_identity()
