# =============================================================================
# test_build_identity.py
#
# the build-identity verdict every simulation session applies before its first test
# (parity_harness.stale_binary), on a scratch git repository laid out as this one:
# - a build of the head with the compiled sources unchanged is current, and stays current after
#   a python-only edit, committed or not
# - an edit to the compiled sources (a crate source or a cargo manifest), committed or not,
#   makes it stale and names the changed file
# - a build from uncommitted compiled sources, or from a commit the repository lacks, is stale
#
# run: pytest simbi/simulation/tests/test_build_identity.py
# =============================================================================
import subprocess
from pathlib import Path

from simbi.simulation.tests import parity_harness as ph


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout.strip()


def scratch_repository(root: Path) -> str:
    """a repository holding a crate source, the cargo manifests and a python module; its head"""
    git(root, "init", "-q")
    git(root, "config", "user.email", "test@example.invalid")
    git(root, "config", "user.name", "test")
    for path, text in (("src/crates/kernel/src/lib.rs", "pub fn a() {}\n"), ("src/Cargo.toml", "[workspace]\n"),
                       ("src/Cargo.lock", "# lock\n"), ("simbi/module.py", "A = 1\n")):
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
