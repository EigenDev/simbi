# =============================================================================
# verify_distribution.py
#
# check the source archive, CPU wheel and installed CLI against one checkout.
# run with the interpreter of the isolated wheel environment from the repo root.
# usage:
#  runtime/bin/python -I scripts/verify_distribution.py workspace/release
# =============================================================================
import argparse
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import tomllib
import zipfile

NATIVE = "simbi/libs/cpu_ext" + sysconfig.get_config_var("EXT_SUFFIX")


def check_metadata(data, version, python):
    fields = BytesParser().parsebytes(data)
    actual = (fields["Name"], fields["Version"], fields["Requires-Python"])
    if actual != ("simbi", version, python):
        raise ValueError(f"unexpected package metadata {actual}")


def check_source(path, tracked, version, python):
    prefix = f"simbi-{version}/"
    seen = set()
    members = set()
    with tarfile.open(path, "r:gz") as archive:
        for entry in archive:
            if entry.isdir():
                continue
            name = entry.name.removeprefix(prefix)
            if name == entry.name or name in seen or not entry.isfile():
                raise ValueError(f"unexpected archive member {entry.name}")
            seen.add(name)
            if name == "PKG-INFO":
                check_metadata(archive.extractfile(entry).read(), version, python)
            elif name not in tracked:
                raise ValueError(f"untracked source file {name}")
            # maturin rewrites workspace paths and membership in Cargo manifests.
            elif name == "src/Cargo.toml":
                manifest = tomllib.loads(archive.extractfile(entry).read().decode())
                members.update(manifest["workspace"]["members"])
            elif Path(name).name != "Cargo.toml" and archive.extractfile(entry).read() != Path(name).read_bytes():
                raise ValueError(f"source archive differs at {name}")
    required = {"README.md", "LICENSE", "pyproject.toml", "PKG-INFO", "src/Cargo.toml", "src/Cargo.lock"}
    required.update(name for name in tracked if name.startswith("simbi/"))
    # require the sources of every packaged crate, including device headers.
    if "crates/symbi-py" not in members:
        raise ValueError("missing symbi-py in src/Cargo.toml")
    for member in members:
        required.add(f"src/{member}/Cargo.toml")
        required.update(name for name in tracked if name.startswith(f"src/{member}/src/"))
    if required - seen:
        raise ValueError(f"missing sources {sorted(required - seen)}")


def check_wheel(path, tracked, version, python):
    prefix = f"simbi-{version}.dist-info/"
    expected = {name for name in tracked if name.startswith("simbi/")}
    with zipfile.ZipFile(path) as wheel:
        names = [entry.filename for entry in wheel.infolist() if not entry.is_dir()]
        if len(names) != len(set(names)):
            raise ValueError("duplicate file in wheel")
        check_metadata(wheel.read(prefix + "METADATA"), version, python)
        payload = {name for name in names if not name.startswith(prefix)}
        differences = payload ^ (expected | {NATIVE})
        if differences:
            raise ValueError(f"unexpected wheel contents {sorted(differences)}")
        for name in expected:
            if wheel.read(name) != Path(name).read_bytes():
                raise ValueError(f"wheel differs at {name}")


def check_install(directory, revision, version):
    import h5py
    import numpy as np
    import simbi
    from simbi.libs import cpu_ext

    for module in (simbi, cpu_ext):
        if not Path(module.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
            raise ValueError(f"loaded outside wheel environment: {module.__file__}")
    if cpu_ext.BUILD_SOURCE_ID != revision or cpu_ext.BUILD_GIT_DIRTY:
        raise ValueError("wheel extension differs from the clean checkout")
    executable = Path(sys.executable).with_name("simbi")
    banner = subprocess.check_output([executable, "--version"], cwd=directory, text=True, timeout=30)
    if simbi.__version__ != version or banner.strip() != f"SIMBI version {version}":
        raise ValueError("installed version differs from project metadata")
    example = Path("simbi_configs/examples/srhd/marti_muller.py").resolve()
    command = [executable, "run", example, "--mode", "cpu", "--resolution", "64",
               "--end-time", "0.0001"]
    subprocess.run(command, cwd=directory, timeout=120, check=True)
    final, = directory.rglob("*.final.h5")
    with h5py.File(final) as checkpoint:
        meta = checkpoint["metadata"].attrs
        if meta["build_source_id"] != revision or meta["iteration"] != 1 or meta["time"] != 0.0001:
            raise ValueError("checkpoint source, step or time mismatch")
        fields = checkpoint["level_0/partition_0/hydro/primitives"]
        if any(not np.isfinite(field[()]).all() for field in fields.values()):
            raise ValueError("nonfinite primitives")
        if any(np.min(fields[name][()]) <= 0 for name in ("rho", "pre")):
            raise ValueError("nonpositive density or pressure")


def main():
    parser = argparse.ArgumentParser(description="Audit the CPU release files and installed example.")
    parser.add_argument("directory", type=Path)
    out = parser.parse_args().directory.resolve()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
    version, python = project["version"], project["requires-python"]
    files = ["simbi", "src", "README.md", "LICENSE", "pyproject.toml"]
    tracked = set(subprocess.check_output(["git", "ls-files", *files], text=True).splitlines())
    source, = out.glob("*.tar.gz")
    wheel, = out.glob("*.whl")
    check_source(source, tracked, version, python)
    check_wheel(wheel, tracked, version, python)
    smoke = Path(tempfile.mkdtemp(prefix="smoke-", dir=out))
    check_install(smoke, revision, version)
    acceptance = json.loads((out / "cpu.json").read_text())
    identity = acceptance["candidate"]["identity"]
    if identity["head"] != revision or identity["built"] != revision or identity["backend"] != "cpu":
        raise ValueError("CPU acceptance belongs to another build")
    if subprocess.check_output(["git", "status", "--porcelain"]):
        raise ValueError("the release checkout has uncommitted changes")
    digests = {}
    for path in (source, wheel, Path("src/Cargo.lock"), Path("uv.lock")):
        with path.open("rb") as stream:
            digests[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    summary = dict(revision=revision, version=version, sha256=digests, counts=acceptance["counts"],
                   python=platform.python_version(), system=platform.system(), machine=platform.machine(),
                   rustc=subprocess.check_output(["rustc", "--version"], text=True).strip())
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"Verified SIMBI {version} at {revision}. See {out / 'summary.json'}")


if __name__ == "__main__":
    main()
