# =============================================================================
# test_verify_distribution.py
#
# exercise the public artifact checks with small source and wheel archives.
# usage:
#  python -m pytest tests/test_verify_distribution.py
# =============================================================================
import io
from pathlib import Path
import tarfile
import zipfile

import pytest

from scripts import verify_distribution as dist


VERSION = "0.10.0.dev0"
PREFIX = f"simbi-{VERSION}"
META = f"{PREFIX}.dist-info/METADATA"
METADATA = f"Name: simbi\nVersion: {VERSION}\nRequires-Python: >=3.13\n".encode()


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    files = {name: b"tracked" for name in (
        "LICENSE", "README.md", "pyproject.toml", "src/Cargo.lock", "src/Cargo.toml",
        "src/crates/symbi-py/Cargo.toml", "src/crates/symbi-py/src/lib.rs", "simbi/__init__.py",
    )}
    files["src/Cargo.toml"] = b'[workspace]\nmembers = ["crates/symbi-py"]\n'
    for name, value in files.items():
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
    return files


def test_source_inputs_and_only_public_files(files):
    def verify(members):
        path = Path(f"{PREFIX}.tar.gz")
        with tarfile.open(path, "w:gz") as archive:
            for name, value in members.items():
                entry = tarfile.TarInfo(f"{PREFIX}/{name}")
                entry.size = len(value)
                archive.addfile(entry, io.BytesIO(value))
        dist.check_source(path, set(files), VERSION, ">=3.13")

    valid = {**files, "PKG-INFO": METADATA}
    verify(valid)
    with pytest.raises(ValueError, match="private.py"):
        verify({**valid, "simbi/private.py": b"extra"})
    with pytest.raises(ValueError, match="Cargo.lock"):
        verify({name: data for name, data in valid.items() if name != "src/Cargo.lock"})
    with pytest.raises(ValueError, match="lib.rs"):
        verify({**valid, "src/crates/symbi-py/src/lib.rs": b"older"})
    with pytest.raises(ValueError, match="Cargo.toml"):
        verify({name: data for name, data in valid.items() if name != "src/crates/symbi-py/Cargo.toml"})


def test_wheel_matches_the_sources_and_one_cpu_extension(files):
    def verify(members):
        path = Path(f"{PREFIX}-cp313-cp313-test.whl")
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in members.items():
                archive.writestr(name, data)
        dist.check_wheel(path, set(files), VERSION, ">=3.13")

    valid = {META: METADATA, "simbi/__init__.py": b"tracked", dist.NATIVE: b"cpu"}
    verify(valid)
    with pytest.raises(ValueError, match="gpu_ext"):
        verify({**valid, "simbi/libs/gpu_ext.so": b"gpu"})
    with pytest.raises(ValueError, match="__init__.py"):
        verify({**valid, "simbi/__init__.py": b"older"})
    with pytest.raises(ValueError, match="metadata"):
        verify({**valid, META: METADATA.replace(b"dev0", b"dev1")})
    with pytest.raises(ValueError, match="cpu_ext"):
        verify({key: data for key, data in valid.items() if key != dist.NATIVE})
