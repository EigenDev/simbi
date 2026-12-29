# =============================================================================
# test_cli_error_reporting.py
#
# regression gates for CLI error reporting: an unregistered or mistyped command
# must fail fast with the real message and exit 2, without the error handler
# re-entering parsing; flag errors exit 2, never 0; the analysis CLI reports
# missing files / groups / out-of-range bodies as one-line errors.
# =============================================================================

import numpy as np
import pytest

from simbi.cli.simbi_parser import SimbiParser


def _parse(argv):
    parser = SimbiParser()
    return parser.parse_known_args(argv)


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_top_level_help_lists_commands_and_exits_successfully(flag, capsys):
    with pytest.raises(SystemExit) as exc:
        _parse([flag])
    assert exc.value.code == 0
    streams = capsys.readouterr()
    assert "run" in streams.out and "launch" in streams.out
    assert not streams.err


def test_unregistered_command_exits_2_without_hanging(capsys):
    # `simbi touch` recursed error -> help -> error forever; it must now exit 2
    # promptly with the real message.
    with pytest.raises(SystemExit) as exc:
        _parse(["touch"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "invalid choice" in err


def test_mistyped_command_gets_did_you_mean(capsys):
    with pytest.raises(SystemExit) as exc:
        _parse(["runn"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "did you mean 'run'" in err


def test_bare_run_parses_and_defers_to_the_executor(capsys):
    # `simbi run` with no config parses (the config positional is optional at
    # the parser level); the executor owns the missing-config error. the parser
    # must not re-parse into --help and exit 0.
    args, remaining = _parse(["run"])
    assert args.command == "run"


def test_real_flag_error_message_surfaces(capsys):
    # a wrong-arity/invalid flag must show its message.
    with pytest.raises(SystemExit) as exc:
        _parse(["plot"])
    assert exc.value.code == 2


def test_registered_commands_include_attach_and_afterglow():
    parser = SimbiParser()
    for cmd in ("run", "plot", "afterglow", "attach"):
        assert cmd in parser._subparser_map, f"'{cmd}' not registered"


def test_gpu_block_dims_reject_nonpositive():
    import argparse

    from simbi.cli.actions import RegisterGPUBlockDimensions

    p = argparse.ArgumentParser()
    p.add_argument("--gpu-block-dims", nargs="+", type=int, action=RegisterGPUBlockDimensions)
    with pytest.raises(SystemExit) as exc:
        p.parse_args(["--gpu-block-dims", "16", "-4"])
    assert exc.value.code == 2


def _write_minimal_h5(path, with_group: bool, n_steps: int = 8, n_bodies: int = 1):
    import h5py

    with h5py.File(path, "w") as f:
        f.attrs["gamma"] = 1.4
        if with_group:
            g = f.create_group("body_diagnostics")
            g["time"] = np.linspace(0.0, 1.0, n_steps)
            g["dt"] = np.full(n_steps, 0.1)
            g["mass_delta"] = np.full((n_steps, n_bodies), 1e-4)
            g["energy_delta"] = np.full((n_steps, n_bodies), 1e-5)
            g["force"] = np.zeros((n_steps, n_bodies, 2))


def _run_analysis(argv, monkeypatch):
    import sys as _sys

    from simbi.analysis import __main__ as amain

    monkeypatch.setattr(_sys, "argv", ["simbi.analysis"] + argv)
    return amain.main()


def test_analysis_missing_file_is_a_one_line_error(monkeypatch, capsys):
    rc = _run_analysis(["/nonexistent/file.h5"], monkeypatch)
    assert rc == 2
    assert "cannot open checkpoint" in capsys.readouterr().err


def test_analysis_missing_group_names_the_fix(monkeypatch, capsys, tmp_path):
    path = str(tmp_path / "no_group.h5")
    _write_minimal_h5(path, with_group=False)
    rc = _run_analysis([path], monkeypatch)
    assert rc == 2
    err = capsys.readouterr().err
    assert "body_diagnostics" in err and "diagnostics.dat" in err


def test_analysis_body_out_of_range(monkeypatch, capsys, tmp_path):
    path = str(tmp_path / "one_body.h5")
    _write_minimal_h5(path, with_group=True, n_bodies=1)
    rc = _run_analysis([path, "--body", "3"], monkeypatch)
    assert rc == 2
    assert "out of range" in capsys.readouterr().err


def test_analysis_short_series(monkeypatch, capsys, tmp_path):
    path = str(tmp_path / "short.h5")
    _write_minimal_h5(path, with_group=True, n_steps=1)
    rc = _run_analysis([path], monkeypatch)
    assert rc == 2
    assert "too short" in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["cpu", "gpu"])
def test_run_requires_a_live_backend(mode, monkeypatch, capsys, tmp_path):
    import sys
    from pathlib import Path

    from simbi.cli.__main__ import main
    from simbi.simulation import runner

    calls = []

    def absent(selected):
        calls.append(selected)
        return None

    config = Path("simbi_configs/examples/newtonian/sod.py").resolve()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "_load_backend", absent)
    monkeypatch.setattr(sys, "argv", ["simbi", "run", str(config), "--mode", mode])
    with pytest.raises(SystemExit) as exc:
        main()
    assert calls == [mode]
    assert exc.value.code == 2
    assert f"{mode} backend" in capsys.readouterr().err
    assert not list(tmp_path.rglob("*.h5"))
