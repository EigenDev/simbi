# =============================================================================
# test_legend_labels.py
#
# plot a one-dimensional checkpoint through the CLI and inspect the legend.
# usage:
#  python -m pytest simbi/viz/tests/test_legend_labels.py
# =============================================================================
from argparse import ArgumentParser
from shutil import copyfile

import matplotlib.pyplot as plt
import pytest
import numpy as np

from simbi.cli.commands.plot import execute
from simbi.simulation.problem import ConfigError
from simbi.viz.cli import setup_parser
from simbi.viz.tests.test_isothermal import checkpoint


@pytest.fixture
def plot(tmp_path):
    checkpoint(tmp_path, ndim=1)
    parser = ArgumentParser()
    setup_parser(parser)

    def draw(*options, extra_files=()):
        args = parser.parse_args(
            [str(tmp_path / "isothermal.h5"), *extra_files, "--no-show", *options]
        )
        execute(args)
        return plt.gca()

    return draw


def test_custom_labels_follow_plotted_field_order(plot):
    names = ["Mass density", r"$v_x$"]
    ax = plot("--fields", "rho", "v1", "--legend-labels", *names)
    assert [text.get_text() for text in ax.get_legend().get_texts()] == names
    assert len(ax.lines) == len(names)


def test_single_series_can_have_a_legend(plot):
    default = plot()
    assert default.get_legend() is None
    ax = plot("--legend-labels", "Reference run")
    assert [text.get_text() for text in ax.get_legend().get_texts()] == ["Reference run"]
    assert ax.get_ylabel() == default.get_ylabel() != ""


@pytest.mark.parametrize("names", [["One"], ["One", "Two", "Three"]])
def test_label_count_must_match_legend_entries(plot, names):
    with pytest.raises(ConfigError, match=rf"--legend-labels expected 2 .*got {len(names)}"):
        plot("--fields", "rho", "v1", "--legend-labels", *names)


def test_overlay_labels_follow_file_then_field_order(plot, tmp_path):
    second = copyfile(tmp_path / "isothermal.h5", tmp_path / "second.h5")
    names = ["Density A", "Velocity A", "Density B", "Velocity B"]
    ax = plot(
        "--overlay", "--fields", "rho", "v1", "--legend-labels", *names,
        extra_files=[str(second)],
    )
    assert ax.get_ylabel() == ""
    handles, original = ax.get_legend_handles_labels()
    assert original == [
        r"$\rho$ (isothermal)", "$v_1$ (isothermal)", r"$\rho$ (second)", "$v_1$ (second)"
    ]
    legend = ax.get_legend()
    assert [text.get_text() for text in legend.get_texts()] == names
    assert [line.get_color() for line in legend.get_lines()] == [
        line.get_color() for line in handles
    ]


def test_animation_checks_label_count_on_first_frame(plot, tmp_path):
    second = copyfile(tmp_path / "isothermal.h5", tmp_path / "second.h5")
    with pytest.raises(ConfigError, match="--legend-labels expected 1 .*got 2"):
        plot("--animate", "--legend-labels", "One", "Two", extra_files=[str(second)])


@pytest.mark.parametrize("filename", ["isothermal.h5", "second.h5"])
def test_overlay_y_axis_names_the_shared_field(plot, tmp_path, filename):
    run = tmp_path / "another_run"
    run.mkdir()
    second = copyfile(tmp_path / "isothermal.h5", run / filename)
    options = ["--overlay", "--legend-labels", "PLM", "First Order"]
    ax = plot(*options, extra_files=[str(second)])
    assert ax.get_ylabel() == r"$\rho$"
    assert [text.get_text() for text in ax.get_legend().get_texts()] == ["PLM", "First Order"]

    ax = plot(*options, "--ylabel", "Density", extra_files=[str(second)])
    assert ax.get_ylabel() == "Density"


def test_overlay_defaults_distinguish_runs_and_keep_step_style(plot, tmp_path):
    run = tmp_path / "another_run"
    run.mkdir()
    second = copyfile(tmp_path / "isothermal.h5", run / "isothermal.h5")
    ax = plot("--overlay", "--props", "line.drawstyle=steps", extra_files=[str(second)])
    assert [text.get_text() for text in ax.get_legend().get_texts()] == [
        r"$\rho$ (" + tmp_path.name + "/isothermal)",
        r"$\rho$ (another_run/isothermal)",
    ]
    assert [patch.get_linestyle() for patch in ax.patches] == ["-", "--"]

    ax = plot("--overlay", "--linestyles", "dotted", "solid", extra_files=[str(second)])
    assert [line.get_linestyle() for line in ax.lines] == [":", "-"]


def test_plain_plot_rejects_multiple_checkpoints(plot, tmp_path):
    second = copyfile(tmp_path / "isothermal.h5", tmp_path / "second.h5")
    with pytest.raises(ConfigError, match="multiple checkpoints require --overlay or --animate"):
        plot(extra_files=[str(second)])


@pytest.mark.parametrize(("norm", "annotation", "peak"), [("max", "own max", 1), ("2", "2", 3)])
def test_line_label_reports_the_applied_divisor(plot, norm, annotation, peak):
    ax = plot("--norm", norm)
    assert ax.get_ylabel() == rf"$\rho$ (divided by {annotation})"
    assert np.max(ax.lines[0].get_ydata()) == pytest.approx(peak)


@pytest.mark.parametrize("norm", ["0", "inf", "nan"])
def test_normalization_rejects_invalid_divisors(plot, norm):
    with pytest.raises(ConfigError, match="requires a finite, nonzero divisor"):
        plot("--norm", norm)
