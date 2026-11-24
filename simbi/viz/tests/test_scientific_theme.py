# =============================================================================
# test_scientific_theme.py
#
# render scientific figures and inspect titles, type sizes, and exported glyphs.
# usage:
#  python -m pytest simbi/viz/tests/test_scientific_theme.py
# =============================================================================
from argparse import ArgumentParser
from io import BytesIO
from types import SimpleNamespace
from xml.etree import ElementTree

import matplotlib as mpl
import pytest
import matplotlib.pyplot as plt
from matplotlib.text import Text

from simbi.viz import api
from simbi.viz.cli import setup_parser
from simbi.viz.pipeline.conversion import config_from_args
from simbi.viz.tests.test_isothermal import checkpoint


@pytest.fixture(autouse=True)
def isolated_rc():
    with mpl.rc_context():
        yield


@pytest.fixture
def scientific_plot(tmp_path):
    checkpoint(tmp_path, ndim=1)
    path = str(tmp_path / "isothermal.h5")
    parser = ArgumentParser()
    setup_parser(parser)

    def draw(*options):
        args = parser.parse_args([
            path, "--theme", "scientific", "--fields", "rho", "v1",
            "--setup", "Shock", *options,
        ])
        return api.plot(config_from_args(args), path, args.fields, show=False)

    return draw


@pytest.mark.parametrize("options, title", [
    ([], "Shock, $t = 0$"),
    (["--time-units", "s"], "Shock, $t = 0$ s"),
    (["--print"], "Shock"),
])
def test_scientific_title(scientific_plot, options, title):
    figure = scientific_plot(*options)
    assert figure.axes["main"].get_title() == title


def svg_fonts(fig):
    svg = BytesIO()
    with mpl.rc_context({"svg.fonttype": "path"}):
        fig.savefig(svg, format="svg")
    return {
        path.attrib["id"].rsplit("-", 1)[0]
        for path in ElementTree.fromstring(svg.getvalue()).findall(".//{*}defs/{*}path")
        if "-" in path.get("id", "")
    }


def test_exported_scientific_fonts(scientific_plot):
    title = r"Shock, $\mathcal M = 100$"
    with mpl.rc_context({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "text.usetex": True,
    }):
        reference, ax = plt.subplots()
        ax.set_title(title + ", $t = 0$")
        ax.set_xlabel("$x$")
        ax.plot([1, 2], label=r"$\rho$")
        ax.plot([2, 1], label=r"$v_1$")
        ax.legend()
        expected_fonts = svg_fonts(reference)

    figure = scientific_plot("--setup", title, "--props", "theme.line_width=2")
    assert mpl.rcParams["font.family"] == ["serif"]
    assert mpl.rcParams["font.serif"] == ["Times New Roman"]
    assert not any(key.startswith("mathtext.") for key in figure.theme_rc)
    assert figure.axes["main"].get_legend() is not None
    figure.fig.canvas.draw()
    for artist in figure.fig.findobj(Text):
        if artist.get_visible() and artist.get_text():
            assert artist.get_fontfamily() == ["serif"]
            assert artist.get_fontsize() == mpl.rcParamsDefault["font.size"]
            assert artist.get_usetex()
    assert svg_fonts(figure.fig) == expected_fonts


def test_scientific_title_tracks_scaled_animation_time(scientific_plot):
    figure = scientific_plot("--time-scale", "2", "--time-units", "s")
    ax = figure.axes["main"]
    with figure.styled():
        figure._format_between_frames(ax, [], SimpleNamespace(time=6.5))
    assert ax.get_title() == "Shock, $t = 3.25$ s"


def test_scientific_colorbar_and_polar_title(tmp_path):
    checkpoint(tmp_path, ndim=2)
    path = str(tmp_path / "isothermal.h5")
    parser = ArgumentParser()
    setup_parser(parser)
    args = parser.parse_args([path, "--theme", "scientific"])
    config = config_from_args(args)
    figure = api.plot(config, path, show=False)
    assert len(figure.fig.axes) == 2
    colorbar = figure.fig.axes[1]
    figure.fig.canvas.draw()
    texts = [text for text in colorbar.findobj(Text) if text.get_visible() and text.get_text()]
    assert texts
    for text in texts:
        assert text.get_fontfamily() == ["serif"]
        assert text.get_fontsize() == 10

    polar = api.prepare_figure(config, projection="polar")
    with polar.styled():
        polar._format_between_frames(polar.axes["main"], [], SimpleNamespace(time=5))
    assert polar.fig.get_suptitle() == "Simulation, $t = 5$"
    title, = [text for text in polar.fig.texts if text.get_text() == polar.fig.get_suptitle()]
    assert title.get_fontfamily() == ["serif"]
    assert title.get_fontsize() == 10
