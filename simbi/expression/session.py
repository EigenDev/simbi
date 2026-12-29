# =============================================================================
# session.py
#
# evaluate the same admitted sources used by a simulation at one named cell.
# snapshots retain the source payloads, parameters and measured rates.
#
# usage:
#   session = SourceSession(force([2.0], dim=1))
#   sample = session.inspect(rho=4.0, vel_0=-0.5)
#   sample.verify(mom=[8.0], nrg=[-4.0])
# =============================================================================

import json
import math
from copy import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from simbi.simulation.problem import SimbiProblem


@dataclass(frozen=True, slots=True)
class SourceKernel:
    """one additive target, in the CPU evaluator's input order."""

    inputs: tuple[str, ...]
    components: int
    nodes: int
    backend: str


def _check_names(label: str, expected, actual) -> None:
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing or extra:
        raise ValueError(f"{label} missing {missing}, unexpected {extra}")


@dataclass(frozen=True, slots=True, init=False)
class SourceSession:
    """retain the CPU source kernels for point samples of a flat gas.

    pass the dictionaries returned by force, cooling, inject or another
    source constructor. parameters follow declaration order across sources.
    the sample is the additive rate before time integration or transport.

    >>> from simbi.expression import ExprGraph, force, parameter
    >>> plan = SourceSession(force([parameter(0, ExprGraph())], dim=1, params=[2.0]))
    >>> plan.inspect(rho=4.0, vel_0=-0.5).verify(mom=[8.0], nrg=[-4.0])
    True
    >>> plan.bind(3.0).inspect(rho=4.0, vel_0=-0.5).rates
    {'mom': (12.0,), 'nrg': (-6.0,)}
    """

    regime: str
    gamma: float
    reads: tuple[str, ...]
    parameters: tuple[float, ...]
    build: str
    _payloads: tuple[str, ...] = field(repr=False)
    _plan: Any = field(repr=False, compare=False)

    def __init__(self, *sources: dict, regime: str = "newtonian", gamma: float = 1.4):
        from simbi.libs import cpu_ext

        if not hasattr(cpu_ext, "_SourcePlan"):
            raise RuntimeError("rebuild the SIMBI extension to use SourceSession")
        payloads = tuple(json.dumps(src, allow_nan=False) for src in sources)
        plan = cpu_ext._SourcePlan(payloads, regime, gamma)
        object.__setattr__(self, "regime", regime)
        object.__setattr__(self, "gamma", float(gamma))
        object.__setattr__(self, "reads", tuple(plan.reads))
        object.__setattr__(self, "parameters", tuple(plan.parameters))
        object.__setattr__(self, "build", cpu_ext.BUILD_SOURCE_ID)
        object.__setattr__(self, "_payloads", payloads)
        object.__setattr__(self, "_plan", plan)

    @classmethod
    def from_problem(cls, problem: "SimbiProblem") -> "SourceSession":
        """inspect an ideal gas problem's configured rates before grid construction."""
        if problem.spacetime != "minkowski" or problem.coord_system != "cartesian":
            raise ValueError(
                "source inspection requires Cartesian coordinates in Minkowski space"
            )
        if (
            problem.eos != "ideal"
            or problem.adiabatic_index is None
            or problem.isothermal
        ):
            raise ValueError(
                "source inspection from a problem requires a gamma-law gas"
            )
        return cls(
            *problem.source_expressions,
            regime=problem.regime.value,
            gamma=problem.adiabatic_index,
        )

    def bind(self, *parameters: float) -> "SourceSession":
        """return an independent parameter binding using the same compiled code."""
        values = tuple(map(float, parameters))
        if len(values) != len(self.parameters) or not all(map(math.isfinite, values)):
            raise ValueError(f"expected {len(self.parameters)} finite parameters")
        bound = copy(self)
        object.__setattr__(bound, "parameters", values)
        return bound

    def shares_plan(self, other: "SourceSession") -> bool:
        return self._plan is other._plan

    @property
    def sources(self) -> list[dict]:
        """fresh configuration dictionaries with the bound values in local slots."""
        sources = [json.loads(text) for text in self._payloads]
        values = iter(self.parameters)
        for src in sources:
            if "params" in src:
                src["params"] = [next(values) for _ in src["params"]]
        return sources

    def explain(self) -> dict[str, SourceKernel]:
        """describe each materialized field and its selected CPU evaluation path."""
        return {
            name: SourceKernel(tuple(inputs), width, nodes, backend)
            for name, inputs, width, nodes, backend in self._plan.explain()
        }

    def cuda_source(self, target: str) -> str:
        """render the same field program as CUDA source for inspection."""
        return self._plan.cuda_source(self._payloads, self.regime, self.gamma, target)

    def inspect(self, **cell: float) -> "SourceSnapshot":
        """sample a cell providing exactly the names in reads."""
        _check_names("cell", self.reads, cell)
        inputs = tuple(float(cell[name]) for name in self.reads)
        result = self._plan.evaluate(inputs, self.parameters)
        return SourceSnapshot(
            self,
            inputs,
            tuple(
                (name, tuple(rates), tuple(reference))
                for name, rates, reference in result
            ),
        )


@dataclass(frozen=True, slots=True)
class SourceSnapshot:
    """one immutable cell evaluation together with the interpreter reference."""

    session: SourceSession
    values: tuple[float, ...]
    _outputs: tuple[tuple[str, tuple[float, ...], tuple[float, ...]], ...] = field(
        repr=False
    )

    @property
    def cell(self) -> dict[str, float]:
        return dict(zip(self.session.reads, self.values, strict=True))

    @property
    def rates(self) -> dict[str, tuple[float, ...]]:
        return {name: rate for name, rate, _ in self._outputs}

    def verify(
        self, *, rtol: float = 0.0, atol: float = 0.0, **expected: Sequence[float]
    ) -> bool:
        """require every component to agree with the interpreter and supplied rates."""
        if not all(math.isfinite(tol) and tol >= 0 for tol in (rtol, atol)):
            raise ValueError("tolerances must be finite and nonnegative")
        _check_names("targets", self.rates, expected)
        for name, rates, reference in self._outputs:
            if len(expected[name]) != len(rates):
                raise ValueError(f"{name} needs {len(rates)} components")
            for ii, value in enumerate(rates):
                for label, target in (
                    ("interpreter", reference[ii]),
                    ("expected", expected[name][ii]),
                ):
                    if not math.isclose(value, target, rel_tol=rtol, abs_tol=atol):
                        raise ValueError(f"{name}[{ii}] gave {value}, {label} {target}")
        return True

    def to_json(self) -> str:
        """save the portable source definitions and the observed sample."""
        return json.dumps(
            dict(
                format="simbi.source.sample.v1",
                build=self.session.build,
                sources=self.session.sources,
                regime=self.session.regime,
                gamma=self.session.gamma,
                cell=self.cell,
                rates=self.rates,
            ),
            allow_nan=False,
            sort_keys=True,
        )

    @classmethod
    def from_json(
        cls, text: str, *, rtol: float = 0.0, atol: float = 0.0
    ) -> "SourceSnapshot":
        """compile in this process, repeat the sample and check every saved rate."""
        data = json.loads(text)
        if data.get("format") != "simbi.source.sample.v1":
            raise ValueError("unsupported source snapshot format")
        session = SourceSession(
            *data["sources"], regime=data["regime"], gamma=data["gamma"]
        )
        sample = session.inspect(**data["cell"])
        sample.verify(rtol=rtol, atol=atol, **data["rates"])
        return sample
