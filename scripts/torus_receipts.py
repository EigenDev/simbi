#!/usr/bin/env python3
# =============================================================================
# torus_receipts.py
#
# the conservation receipts of a torus run on the log radial, uniform polar (r, theta) grid of
# simbi_configs/examples/newtonian/spb_torus.py, read from its checkpoints:
# - the totals of mass, angular momentum about the axis and E + rho Phi over the grid, with
#   Phi = -1 / r at each cell's volume-weighted radial centroid (GM = 1; the point mass's compact
#   softening lies inside the inner radius) and the lever arm r sin(theta) at the volume-weighted
#   centroids, the points the kernels evaluate them at
# - the production ledger each checkpoint's metadata carries ("conservation_ledger", the accepted
#   totals as hex words of the f64 bits): outward transport through each wall, the gross mass
#   entering through inward faces, the viscous torque and stress work through the walls and the
#   viscous heating
# - the closure residuals since the initial checkpoint:
#     mass:              dM + outflow
#     angular momentum:  dL + outflow - viscous torque in
#     E + rho Phi:       dE + outflow - viscous work in
# - the mass and the mass-weighted poloidal speed sqrt(v_r^2 + v_theta^2) in the dense torus
#   (rho >= 0.1), the surface (2 rho_0 <= rho < 0.1) and the ambient gas, in units of the
#   keplerian speed at R_0 = 1
#
# inputs: run directories; output: a markdown report on stdout
#
# usage:
#  python scripts/torus_receipts.py data/N44 data/N44_outward --orbits 0.5,1,2,3
#  from torus_receipts import closure_series
# =============================================================================
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spb_torus_analysis import ORBIT, Grid, checkpoints, geometry, read  # noqa: E402,F401

AMBIENT_DENSITY = 1.0e-4
DENSE = 0.1
WALLS = ("r_low", "r_high", "theta_low", "theta_high")


@dataclass(frozen=True)
class Ledger:
    """the accepted receipts: per wall (r low, r high, theta low, theta high) the outward mass,
    angular momentum and energy and the gross mass entering, then the viscous terms and counts"""

    mass: np.ndarray
    angular_momentum: np.ndarray
    energy: np.ndarray
    mass_in: np.ndarray
    viscous_torque_in: float
    viscous_work_in: float
    viscous_heating: float
    viscous_energy_change: float
    stages: int
    viscous_steps: int
    corrected_cell_stages: int = 0
    max_corrected_in_stage: int = 0


def ledger(meta: dict, key: str = "conservation_ledger") -> Ledger | None:
    """the checkpoint's production ledger, None where the run booked none. the key
    "conservation_attempted" gives this process's attempted totals: the accepted stages and the
    wall parts the tiles that finished a rejected stage booked. a tile that asks for the retry
    books its minima and none of its walls, so these totals are a partial diagnostic and their stage count
    follows the partition; the launch summary's `rejections` counts the retries"""
    text = meta.get(key)
    if text is None:
        return None
    if isinstance(text, bytes):
        text = text.decode()
    values = np.array([np.uint64(int(w, 16)) for w in str(text).split()], dtype=np.uint64).view(np.float64)
    # a ledger written before the correction counts holds 39 values
    assert values.size in (39, 41), f"a conservation ledger holds 41 values; {values.size} found"
    walls = values[:24].reshape(6, 4)[:4]
    rest = values[24:]
    counts = (int(rest[15]), int(rest[16])) if values.size == 41 else (0, 0)
    return Ledger(walls[:, 0], walls[:, 1], walls[:, 2], walls[:, 3], float(rest[0]), float(rest[1]), float(rest[2]), float(rest[3]),
                  int(rest[13]), int(rest[14]), *counts)


STAGES_PER_STEP = {"euler": 1, "rk1": 1, "rk2": 2, "rk3": 3}


@dataclass(frozen=True)
class Coverage:
    """what a checkpoint establishes about its receipts. `start` is the root iteration the totals
    start from, zero where they cover the run from its start and None where the file establishes
    none. `basis` says how: "recorded" by the runs that booked them, "stage count" for totals
    without a record whose stage count is that of every step the file took, "no totals" for a
    file that carries none and so starts the coverage where it stands, "unknown" for totals whose
    stage count differs from the stages of the steps their record, or its absence, claims.
    `absent` is the reason of a run that declared it books none"""
    start: int | None
    basis: str
    absent: str | None = None


def coverage(meta: dict) -> Coverage:
    """the rule of `Coverage::of_restart` in the solver: a record marked as verified is taken as
    written; a record without the mark comes from a writer that took totals without a record as
    covering the run from its start, and stands exactly when the totals' stage count is that of
    every step since the iteration it names; totals without a record cover the run from its start
    under the same count"""
    def text(key: str) -> str | None:
        value = meta.get(key)
        return value.decode() if isinstance(value, bytes) else None if value is None else str(value)

    iteration = int(meta["iteration"])
    absent = text("conservation_receipts")
    if absent is not None:
        return Coverage(iteration, "no totals", absent)
    totals = ledger(meta)
    if totals is None:
        return Coverage(iteration, "no totals")
    per_step = STAGES_PER_STEP.get(text("timestepping") or "")

    def counted_from(start: int) -> bool:
        return per_step is not None and start <= iteration and totals.stages == (iteration - start) * per_step

    recorded = text("conservation_receipts_from")
    if recorded is None:
        return Coverage(0, "stage count") if counted_from(0) else Coverage(None, "unknown")
    verified = text("conservation_receipts_verified") == "stage count"
    words = recorded.split()
    if words == ["unknown"]:
        return Coverage(None, "unknown")
    if len(words) == 1:
        start = int(words[0])
        return Coverage(start, "recorded") if verified or counted_from(start) else Coverage(None, "unknown")
    assert words[:3] == ["0", "counted", "at"] and len(words) == 4, f"the receipts' coverage reads {recorded!r}"
    return Coverage(0, "stage count") if verified or counted_from(0) else Coverage(None, "unknown")


def corrections(meta: dict) -> dict[tuple[int, int], int]:
    """the accepted first-order correction count per cell (i radial, j polar), from the checkpoint"""
    text = meta.get("conservation_corrections", "")
    if isinstance(text, bytes):
        text = text.decode()
    out = {}
    for entry in str(text).split():
        i, j, _, n = (int(x) for x in entry.split(","))
        out[(i, j)] = n
    return out


def totals(fields: dict[str, np.ndarray], grid: Grid) -> tuple[float, float, float]:
    """mass, angular momentum about the axis and E + rho Phi over the grid"""
    radius = grid.r[None, :]
    lever = radius * np.sin(grid.theta_centroid)[:, None]
    mass = float((fields["den"] * grid.volume).sum())
    angular = float((fields["m3"] * lever * grid.volume).sum())
    energy = float(((fields["nrg"] - fields["den"] / radius) * grid.volume).sum())
    return mass, angular, energy


def regions(fields: dict[str, np.ndarray], grid: Grid) -> dict[str, tuple[float, float]]:
    """mass and mass-weighted poloidal speed of the dense torus, the surface and the ambient gas"""
    rho = fields["den"]
    speed = np.hypot(fields["m1"], fields["m2"]) / rho
    mass = rho * grid.volume
    out = {}
    for name, keep in (("dense", rho >= DENSE), ("surface", (rho >= 2.0 * AMBIENT_DENSITY) & (rho < DENSE)), ("ambient", rho < 2.0 * AMBIENT_DENSITY)):
        m = float(mass[keep].sum())
        out[name] = (m, float((mass[keep] * speed[keep]).sum() / m) if m > 0.0 else 0.0)
    return out


@dataclass(frozen=True)
class Row:
    time: float
    totals: tuple[float, float, float]
    ledger: Ledger | None
    regions: dict[str, tuple[float, float]]
    max_density: float


def closure_series(run: Path) -> tuple[Grid, list[Row]]:
    """every checkpoint's totals, ledger and region measures"""
    found = checkpoints(run)
    assert found, f"{run}: no checkpoint"
    _, first, _ = read(found[0][1])
    nj, ni = first["den"].shape
    inner, outer = geometry(found[0][1])
    grid = Grid(ni, nj, inner, outer)
    rows = []
    for t, path in found:
        _, fields, meta = read(path)
        # the closure differences the totals since the initial state, so the receipts cover the run
        # from its start or the series says which checkpoint's do otherwise
        covered = coverage(meta)
        assert covered.absent is None, f"{path.name}: the run booked no receipts ({covered.absent})"
        assert covered.start is not None, f"{path.name}: the receipts cover unknown steps; its {ledger(meta).stages} stages at root iteration {int(meta['iteration'])} are the stages of no set of steps the file establishes"
        assert covered.start == 0, f"{path.name}: the receipts start at root iteration {covered.start}; they close against the state at that iteration"
        rows.append(Row(t, totals(fields, grid), ledger(meta), regions(fields, grid), float(fields["den"].max())))
    assert rows[0].time == 0.0, f"{run}: the first checkpoint is at t = {rows[0].time}; closure needs the initial state"
    return grid, rows


def residuals(first: Row, row: Row) -> tuple[float, float, float]:
    """the closure residuals of mass, angular momentum and E + rho Phi since `first`"""
    assert row.ledger is not None, f"t = {row.time}: the checkpoint carries no conservation ledger"
    l = row.ledger
    # a ledger with no stages booked nothing (a store without host access books no receipts), so
    # its residuals would be the raw changes
    assert row.time == first.time or l.stages > 0, f"t = {row.time}: the ledger booked no stage"
    dm, dl, de = (row.totals[k] - first.totals[k] for k in range(3))
    return dm + l.mass.sum(), dl + l.angular_momentum.sum() - l.viscous_torque_in, de + l.energy.sum() - l.viscous_work_in


def nearest(rows: list[Row], time: float) -> Row:
    return min(rows, key=lambda r: abs(r.time - time))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--orbits", default="0.5,1,2,3", help="sample times in orbits at R_0")
    args = parser.parse_args()
    samples = [float(x) * ORBIT for x in args.orbits.split(",")]
    for run in args.runs:
        grid, rows = closure_series(run)
        first = rows[0]
        print(f"## {run}\n")
        print(f"grid {grid.r.size} x {grid.theta.size}; last checkpoint t = {rows[-1].time:.4f} ({rows[-1].time / ORBIT:.4f} orbits); "
              f"initial M = {first.totals[0]:.6e}, L = {first.totals[1]:.6e}, E + rho Phi = {first.totals[2]:.6e}\n")
        print("| orbit | stages | dM + out (/ M0) | dL + out - torque (/ L0) | dE + out - work (/ abs E0) | viscous heating | mass out r_in | mass out r_out | mass in r_out | L out r_in | L out r_out | E out r_in | E out r_out |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for time in samples:
            row = nearest(rows, time)
            if abs(row.time - time) > 0.02 * ORBIT:
                print(f"| {time / ORBIT:.3f} | not reached | | | | | | | | | | | |")
                continue
            rm, rl, re = residuals(first, row)
            l = row.ledger
            print(f"| {row.time / ORBIT:.3f} | {l.stages} | {rm / first.totals[0]:+.2e} | {rl / first.totals[1]:+.2e} | {re / abs(first.totals[2]):+.2e} | {l.viscous_heating:.3e} | "
                  f"{l.mass[0]:+.3e} | {l.mass[1]:+.3e} | {l.mass_in[1]:.3e} | {l.angular_momentum[0]:+.3e} | {l.angular_momentum[1]:+.3e} | {l.energy[0]:+.3e} | {l.energy[1]:+.3e} |")
        print("\n| orbit | max rho | M dense | <v_pol> dense | M surface | <v_pol> surface | M ambient | <v_pol> ambient |\n|---|---|---|---|---|---|---|---|")
        for time in [0.0, *samples]:
            row = nearest(rows, time)
            if abs(row.time - time) > 0.02 * ORBIT:
                continue
            g = row.regions
            print(f"| {row.time / ORBIT:.3f} | {row.max_density:.4f} | {g['dense'][0]:.4e} | {g['dense'][1]:.3e} | {g['surface'][0]:.4e} | {g['surface'][1]:.3e} | "
                  f"{g['ambient'][0]:.4e} | {g['ambient'][1]:.3e} |")
        last = rows[-1]
        if last.ledger is not None and last.ledger.corrected_cell_stages:
            cells = grid.r.size * grid.theta.size
            meta = read(sorted(p for p in run.glob("*.chkpt.*.h5") if "crashed" not in p.name)[-1])[2]
            where = corrections(meta)
            i = np.array([k[0] for k in where]); j = np.array([k[1] for k in where]); n = np.array(list(where.values()))
            print(f"corrections: {last.ledger.corrected_cell_stages} cell-stages of {cells * last.ledger.stages} eligible "
                  f"({last.ledger.corrected_cell_stages / (cells * last.ledger.stages):.3e}); largest in one stage "
                  f"{last.ledger.max_corrected_in_stage} cells ({last.ledger.max_corrected_in_stage / cells:.3e} of the grid); "
                  f"{len(where)} distinct cells, r {grid.r[i.min()]:.3f}-{grid.r[i.max()]:.3f}, theta {np.degrees(grid.theta[j.min()]):.1f}-"
                  f"{np.degrees(grid.theta[j.max()]):.1f} deg; the 5 most corrected (r, theta deg, count): "
                  + ", ".join(f"({grid.r[a]:.3f}, {np.degrees(grid.theta[b]):.1f}, {c})" for (a, b), c in sorted(where.items(), key=lambda kv: -kv[1])[:5]))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
