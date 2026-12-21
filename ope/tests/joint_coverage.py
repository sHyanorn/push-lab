"""The world of D102: several targets compared with one current policy on the same rounds.

Each user has ``ROUNDS`` rounds and draws whether it is helped, with probability ``HELPED``, and an
effect from a standard normal distribution. The logging policy picks template 0, 1 or 2 with
probability 1/3, and a round gives a visit with probability
expit(-2 + 0.3 [template 0] + 0.6 [template 1] helped + effect), as in ``_paired`` of
``test_estimators.py``. The outcome model predicts ``Q`` for every round and template. The current
policy sends template 0 to everyone. In design I (0) each target sends each user template 1 or 2
with probability 1/2; in design S (1) a shared rule sends template 1 to helped users and 2 to the
others, and each target sends a user the other of the two with probability ``FLIP``; users and
targets draw independently.

Run as ``python ope/tests/joint_coverage.py`` from a clean checkout, it gives D102's coverages:
per cell (design, number of targets, users), 2,000 data sets, each evaluated by one call of
``evaluate`` on the mapping of its targets with 1,000 resamples and its number as the seed. It
writes ``joint_coverage.json`` next to itself, with the commit it ran at, and prints a table.
"""

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from push_lab_ope import estimators as est

ROUNDS = 5
HELPED = 0.3
FLIP = 0.1
Q = 0.15
DESIGNS = ("I", "S")


def _expit(x: est.FloatArray) -> est.FloatArray:
    out: est.FloatArray = 1 / (1 + np.exp(-x))
    return out


def draw(design: int, targets: int, users: int, rng: np.random.Generator) -> dict[str, est.Logged]:
    """One data set: the logged rounds of ``users`` users as seen by each of ``targets`` targets,
    named t0, t1 and so on, each with the current policy."""
    helped = rng.random(users) < HELPED
    effect = rng.normal(0.0, 1.0, users)
    if design == 0:
        sent = rng.integers(1, 3, (targets, users))
    else:
        shared = np.where(helped, 1, 2)
        sent = np.where(rng.random((targets, users)) < FLIP, 3 - shared, shared)
    user = np.repeat(np.arange(users), ROUNDS)
    a = rng.integers(0, 3, len(user))
    visit = _expit(-2 + 0.3 * (a == 0) + 0.6 * (a == 1) * helped[user] + effect[user])
    reward = (rng.random(len(user)) < visit).astype(np.float64)
    q = np.full(len(user), Q)
    current = (a == 0) * 3.0
    return {
        f"t{j}": est.Logged(
            reward, (a == sent[j, user]) * 3.0, q, q, user, current_weight=current, q_current=q
        )
        for j in range(targets)
    }


def differences() -> tuple[float, float]:
    """The true difference of every target from the current policy per round, in designs I and
    S, by Gauss-Hermite quadrature with 80 points over the effect."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    weights = weights / weights.sum()

    def rate(logit: float) -> float:
        return float(_expit(logit + nodes) @ weights)

    current, helped, other = rate(-1.7), rate(-1.4), rate(-2.0)
    design_i = HELPED * (helped + other) / 2 + (1 - HELPED) * other
    design_s = HELPED * ((1 - FLIP) * helped + FLIP * other) + (1 - HELPED) * other
    return design_i - current, design_s - current


DATA_SETS = 2_000
SAMPLES = 1_000
TARGETS = (2, 5, 10)
USERS = (60, 200, 1_000)
OUTPUT = Path(__file__).with_name("joint_coverage.json")
READ = ("IPS", "DR")


def cell(design: int, targets: int, users: int, truth: float) -> dict[str, Any]:
    """The counts of D102 for one cell. A data set in which ``evaluate`` raises an error, or in
    which an end of a joint interval is not a finite number, counts as not covered."""
    covered = dict.fromkeys(("IPS", "DR", "SNIPS"), 0)
    single = dict.fromkeys(READ, 0)
    bonferroni = dict.fromkeys(READ, 0)
    clean = dict.fromkeys(READ, 0)
    not_finite = dict.fromkeys(READ, 0)
    zero_width = dict.fromkeys(READ, 0)
    factors: dict[str, list[float]] = {name: [] for name in READ}
    widths: dict[str, list[float]] = {name: [] for name in READ}
    warned = raised = 0
    for r in range(DATA_SETS):
        rng = np.random.default_rng([102, design, targets, users, r])
        data = {
            name: logged.clusters() for name, logged in draw(design, targets, users, rng).items()
        }
        try:
            out: Any = est.evaluate(data, SAMPLES, r)
        except Exception:
            raised += 1
            continue
        warned += "warning" in out
        found = [t["estimates"] for t in out["targets"].values()]
        for name in covered:
            ends = [
                (e[name]["difference"]["joint_low"], e[name]["difference"]["joint_high"])
                for e in found
            ]
            if name in READ and any(None in pair for pair in ends):
                not_finite[name] += 1
            hit = all(None not in pair and pair[0] <= truth <= pair[1] for pair in ends)
            covered[name] += hit
            if name in READ:
                clean[name] += hit and "warning" not in out
                factor = out["joint_factor"][name]
                if factor is not None:
                    factors[name].append(factor)
        for name in READ:
            single[name] += all(
                e[name]["difference"]["ci_low"] <= truth <= e[name]["difference"]["ci_high"]
                for e in found
            )
        # The resamples of evaluate, drawn again for Bonferroni's intervals and the sides of zero
        # width
        first = next(iter(data.values()))
        assert first.current is not None
        *boots, current = est._resample(
            [c.sums for c in data.values()] + [first.current.sums], SAMPLES, r
        )
        for name in READ:
            column = est.ESTIMATORS.index(name)
            d = np.stack([boot[:, column] - current[:, column] for boot in boots], axis=1)
            low, middle, high = np.percentile(d, [2.5, 50, 97.5], axis=0)
            zero_width[name] += bool(((high == middle) | (low == middle)).any())
            b_low, b_high = np.percentile(d, [2.5 / targets, 100 - 2.5 / targets], axis=0)
            bonferroni[name] += bool(((b_low <= truth) & (truth <= b_high)).all())
            joint = [
                (e[name]["difference"]["joint_low"], e[name]["difference"]["joint_high"])
                for e in found
            ]
            if all(None not in pair for pair in joint):
                width = np.mean([hi - lo for lo, hi in joint])
                widths[name].append(float(np.mean(b_high - b_low) / width))
    free = DATA_SETS - warned - raised
    return {
        "design": DESIGNS[design],
        "targets": targets,
        "users": users,
        "data_sets": DATA_SETS,
        "covered": covered,
        "warned": warned,
        "raised": raised,
        "not_finite": not_finite,
        "warning_free": free,
        "covered_warning_free": clean,
        "single_covered": single,
        "bonferroni_covered": bonferroni,
        "bonferroni_width_ratio": {n: float(np.mean(w)) if w else None for n, w in widths.items()},
        "mean_joint_factor": {n: float(np.mean(f)) if f else None for n, f in factors.items()},
        "zero_width": zero_width,
    }


def main() -> int:
    here = Path(__file__).parent
    changed = subprocess.run(
        ["git", "status", "--porcelain", "--", str(here.parent)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    if changed:
        print(f"uncommitted changes in ope/; commit them first:\n{changed}", file=sys.stderr)
        return 1
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    start = time.time()
    cells = []
    print("design targets users   IPS   DR  warned raised")
    for design, truth in enumerate(differences()):
        for targets in TARGETS:
            for users in USERS:
                found = cell(design, targets, users, truth)
                cells.append(found)
                print(
                    f"{DESIGNS[design]:>6} {targets:>7} {users:>5} {found['covered']['IPS']:>5} "
                    f"{found['covered']['DR']:>4} {found['warned']:>7} {found['raised']:>6}",
                    flush=True,
                )
    met = all(c["covered"][name] >= 1_860 for c in cells for name in READ)
    result = {
        "commit": commit,
        "seconds": round(time.time() - start),
        "true_difference": dict(zip(DESIGNS, differences(), strict=True)),
        "criterion_met": met,
        "cells": cells,
    }
    OUTPUT.write_text(json.dumps(result, indent=1) + "\n", "utf-8")
    print(f"criterion met: {met}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
