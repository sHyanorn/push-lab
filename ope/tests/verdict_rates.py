"""The runs of D103: which verdicts the rule that rests on IPS, SNIPS and DR gives, beside those of
D099's rule, and whether D103's check is met.

``python ope/tests/verdict_rates.py`` draws simulated push logs of ``ROUNDS`` rounds per user. A
user belongs to segment 0, 1 or 2 and has an effect drawn from a standard normal distribution; the
logging policy picks template 0, 1 or 2 with the probabilities ``LOGGING``, and a push is opened
with probability expit(``BASE`` of the segment + ``GAIN`` if the template is ``BEST`` for the
segment + effect). The target sends each segment its best template and the current policy template
0 to everyone. In the equal world template 0 has ``GAIN`` in every segment too, so the two policies
have the same value. The parts, each with its seeds in ``draw``:

1. the target better, 200 logs for each of ``SIZES``; the same logs of 2,000 and 20,000 users with
   the reward written as 1 - r are reported and not read
2. the equal world, 1,000 logs for each of ``SIZES``
3. the propensities written wrong, ``mean_weight_rates.nominal_logs``, 200 logs; the same logs with
   the propensities right are reported and not read
4. ``current_prob`` or ``target_prob`` written as 1 in every row, 200 logs of part 1's world
5. reported and not read: the share of 1,000 logs of 1,000 users in which each interval contains
   the true value of the target and the true difference

The outcome models are fitted on the users of the other fold: ``additive``, a logistic regression
on segment and template without their interaction; ``constant``, the opening rate; ``cells``, the
opening rate per segment and template; ``none`` leaves the model's columns out. For each cell the
script prints the counts of the four verdicts under the present rule of the package and under
D099's, then what D103's criterion asks of the cell and whether it holds. It takes about 15 minutes
on 4 cores.
"""

import os
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any

import numpy as np

import mean_weight_rates
from push_lab_ope import estimators as est

ROUNDS = 5
SEGMENTS = np.array([0.5, 0.3, 0.2])
BASE = np.array([-2.5, -2.0, -1.2])
BEST = np.array([1, 2, 2])
GAIN = 0.2
LOGGING = np.array([0.5, 0.25, 0.25])
SIZES = (2_000, 20_000, 100_000)
MODELS = ("additive", "constant", "none")
VERDICTS = ("target_better", "target_worse", "cannot_tell", "unreadable")
SAMPLES = 1_000
WORKERS = 4
# The logs of each part and the first seed of part 3
LOGS = {1: 200, 2: 1_000, 3: 200, 4: 200, 5: 1_000}
FIRST = 103_000

Cell = tuple[int, str, int, str]
Table = est.FloatArray


def _expit(x: est.FloatArray) -> est.FloatArray:
    out: est.FloatArray = 1 / (1 + np.exp(-x))
    return out


def logits(equal: bool) -> Table:
    """The logit of the opening rate [segment, template] of a user whose effect is 0."""
    gain = np.zeros((3, 3))
    gain[np.arange(3), BEST] = GAIN
    if equal:
        gain[:, 0] = GAIN
    out: Table = BASE[:, None] + gain
    return out


def truths(equal: bool) -> tuple[float, float]:
    """The true values of the target and the current policy."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    rate = _expit(logits(equal)[..., None] + nodes) @ (weights / weights.sum())
    return float(SEGMENTS @ rate[np.arange(3), BEST]), float(SEGMENTS @ rate[:, 0])


def draw(part: int, users: int, r: int) -> tuple[est.IntArray, est.IntArray, est.FloatArray]:
    """Log ``r`` of a part: each user's segment, each round's template and its reward."""
    rng = np.random.default_rng([103, part, users, r])
    segment = rng.choice(3, users, p=SEGMENTS)
    effect = rng.normal(0.0, 1.0, users)
    a = rng.choice(3, users * ROUNDS, p=LOGGING)
    logit = logits(part == 2)[np.repeat(segment, ROUNDS), a] + np.repeat(effect, ROUNDS)
    return segment, a, (rng.random(len(a)) < _expit(logit)).astype(np.float64)


def additive(rounds: Table, opens: Table) -> Table:
    """The opening rates [segment, template] of a logistic regression with an effect of each
    segment and of templates 1 and 2, by Newton's method on the counts per cell."""
    x = np.zeros((9, 5))
    x[np.arange(9), np.repeat(np.arange(3), 3)] = 1
    for template in (1, 2):
        x[template::3, 2 + template] = 1
    n, k, beta = rounds.ravel(), opens.ravel(), np.zeros(5)
    for _ in range(50):
        p = _expit(x @ beta)
        step = np.linalg.solve((x * (n * p * (1 - p))[:, None]).T @ x, x.T @ (k - n * p))
        beta += step
        if np.abs(step).max() < 1e-10:
            return _expit(x @ beta).reshape(3, 3)
    raise ValueError("the logistic regression did not converge")


def outcome_model(
    model: str, user: est.IntArray, segment: est.IntArray, a: est.IntArray, reward: est.FloatArray
) -> Table:
    """q of each round for each template, from the users of the other fold."""
    q = np.empty((len(a), 3))
    for fold in (0, 1):
        other = user % 2 != fold
        cell = 3 * segment[other] + a[other]
        rounds = np.bincount(cell, minlength=9).reshape(3, 3).astype(np.float64)
        opens = np.bincount(cell, weights=reward[other], minlength=9).reshape(3, 3)
        if model == "additive":
            rate = additive(rounds, opens)
        elif model == "constant":
            rate = np.full((3, 3), opens.sum() / rounds.sum())
        else:
            rate = opens / rounds
        q[~other] = rate[segment[~other]]
    return q


def logged(
    model: str, segment: est.IntArray, a: est.IntArray, reward: est.FloatArray
) -> est.Logged:
    """The rounds with the target, the current policy and one of the outcome models."""
    user = np.repeat(np.arange(len(segment)), ROUNDS)
    segment = segment[user]
    target, p, rows = BEST[segment], LOGGING[a], np.arange(len(a))
    weight, current = (a == target) / p, (a == 0) / p
    if model == "none":
        return est.Logged(reward, weight, None, None, user, current_weight=current)
    q = outcome_model(model, user, segment, a, reward)
    q_logged, q_target = q[rows, a], q[rows, target]
    return est.Logged(reward, weight, q_logged, q_target, user, current, q[:, 0])


def without_model(data: est.Logged) -> est.Logged:
    return replace(data, q_logged=None, q_target=None, q_current=None)


def evaluate(cells: dict[Cell, est.Logged], r: int) -> dict[Cell, Any]:
    """``est.evaluate`` of each of ``cells``, which hold the same users and rounds, with seed
    ``r``, on one draw of the resamples. For log 0 the outputs are compared with those of
    ``est.evaluate``."""
    data = [log.clusters() for log in cells.values()]
    tables = [t.sums for d in data for t in (d, d.current) if t is not None]
    boots = est._resample(tables, SAMPLES, r)
    pairs = zip(data, boots[::2], boots[1::2], strict=True)
    out = {
        cell: est._summarize(d, boot, current)
        for cell, (d, boot, current) in zip(cells, pairs, strict=True)
    }
    if r == 0:
        for cell, log in cells.items():
            if out[cell] != est.evaluate(log, SAMPLES, r):
                raise ValueError(f"{cell}: the shared resamples give another output")
    return out


def before(out: Any) -> str:
    """The verdict of D099's rule, as of commit 74804fd, from an output of today's: unreadable
    when the estimate is inconclusive or carries a warning that rule had."""
    warnings = [w for w in out.get("warning", "").split("; ") if w and "not all overlap" not in w]
    if out["inconclusive"] or warnings:
        return "unreadable"
    estimates = out["estimates"]
    read = [estimates[name]["difference"] for name in ("IPS", "DR") if name in estimates]
    if all(d["ci_low"] > 0 for d in read):
        return "target_better"
    return "target_worse" if all(d["ci_high"] < 0 for d in read) else "cannot_tell"


def run(task: tuple[int, int, int]) -> dict[Cell, list[str]]:
    """What log ``r`` of a part adds to the counts of each of its cells, or for part 5 the
    intervals that contain the truth."""
    part, users, r = task
    if part == 3:
        logs = mean_weight_rates.nominal_logs(FIRST + r)
        out: dict[Cell, Any] = {}
        for name, log in logs.items():
            pair = {"probe": log, "none": without_model(log)}
            out |= evaluate({(3, name, users, m): x for m, x in pair.items()}, r)
        return {cell: _marks(x) for cell, x in out.items()}
    segment, a, reward = draw(part, users, r)
    if part == 5:
        cells = {(5, "", users, m): logged(m, segment, a, reward) for m in ("additive", "cells")}
        target, current = truths(equal=False)
        found = evaluate(cells, r)
        return {cell: _covered(x, target, target - current) for cell, x in found.items()}
    base = {m: logged(m, segment, a, reward) for m in MODELS}
    if part == 4:
        ones = 1 / LOGGING[a]
        cells = {}
        for m, log in base.items():
            cells[(4, "current_prob", users, m)] = replace(log, current_weight=ones)
            cells[(4, "target_prob", users, m)] = replace(log, weight=ones)
    else:
        cells = {(part, "", users, m): log for m, log in base.items()}
        if part == 1 and users < SIZES[-1]:
            for m in ("additive", "none"):
                cells[(1, "1 - r", users, m)] = logged(m, segment, a, 1 - reward)
    return {cell: _marks(x) for cell, x in evaluate(cells, r).items()}


def _marks(out: Any) -> list[str]:
    marks = [f"new {out['verdict']}", f"old {before(out)}"]
    marks += ["inconclusive"] * out["inconclusive"]
    return marks + ["warning"] * ("warning" in out)


def _covered(out: Any, value: float, difference: float) -> list[str]:
    marks = []
    for name in ("DM", "IPS", "DR"):
        found = out["estimates"][name]
        for kind, interval, truth in (
            ("value", found, value),
            ("difference", found["difference"], difference),
        ):
            if interval["ci_low"] <= truth <= interval["ci_high"]:
                marks.append(f"{name} {kind}")
    return marks


def tasks() -> Iterator[tuple[int, int, int]]:
    """Every log of every part, the largest first."""
    sizes = {1: SIZES, 2: SIZES, 3: (2_000,), 4: (2_000,), 5: (1_000,)}
    every = [(p, users, r) for p, s in sizes.items() for users in s for r in range(LOGS[p])]
    yield from sorted(every, key=lambda task: -task[1])


def asked(cell: Cell, new: dict[str, int]) -> tuple[str, bool] | None:
    """What D103's criterion asks of a cell and whether its counts ``new`` meet it, or None for a
    cell that is reported and not read."""
    part, label, users, _ = cell
    better, worse, unreadable = (new[v] for v in ("target_better", "target_worse", "unreadable"))
    if part == 1 and not label:
        if users == SIZES[0]:
            return "unreadable <= 10, worse 0", unreadable <= 10 and worse == 0
        met = unreadable <= 10 and worse == 0 and better >= 190
        return "unreadable <= 10, worse 0, better >= 190", met
    if part == 2:
        return "better + worse <= 70", better + worse <= 70
    if part == 3 and label != "right":
        return "unreadable >= 190", unreadable >= 190
    if part == 4:
        return "unreadable 200", unreadable == 200
    return None


def main() -> None:
    # One thread to a worker, read by the numpy that each worker imports
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    for equal in (False, True):
        target, current = truths(equal)
        print(f"true values{', equal world' * equal}: {target:.5f}, {current:.5f}")
    totals: dict[Cell, Counter[str]] = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for marks in pool.map(run, tasks(), chunksize=1):
            for cell, found in marks.items():
                totals.setdefault(cell, Counter()).update(found)
    print("counts: better / worse / cannot_tell / unreadable")
    results = []
    for cell in sorted(totals):
        part, label, users, model = cell
        count, name = totals[cell], f"part {part} {label or '-'}, {users} users, {model}"
        if part == 5:
            shares = ", ".join(f"{k} {v / LOGS[5]:.3f}" for k, v in sorted(count.items()))
            print(f"{name}: contain the truth: {shares}")
            continue
        new, old = ({v: count[f"{rule} {v}"] for v in VERDICTS} for rule in ("new", "old"))
        assert sum(new.values()) == sum(old.values()) == LOGS[part]
        check = asked(cell, new)
        verdict = "not read" if check is None else f"{check[0]}: {'met' if check[1] else 'NOT MET'}"
        results += [] if check is None else [check[1]]
        print(
            f"{name}: new {' / '.join(map(str, new.values()))}, "
            f"D099 {' / '.join(map(str, old.values()))}, inconclusive {count['inconclusive']}, "
            f"warning {count['warning']} | {verdict}"
        )
    print(f"D103's check: {sum(results)} of {len(results)} cells met")


if __name__ == "__main__":
    main()
