"""The runs of D107: how often a log with ``propensity_target`` warns that too few users got the
target's action with right probabilities, whether it shows a template that was never sent where the
mean weight does not, and whether D107's check is met.

``python ope/tests/reach_rates.py`` prints a line for each cell, committed as ``reach_rates.txt``.
It takes about 5 minutes on 4 cores. The parts:

1. probabilities right, one draw per user, in the worlds of ``FAMILIES`` (``target_rates.right``)
2. active users never got streak, and the file states 0.25: the four faults of ``fault``, with 0, 1
   or 5 pushes of streak let through
3. the same with streak stated at 1% for them, whom the target sends it

Every log is judged by three rules on the same resamples: the package's, D106's, which reads the
column and does not count users, and D105's, without the column.
"""

import os
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import pairwise
from typing import Any

import numpy as np

from push_lab_ope import estimators as est
from segment_rates import WORKERS, wrong
from target_rates import RIGHT, right, with_target
from verdict_rates import VERDICTS

FAMILIES = ("explore", "small", "many", "heavy")
# The most logs with a new warning by the number of logs of a cell
MOST = {2_000: 4, 500: 1}
KINDS = (
    "one account with 21% of the pushes",
    "four accounts with 10% each",
    "uneven push counts",
    "one push that states 1e-6",
    "stated at 1% where the target sends it",
)
OWN = 4
# The logs of segment_rates before this number are those of D105 and D106
FIRST = 2_000
LOGS = 100
RULES = ("package", "D106", "D105")

# The part, the family or the kind of the fault, the pushes let through, the users and the number
Task = tuple[int, int, int, int, int]
Cell = tuple[int, int, int, int]


def fault(kind: int, through: int, users: int, r: int) -> est.Logged:
    """Log ``r`` of a fault in the first world of D105's (iii), where active users are segment 2."""
    log = with_target(wrong(3, users, FIRST + r)["none"], 0.25)
    assert log.segment is not None and log.propensity is not None
    assert log.propensity_target is not None
    rng = np.random.default_rng([107, 2, kind, through, users, r])
    active = np.flatnonzero(log.segment == 2)
    ids = np.unique(log.cluster[active])
    user, known = log.cluster.copy(), log.propensity_target.copy()
    if kind < 2:
        # The pushes of the first users, of whom each has five, go to one of them
        shares = [0.21] if kind == 0 else [0.1] * 4
        ends = np.round(np.cumsum([0.0, *shares]) * len(ids)).astype(int)
        for first, last in pairwise(ends):
            user[np.isin(user, ids[first:last])] = ids[first]
    elif kind == 2:
        share = rng.pareto(1.0, len(ids)) + 1
        user[active] = rng.choice(ids, len(active), p=share / share.sum())
    elif kind == 3:
        known[active[0]] = 1e-6
    else:
        known[active] = 0.01
    weight, propensity = log.weight.copy(), log.propensity.copy()
    sent = rng.choice(active[1:], through, replace=False)
    weight[sent], propensity[sent] = 1 / known[sent], known[sent]
    return replace(log, cluster=user, weight=weight, propensity=propensity, propensity_target=known)


def judged(log: est.Logged, samples: int, seed: int) -> list[str]:
    """What a log adds to the counts of its cell: the verdict of each rule, and whether the package
    warns that too few users got the target's action."""
    data = log.clusters()
    assert data.current is not None and data.known is not None and data.segments is not None
    boots = est._resample([data.sums, data.current.sums], samples, seed)
    # Without the probabilities no user is expected, which leaves D106's rule
    known = data.known * [0, 1, 1, 1, 1]
    segments = {name: x * [1, 1, 1, 0, 1, 1] for name, x in data.segments.items()}
    marks = []
    for rule, x in zip(
        RULES,
        (data, replace(data, known=known, segments=segments), replace(data, known=None)),
        strict=True,
    ):
        out: Any = est._summarize(x, *boots)
        if seed == 0 and rule != "D106":
            given = log.propensity_target if rule == "package" else None
            if out != est.evaluate(replace(log, propensity_target=given), samples, seed):
                raise ValueError(f"{rule}: the shared resamples give another output")
        marks.append(f"{rule} {out['verdict']}")
        if "too few users got the target's action" in out.get("warning", ""):
            marks.append(f"{rule} warns")
    return marks


def run(task: Task) -> tuple[Cell, list[str]]:
    part, kind, through, users, r = task
    if part == 1:
        rng = np.random.default_rng([107, 1, kind, users, r])
        log = right(rng, FAMILIES[kind], True, users)
    else:
        log = fault(kind, through, users, r)
    try:
        # The new warning does not depend on the resamples; the verdict of a fault does
        return task[:4], judged(log, est.MIN_SAMPLES if part == 1 else est.SAMPLES, r)
    except ValueError as e:
        if "never chooses a logged action" not in str(e):
            raise
        return task[:4], ["stopped"]


def tasks() -> Iterator[Task]:
    """Every log of every part, the largest first."""
    every = [
        (1, family, 0, users, r)
        for family in range(len(FAMILIES))
        for users, (logs, _) in RIGHT.items()
        for r in range(logs)
    ]
    cells = [(2, kind, through, 2_000) for kind in range(OWN) for through in (0, 1, 5)]
    cells += [(2, kind, 5, 500) for kind in range(OWN)] + [(3, OWN, 0, n) for n in (2_000, 5_000)]
    every += [(*cell, r) for cell in cells for r in range(LOGS)]
    yield from sorted(every, key=lambda task: -task[3])


def asked(cell: Cell, count: Counter[str]) -> tuple[str, bool] | None:
    """What D107's criterion asks of a cell and whether it holds, or None for what is reported and
    not read."""
    part, _, through, users = cell
    if part == 1:
        most = MOST[count["logs"]]
        return f"warns <= {most}", count["package warns"] <= most
    if through == 5 or (part == 3 and users == 2_000):
        return None
    return "unreadable >= 99", count["package unreadable"] >= 99


def main() -> None:
    # One thread to a worker, read by the numpy that each worker imports
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    totals: dict[Cell, Counter[str]] = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for cell, marks in pool.map(run, tasks(), chunksize=10):
            totals.setdefault(cell, Counter()).update(["logs", *marks])
    print(f"counts: {' / '.join(VERDICTS)}; warns: too few users got the target's action")
    results = []
    for cell in sorted(totals):
        part, kind, through, users = cell
        count, check = totals[cell], asked(cell, totals[cell])
        if check is not None:
            results.append(check[1])
        said = "reported" if check is None else f"{check[0]}: {'met' if check[1] else 'NOT MET'}"
        title = f"(i) right, {FAMILIES[kind]}, kept" if part == 1 else f"never sent, {KINDS[kind]}"
        more = "" if part == 1 else f", {through} let through"
        rules = [
            f"{rule} {' / '.join(str(count[f'{rule} {v}']) for v in VERDICTS)}" for rule in RULES
        ]
        print(
            f"{title}{more}, {users} users, {count['logs']} logs, {count['stopped']} stopped: "
            f"{'; '.join(rules)}; warns {count['package warns']} | {said}"
        )
    print(f"D107's check: {sum(results)} of {len(results)} met")


if __name__ == "__main__":
    main()
