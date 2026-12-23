"""The runs of D119: how often the note on a mean weight below 1 comes out with right probabilities,
how often where ``target_prob`` is written too low, and whether the check is met.

``python ope/tests/note_rates.py`` prints a line for each cell, committed as ``note_rates.txt``. It
takes about 15 minutes on 4 cores. The parts:

1. probabilities right, in the worlds of part 3 of ``factor_rates``: eight families of senders, a
   template drawn for each push or once per user, with ``segment`` and without ``propensity_target``
2. the worlds of part 1 of ``factor_rates`` with ``target_prob`` as it is, times 0.95 and times 0.9,
   10 pushes a user, on the whole log
"""

import os
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any

import numpy as np

import factor_rates
import reach_rates
import segment_rates
import target_rates
from factor_rates import FAMILIES
from push_lab_ope import estimators as est
from segment_rates import DRAWS, WORKERS

# The logs of a cell of part 1 by its users, and the most in which a note may come
RIGHT = {60: (1_000, 5), 200: (1_000, 5), 1_000: (1_000, 5), 5_000: (1_000, 5), 20_000: (200, 1)}
FACTORS = (1.0, 0.95, 0.9)
LOGS = {2_000: 400, 6_000: 400, 20_000: 200}
ROUNDS = 10
# The least share of the logs of part 2 with a note or a warning, by the factor and the users
SEEN = {(0.95, 20_000): 0.85, (0.9, 6_000): 0.85, (0.9, 20_000): 0.95}
# The first number of every seed; another one tries the script
SEED = 119

# The part, the family or the factor, whether a draw is kept, the users and the log's number
Task = tuple[int, int, int, int, int]


def drawn(task: Task) -> est.Logged:
    part, kind, kept, users, r = task
    # The logs of part 2 with another factor are the same ones
    rng = np.random.default_rng([SEED, part, kind if part == 1 else 0, kept, users, r])
    if part == 2:
        w = factor_rates.world(rng, "medium")
        user, x, a, opened = factor_rates.draw(rng, w, users, ROUNDS, False)
        weight, current, p = factor_rates.written(rng, w, x, a, "target_prob times", FACTORS[kind])
        return est.Logged(opened, weight, None, None, user, current, propensity=p)
    family = FAMILIES[kind]
    if family == "follows":
        log = reach_rates.follows(rng, 0.35, users, bool(kept))
    elif family == "stochastic":
        log = segment_rates.right(rng, False, bool(kept), users)
    else:
        log = target_rates.right(rng, family, bool(kept), users, bool(rng.random() < 0.5))
    return replace(log, propensity_target=None)


def run(task: Task) -> tuple[Task, str]:
    try:
        # Neither the note nor the warnings on a mean weight depend on the resamples
        out: Any = est.evaluate(drawn(task), est.MIN_SAMPLES, task[-1])
    except ValueError as e:
        if "never chooses a logged action" not in str(e):
            raise
        return task, "stopped"
    if "note" in out:
        return task, "note"
    return task, "warned" if factor_rates.AWAY in out.get("warning", "") else "silent"


def tasks() -> Iterator[Task]:
    """Every log, the largest first."""
    every = [
        (1, family, kept, users, r)
        for family in range(len(FAMILIES))
        for kept in (0, 1)
        for users, (logs, _) in RIGHT.items()
        for r in range(logs)
    ]
    every += [
        (2, k, 0, users, r)
        for k in range(len(FACTORS))
        for users, logs in LOGS.items()
        for r in range(logs)
    ]
    yield from sorted(every, key=lambda task: -task[3])


def main() -> None:
    # One thread to a worker, read by the numpy that each worker imports
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    totals: dict[tuple[int, int, int, int], Counter[str]] = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for task, mark in pool.map(run, tasks(), chunksize=8):
            totals.setdefault(task[:4], Counter())[mark] += 1
    print("logs with a note / with a warning on a mean weight and no note / with neither")
    checks = []
    for (part, kind, kept, users), count in sorted(totals.items()):
        logs = count.total() - count["stopped"]
        if part == 1:
            name = f"right, {FAMILIES[kind]}, {DRAWS[kept]}, {users:,} users"
            most = RIGHT[users][1]
            said, met = f"note <= {most}", count["note"] <= most
        else:
            name = f"target_prob times {FACTORS[kind]}, {users:,} users x {ROUNDS}"
            least = SEEN.get((FACTORS[kind], users), 0) * logs
            said, met = f"note or warning >= {least:.0f}", logs - count["silent"] >= least
            if kind == 0:
                said, met = f"note <= {logs // 200}", count["note"] <= logs // 200
        read = part == 1 or kind == 0 or (FACTORS[kind], users) in SEEN
        checks += [met] * read
        counts = " / ".join(str(count[mark]) for mark in ("note", "warned", "silent"))
        stopped = f", {count['stopped']} stopped" * (count["stopped"] > 0)
        verdict = f"{said}: {'met' if met else 'NOT MET'}" if read else "reported"
        print(f"{name}, {logs} logs{stopped} | {counts} | {verdict}")
    print(f"D119's check: {sum(checks)} of {len(checks)} met")


if __name__ == "__main__":
    main()
