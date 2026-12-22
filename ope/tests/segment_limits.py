"""What the warning of D105 on a mean weight away from 1 does not see, and when it comes with right
probabilities: the counts of D105's notes after its result. None of them was registered.

``python ope/tests/segment_limits.py`` takes about a minute on 4 cores. The logs of the faults are
those of ``segment_rates``, without an outcome model and with their seeds; what is added to them,
and the logs of ``right``, draw with ``default_rng([106, case, users, r])``. The cases:

1. shares of the log, with the propensity of one push that sent another template written as 0.01
2. a template never sent to 10% of 3,000 users, and a template at 1% added (``rare``)
3. every fault of ``segment_rates`` with the template at 1% added
4. a change of the sender, with the user's segment in place of the period as ``segment``
5. probabilities right, and segments made from the opens within the log: none, one or more
6. probabilities right, and one account with 95% of the pushes, which gets one template
7. probabilities right, and a sender that picks one of four templates at random with probability
   0.01 and else its best, for each push, and 8. once per user
9. 1/3 written as 0.33

Last it prints the pushes that a segment needs before a template never sent warns, for independent
draws: more than 25 (1/b - 1) with b the lowest propensity in the log (METHODS 14.1).
"""

import os
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any

import numpy as np

from push_lab_ope import estimators as est
from segment_rates import NAMES, PUSHES, WORKERS, present, wrong
from verdict_rates import BASE, BEST, GAIN, LOGGING, SEGMENTS, _expit

RARE = 0.01
Task = tuple[int, int, int, int]


def rare(log: est.Logged, rng: np.random.Generator) -> est.Logged:
    """``log`` when the sender also picks one more template, with probability ``RARE`` in every push
    and stated right, that the target never sends and that is opened as the one it replaces."""
    assert log.propensity is not None
    other = rng.random(len(log.reward)) < RARE
    return replace(
        log,
        weight=np.where(other, 0.0, log.weight / (1 - RARE)),
        propensity=np.where(other, RARE, log.propensity * (1 - RARE)),
    )


def right(case: int, users: int, rng: np.random.Generator) -> est.Logged:
    """A log of cases 5 to 8, whose probabilities are right."""
    segment = rng.choice(3, users, p=SEGMENTS)
    pushes = np.full(users, PUSHES)
    if case == 6:
        # The first user has 95% of the pushes of the log
        pushes[0] = 19 * PUSHES * (users - 1)
    user = np.repeat(np.arange(users), pushes)
    segment = segment[user]
    sender, sent = np.tile(LOGGING, (3, 1)), BEST[segment]
    if case in (7, 8):
        sender = np.full((3, 4), RARE / 4)
        sender[:, 0] += 1 - RARE
        # The target sends the active users another template than the sender's best
        sent = np.where(segment == 2, 1, 0)
    u = rng.random(users)[user] if case == 8 else rng.random(len(user))
    a = (u[:, None] > sender.cumsum(axis=1)[segment, :-1]).sum(axis=1)
    if case == 6:
        a[user == 0] = a[0]
    p = sender[segment, a]
    logit = BASE[segment] + GAIN * (a == sent) + rng.normal(0.0, 1.0, users)[user]
    opened = (rng.random(len(a)) < _expit(logit)).astype(np.float64)
    if case == 5:
        segment = np.minimum(np.bincount(user, weights=opened)[user], 2).astype(np.int64)
    ones = np.ones(len(a))
    return est.Logged(
        opened, (a == sent) / p, None, None, user, ones, segment=segment, propensity=p
    )


def run(task: Task) -> tuple[Task, list[str], list[float]]:
    """What a log adds to the counts of its case, and the mean weight and ``warns_beyond`` of the
    segment that never got the template in case 2. ``task`` is the case, the part of
    ``segment_rates`` or 0, the users and the log's number."""
    case, part, users, r = task
    rng = np.random.default_rng([106, case, users, r])
    # The resamples do not touch the new warning; the verdict of a fault reads their intervals
    samples = est.SAMPLES if case <= 4 else est.MIN_SAMPLES
    if case == 9:
        k = rng.binomial(1, 1 / 3, users * PUSHES)
        third = np.full(len(k), 0.33)
        ones, user = np.ones(len(k)), np.repeat(np.arange(users), PUSHES)
        log = est.Logged(0 * ones, k / third, None, None, user, ones, propensity=third)
    elif case >= 5:
        log = right(case, users, rng)
    else:
        log = wrong(part, users, r)["none"]
        assert log.propensity is not None
        if case == 1:
            first = np.arange(len(log.reward)) == np.flatnonzero(log.weight == 0)[0]
            log = replace(log, propensity=np.where(first, RARE, log.propensity))
        elif case == 4:
            # The first draw of the log is each user's segment
            of = np.random.default_rng([105, part, users, r]).choice(3, users, p=SEGMENTS)
            log = replace(log, segment=np.repeat(of, PUSHES))
        else:
            log = rare(log, rng)
    out: Any = est.evaluate(log, samples, r)
    marks = [out["verdict"], f"D103 {present(out)}"]
    if out["verdict"] == "unreadable" != present(out):
        marks.append("alone")
    if case == 1:
        marks += ["every segment within its distance"] * all(
            abs(x["mean_weight"] - 1) <= x["warns_beyond"] for x in out["segments"].values()
        )
    seen = [out["segments"]["1"][k] for k in ("mean_weight", "warns_beyond")] if case == 2 else []
    return task, marks, seen


def tasks() -> Iterator[Task]:
    cells = [(1, 2, 2_000, 100), (2, 4, 3_000, 100), (4, 6, 2_000, 100)]
    cells += [(3, part, users, 100) for part in NAMES for users in (500, 3_000)]
    cells += [(5, 0, 10_000, 100), (5, 0, 30_000, 40), (6, 0, 3_000, 100)]
    cells += [(7, 0, 100, 1_000), (8, 0, 100, 1_000)]
    cells += [(9, 0, users, 40) for users in (50_000, 100_000, 200_000)]
    for case, part, users, logs in sorted(cells, key=lambda cell: -cell[2]):
        yield from ((case, part, users, r) for r in range(logs))


def main() -> None:
    # One thread to a worker, read by the numpy that each worker imports
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    totals: dict[tuple[int, int, int], Counter[str]] = {}
    limits: dict[tuple[int, int, int], list[list[float]]] = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for (case, part, users, _), marks, seen in pool.map(run, tasks(), chunksize=4):
            totals.setdefault((case, part, users), Counter({"logs": 0})).update(["logs", *marks])
            limits.setdefault((case, part, users), []).extend([seen] if seen else [])
    for cell in sorted(totals):
        print(f"case {cell[0]}, {NAMES.get(cell[1], 'right')}, {cell[2]} users:", end=" ")
        print(", ".join(f"{k} {v}" for k, v in totals[cell].items()))
        if limits[cell]:
            mean, beyond = np.array(limits[cell]).T
            print(f"    mean weight {mean.max():g}, warns beyond {beyond.min():.2f} or more")
    for lowest in (0.2, 0.05, 0.01):
        print(f"lowest propensity {lowest}: more than {25 * (1 / lowest - 1):,.0f} pushes")


if __name__ == "__main__":
    main()
