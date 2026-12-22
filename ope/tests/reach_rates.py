"""The runs of D108: how often a log with ``propensity_target`` warns that too few users got the
target's action with right probabilities, whether it shows a template that was never sent where the
mean weight does not, and whether D108's check is met.

``python ope/tests/reach_rates.py`` prints a line for each cell, committed as ``reach_rates.txt``.
It takes about 6 minutes on 4 cores. The parts:

1. probabilities right, one draw per user, in the worlds of ``FAMILIES`` (``target_rates.right``)
2. active users never got streak, and the file states 0.25: the four faults of ``fault``, with 0, 1
   or 5 pushes of streak let through
3. the same with streak stated at 1% for them, whom the target sends it
4. probabilities right, and an open decides whether a user gets the next push (``follows``)
5. reported and not read: active users got streak less often than the 0.25 stated (``seldom``)

Every log is judged by four rules on the same resamples: the package's; D107's, which expects of
each user the mean of the column in place of the smallest; D106's, which does not count users; and
D105's, without the column.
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
from segment_limits import rare
from segment_rates import FAULTS, WORKERS, wrong
from target_rates import RIGHT, right, with_target
from verdict_rates import BEST, VERDICTS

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
# The openings of the target's template in part 4, the users, the logs, and whether the template
# opened last is the segment
FOLLOWS = (
    (0.6, 2_000, 2_000, False),
    (0.6, 5_000, 2_000, False),
    (0.35, 10_000, 500, False),
    (0.6, 5_000, 2_000, True),
)
# How often streak is sent in part 5, how many accounts, and whether another template has 1%
SELDOM = ((0.05, 4, False), (0.1, 4, False), (0.05, 1, False), (0.05, 4, True))
for number, (sent, *_) in enumerate(SELDOM, 11):
    active = [0.75 - sent, 0.25, sent]
    FAULTS[number] = np.tile([[0.5, 0.25, 0.25], [0.5, 0.25, 0.25], active], (5, 1, 1)), BEST
# The logs of segment_rates before this number are those of D105 to D107
FIRST = 3_000
LOGS = 100
RULES = ("package", "D107", "D106", "D105")

# The part, the family or the kind of the fault, the pushes let through, the users and the number
Task = tuple[int, int, int, int, int]
Cell = tuple[int, int, int, int]


def fault(kind: int, through: int, users: int, r: int) -> est.Logged:
    """Log ``r`` of a fault in the first world of D105's (iii), where active users are segment 2."""
    log = with_target(wrong(3, users, FIRST + r)["none"], 0.25)
    assert log.segment is not None and log.propensity is not None
    assert log.propensity_target is not None
    rng = np.random.default_rng([108, 2, kind, through, users, r])
    active = np.flatnonzero(log.segment == 2)
    ids = np.unique(log.cluster[active])
    user, known = log.cluster.copy(), log.propensity_target.copy()
    if kind < 2:
        user = accounts(user, ids, 1 if kind == 0 else 4)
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


def accounts(user: est.IntArray, ids: est.IntArray, number: int) -> est.IntArray:
    """``user`` with the pushes of the first of ``ids``, of whom each has five, in one account with
    21% of the pushes of ``ids`` or in four with 10% each."""
    shares = [0.21] if number == 1 else [0.1] * number
    out = user.copy()
    for first, last in pairwise(np.round(np.cumsum([0.0, *shares]) * len(ids)).astype(int)):
        out[np.isin(user, ids[first:last])] = ids[first]
    return out


def follows(rng: np.random.Generator, opens: float, users: int, state: bool) -> est.Logged:
    """A log of the sender itself, which picks each of four templates with 1/4 in a user's first
    push and after an open the opened one with 0.9 and each other with 1/30. A push that is not
    opened is the user's last, the ninth is too. Template 0, the target's, is opened with
    probability ``opens`` and the others with 0.1. With ``state`` the segment is the template opened
    last, -1 for none."""
    user, last = np.arange(users), np.full(users, -1)
    rows = []
    for _ in range(9):
        sender = np.full((len(user), 4), 0.25)
        after = np.flatnonzero(last >= 0)
        sender[after] = 1 / 30
        sender[after, last[after]] = 0.9
        a = (rng.random(len(user))[:, None] > sender.cumsum(axis=1)[:, :-1]).sum(axis=1)
        opened = rng.random(len(user)) < np.where(a == 0, opens, 0.1)
        rows.append((user, last, a, opened, sender[np.arange(len(user)), a], sender[:, 0]))
        user, last = user[opened], a[opened]
    user, last, a, opened, p, known = (np.concatenate(x) for x in zip(*rows, strict=True))
    return est.Logged(
        opened.astype(np.float64),
        (a == 0) / p,
        None,
        None,
        user,
        np.ones(len(user)),
        segment=last if state else None,
        propensity=p,
        propensity_target=known,
    )


def seldom(kind: int, users: int, r: int) -> est.Logged:
    """Log ``r`` of part 5."""
    _, number, other = SELDOM[kind]
    log = wrong(11 + kind, users, FIRST + r)["none"]
    assert log.segment is not None and log.propensity is not None
    active = log.segment == 2
    got = active & (log.weight > 0)
    log = replace(
        log,
        weight=np.where(got, 4.0, log.weight),
        propensity=np.where(got, 0.25, log.propensity),
        cluster=accounts(log.cluster, np.unique(log.cluster[active]), number),
    )
    if other:
        log = rare(log, np.random.default_rng([108, 5, kind, users, r]))
    return with_target(log, 0.25)


def with_chances(log: est.Logged, data: est.Clusters, mean: bool) -> est.Clusters:
    """``data`` with each user's mean of the column, for D107's rule, or 0, which expects no user,
    for D106's, in place of the smallest."""
    assert log.propensity_target is not None and data.known is not None
    p = log.propensity_target

    def changed(x: est.FloatArray, rows: Any) -> est.FloatArray:
        x = x.copy()
        _, of = np.unique(log.cluster[rows], return_inverse=True)
        x[:, -1] = np.bincount(of, weights=p[rows]) / np.bincount(of) if mean else 0
        return x

    segments = data.segments
    if log.segment is not None and segments is not None:
        labels = log.segment.astype(str)
        segments = {name: changed(x, labels == name) for name, x in segments.items()}
    return replace(data, known=changed(data.known, slice(None)), segments=segments)


def judged(log: est.Logged, samples: int, seed: int) -> list[str]:
    """What a log adds to the counts of its cell: the verdict of each rule, whether it warns that
    too few users got the target's action, and whether D105's rule warns where the package gives a
    wrong verdict without a warning."""
    data = log.clusters()
    assert data.current is not None
    boots = est._resample([data.sums, data.current.sums], samples, seed)
    others = with_chances(log, data, True), with_chances(log, data, False)
    marks = []
    for rule, x in zip(RULES, (data, *others, replace(data, known=None)), strict=True):
        out: Any = est._summarize(x, *boots)
        if seed == 0 and rule in ("package", "D105"):
            given = log.propensity_target if rule == "package" else None
            if out != est.evaluate(replace(log, propensity_target=given), samples, seed):
                raise ValueError(f"{rule}: the shared resamples give another output")
        marks.append(f"{rule} {out['verdict']}")
        if "too few users got the target's action" in out.get("warning", ""):
            marks.append(f"{rule} warns")
    if "package target_worse" in marks and "D105 unreadable" in marks:
        marks.append("helps")
    return marks


def run(task: Task) -> tuple[Cell, list[str]]:
    part, kind, through, users, r = task
    if part == 1:
        rng = np.random.default_rng([108, 1, kind, users, r])
        log = right(rng, FAMILIES[kind], True, users)
    elif part == 4:
        opens, _, _, state = FOLLOWS[kind]
        log = follows(np.random.default_rng([108, 4, kind, users, r]), opens, users, state)
    elif part == 5:
        log = seldom(kind, users, r)
    else:
        log = fault(kind, through, users, r)
    try:
        # The new warning does not depend on the resamples; the verdict of a fault does
        return task[:4], judged(log, est.MIN_SAMPLES if part in (1, 4) else est.SAMPLES, r)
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
    cells += [(5, kind, 0, 2_000) for kind in range(len(SELDOM))]
    every += [(*cell, r) for cell in cells for r in range(LOGS)]
    every += [(4, k, 0, users, r) for k, (_, users, n, _) in enumerate(FOLLOWS) for r in range(n)]
    yield from sorted(every, key=lambda task: -task[3])


def asked(cell: Cell, count: Counter[str]) -> tuple[str, bool] | None:
    """What D108's criterion asks of a cell and whether it holds, or None for what is reported and
    not read."""
    part, _, through, users = cell
    if part in (1, 4):
        most = MOST[count["logs"]]
        return f"warns <= {most}", count["package warns"] <= most
    if part == 5 or through == 5 or (part == 3 and users == 2_000):
        return None
    return "unreadable >= 99", count["package unreadable"] >= 99


def main() -> None:
    # One thread to a worker, read by the numpy that each worker imports
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    totals: dict[Cell, Counter[str]] = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for cell, marks in pool.map(run, tasks(), chunksize=10):
            totals.setdefault(cell, Counter()).update(["logs", *marks])
    print(
        f"counts: {' / '.join(VERDICTS)}; warns: too few users got the target's action; helps: "
        "D105's rule warns where the package's gives target_worse"
    )
    results = []
    for cell in sorted(totals):
        part, kind, through, users = cell
        count, check = totals[cell], asked(cell, totals[cell])
        if check is not None:
            results.append(check[1])
        said = "reported" if check is None else f"{check[0]}: {'met' if check[1] else 'NOT MET'}"
        if part == 1:
            title = f"(i) right, {FAMILIES[kind]}, kept"
        elif part == 4:
            opens, _, _, state = FOLLOWS[kind]
            title = f"(i) right, follows, opened with {opens}{', by state' * state}"
        elif part == 5:
            often, number, other = SELDOM[kind]
            title = f"sent with {often}, accounts {number}{', a template at 1%' * other}"
        else:
            title = f"never sent, {KINDS[kind]}, {through} let through"
        rules = [
            f"{rule} {' / '.join(str(count[f'{rule} {v}']) for v in VERDICTS)}" for rule in RULES
        ]
        print(
            f"{title}, {users} users, {count['logs']} logs, {count['stopped']} stopped: "
            f"{'; '.join(rules)}; warns {count['package warns']}, D107 {count['D107 warns']}; "
            f"helps {count['helps']} | {said}"
        )
    print(f"D108's check: {sum(results)} of {len(results)} met")


if __name__ == "__main__":
    main()
