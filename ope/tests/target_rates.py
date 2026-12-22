"""The runs of D106: how often a log with ``propensity_target`` warns with right probabilities,
whether it shows each fault beside a rare template, and whether D106's check is met.

``python ope/tests/target_rates.py`` prints a line for each cell, committed as ``target_rates.txt``.
It takes about 20 minutes on 4 cores. The parts:

1. probabilities right, in the worlds of ``right``
2. to 7. the faults of ``segment_rates`` under their numbers there, each with a template at 1% added
   (``segment_limits.rare``) and the probabilities the file states in both columns
8. to 12. reported and not read: what the column cannot show (``hidden``)

Every log is judged with the column and without it, which is today's rule, on the same resamples.
"""

import os
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any

import numpy as np

from push_lab_ope import estimators as est
from segment_limits import RARE, rare
from segment_rates import DRAWS, NAMES, PUSHES, WORKERS, present, wrong
from verdict_rates import SEGMENTS, VERDICTS

FAMILIES = ("spread", "greedy", "explore", "account", "small")
# How often the sender of the last three picks any template at random
EXPLORE = (0.01, 0.05)
# The logs of a cell by its number of users, and the most in which a new warning may come alone
RIGHT = {60: (2_000, 20), 200: (2_000, 20), 1_000: (2_000, 4), 5_000: (2_000, 4), 20_000: (500, 1)}
WRONG = {500: 200, 2_000: 200, 20_000: 100}
# The logs of segment_rates before this number are those of D105
FIRST = 1_000
# The probability that the file states for the target's template where it never says it was sent
STATED = {4: 0.3}
HIDDEN = {
    8: "shares of the log, without segment",
    9: "change of the sender, the user's segment in place of the period",
    10: "never sent, and stated at 1% where the target sends it",
    11: "never sent, and one account with a quarter of the segment's pushes, no rare template",
    12: "right, explore, kept, a current policy that sends everyone template 0",
}
HIDDEN_USERS = {8: (2_000,), 9: (2_000,), 10: (2_000, 3_000), 11: (2_000,), 12: (60, 200)}

Task = tuple[int, int, int, int, int]
Cell = tuple[int, str, int]


def right(
    rng: np.random.Generator, family: str, kept: bool, users: int, wrote: bool = True
) -> est.Logged:
    """A log of part 1 with the right probabilities in a world drawn for it, whose current policy
    ``wrote`` the log, but for half of the logs of D105's two families, or sends everyone template
    0. The families *many* and *heavy* are those of ``reach_rates``."""
    segments = int(rng.integers(2, 13))
    share = rng.dirichlet(np.ones(segments))
    if family == "small":
        segments = int(rng.integers(max(2, users // 200), max(3, users // 55)))
        share = np.full(segments, 1 / segments)
    elif family == "many":
        segments, share = 50, np.full(50, 1 / 50)
    rows = np.arange(segments)
    if family == "spread":
        templates = int(rng.integers(2, 7))
        sender = 0.1 / templates + 0.9 * rng.dirichlet(np.ones(templates), segments)
        sent = rng.integers(0, templates, segments)
    else:
        least, most, epsilons = (3, 7, (0.05, 0.1, 0.2)) if family == "greedy" else (4, 11, EXPLORE)
        templates = int(rng.integers(least, most))
        epsilon = rng.choice(epsilons)
        best = rng.integers(0, templates, segments)
        sender = np.full((segments, templates), epsilon / templates)
        sender[rows, best] += 1 - epsilon
        sent, other = best.copy(), rng.integers(0, segments)
        sent[other] = (best[other] + rng.integers(1, templates)) % templates
    if family in ("spread", "greedy"):
        wrote = rng.random() < 0.5
    pushes = rng.integers(1, 10, users)
    if family == "account":
        # The first user has half or 95% of the pushes of the log
        pushes[0] = pushes[1:].sum() * rng.choice([1, 19])
    elif family == "heavy":
        pushes[:150] = 200
    user = np.repeat(np.arange(users), pushes)
    segment = rng.choice(segments, users, p=share)[user]
    u = rng.random(users)[user] if kept else rng.random(len(user))
    a = (u[:, None] > sender.cumsum(axis=1)[segment, :-1]).sum(axis=1)
    p, known = sender[segment, a], sender[segment, sent[segment]]
    opened = (rng.random(len(a)) < rng.uniform(0.05, 0.35, sender.shape)[segment, a]).astype(float)
    return est.Logged(
        opened,
        (a == sent[segment]) / p,
        None,
        None,
        user,
        np.ones(len(a)) if wrote else (a == 0) / p,
        segment=segment,
        propensity=p,
        propensity_target=known,
    )


def with_target(log: est.Logged, otherwise: float) -> est.Logged:
    """``log`` with the probability that its file states for the target's template in each segment:
    that of the pushes that sent it, or ``otherwise`` where none did."""
    assert log.segment is not None and log.propensity is not None
    known = np.full(len(log.reward), otherwise)
    for name in np.unique(log.segment):
        stated = np.unique(log.propensity[(log.segment == name) & (log.weight > 0)])
        if len(stated):
            (known[log.segment == name],) = stated
    return replace(log, propensity_target=known)


def fault(part: int, users: int, r: int) -> dict[str, est.Logged]:
    """Log ``r`` of a fault with the rare template, without an outcome model and with one."""
    out = {}
    for name, log in wrong(part, users, FIRST + r).items():
        log = rare(log, np.random.default_rng([106, 10 + part, users, r]))
        out[name] = with_target(log, STATED.get(part, 0.25) * (1 - RARE))
    return out


def hidden(part: int, users: int, r: int) -> est.Logged:
    """Log ``r`` of a part that is reported and not read."""
    if part == 12:
        rng = np.random.default_rng([106, 10 + part, users, r])
        return right(rng, "explore", True, users, wrote=False)
    if part == 8:
        return replace(fault(2, users, r)["none"], segment=None)
    if part == 9:
        # The first draw of the log is each user's segment
        of = np.random.default_rng([105, 6, users, FIRST + r]).choice(3, users, p=SEGMENTS)
        return replace(fault(6, users, r)["none"], segment=np.repeat(of, PUSHES))
    if part == 10:
        log = fault(3, users, r)["none"]
        assert log.propensity_target is not None
        known = np.where(log.segment == 2, RARE, log.propensity_target)
        return replace(log, propensity_target=known)
    log = with_target(wrong(3, users, FIRST + r)["none"], 0.25)
    active = np.unique(log.cluster[log.segment == 2])
    account = np.isin(log.cluster, active[: len(active) // 4])
    return replace(log, cluster=np.where(account, active[0], log.cluster))


def judged(log: est.Logged, samples: int, seed: int) -> list[str]:
    """What a log adds to the counts of its cell under the rule with the column and today's."""
    data = log.clusters()
    assert data.current is not None
    boots = est._resample([data.sums, data.current.sums], samples, seed)
    marks = []
    for rule, x in (("column", data), ("today", replace(data, known=None))):
        out: Any = est._summarize(x, *boots)
        if seed == 0:
            given = log.propensity_target if rule == "column" else None
            if out != est.evaluate(replace(log, propensity_target=given), samples, seed):
                raise ValueError(f"{rule}: the shared resamples give another output")
        marks.append(f"{rule} {out['verdict']}")
        if out["verdict"] == "unreadable" != present(out):
            marks.append(f"{rule} alone")
    return marks


def run(task: Task) -> dict[Cell, list[str]]:
    """The marks of one log for its cells. ``task`` is the part, for part 1 the family and whether
    the draws are kept, the users and the log's number."""
    part, family, kept, users, r = task
    if 2 <= part <= 7:
        found = fault(part, users, r)
        return {(part, name, users): judged(log, est.SAMPLES, r) for name, log in found.items()}
    name = f"{FAMILIES[family]}, {DRAWS[kept]}" if part == 1 else "none"
    if part == 1:
        rng = np.random.default_rng([106, 10, family, kept, users, r])
        log = right(rng, FAMILIES[family], bool(kept), users)
    else:
        log = hidden(part, users, r)
    try:
        # The new warning does not depend on the resamples; the verdict of a fault does
        return {(part, name, users): judged(log, 100 if part in (1, 12) else est.SAMPLES, r)}
    except ValueError as e:
        if "never chooses a logged action" not in str(e):
            raise
        return {(part, name, users): ["stopped"]}


def tasks() -> Iterator[Task]:
    """Every log of every part, the largest first."""
    every = [
        (1, family, kept, users, r)
        for family in range(len(FAMILIES))
        for kept in (0, 1)
        for users, (logs, _) in RIGHT.items()
        for r in range(logs)
    ]
    every += [(p, 0, 0, users, r) for p in NAMES for users, n in WRONG.items() for r in range(n)]
    # The case that D106 starts from
    every += [(4, 0, 0, 3_000, r) for r in range(100)]
    every += [
        (p, 0, 0, users, r)
        for p, sizes in HIDDEN_USERS.items()
        for users in sizes
        for r in range(2_000 if p == 12 else 100)
    ]
    yield from sorted(every, key=lambda task: -task[3])


def asked(cell: Cell, count: Counter[str]) -> tuple[str, bool] | None:
    """What D106's criterion asks of a cell and whether it holds, or None for what is reported and
    not read."""
    part, _, users = cell
    if part == 1:
        most = RIGHT[users][1]
        return f"alone <= {most}", count["column alone"] <= most
    if part in HIDDEN or users == 500 or (part == 7 and users != 20_000):
        return None
    least = 99 if users != 2_000 else 180 if part == 5 else 198
    return f"unreadable >= {least}", count["column unreadable"] >= least


def main() -> None:
    # One thread to a worker, read by the numpy that each worker imports
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    totals: dict[Cell, Counter[str]] = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for found in pool.map(run, tasks(), chunksize=10):
            for cell, marks in found.items():
                totals.setdefault(cell, Counter()).update(["logs", *marks])
    print(f"counts: {' / '.join(VERDICTS)}; alone: a warning on a mean weight and no other")
    results = []
    for cell in sorted(totals):
        part, name, users = cell
        count, check = totals[cell], asked(cell, totals[cell])
        if check is not None:
            results.append(check[1])
        said = "reported" if check is None else f"{check[0]}: {'met' if check[1] else 'NOT MET'}"
        title = {1: "(i) right", **NAMES, **HIDDEN}[part]
        rules = [
            f"{rule} {' / '.join(str(count[f'{rule} {v}']) for v in VERDICTS)}, alone "
            f"{count[f'{rule} alone']}"
            for rule in ("column", "today")
        ]
        print(
            f"{title}, {name}, {users} users, {count['logs']} logs, {count['stopped']} stopped: "
            f"{'; '.join(rules)} | {said}"
        )
    print(f"D106's check: {sum(results)} of {len(results)} met")


if __name__ == "__main__":
    main()
