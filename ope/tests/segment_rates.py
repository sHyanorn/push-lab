"""The runs of D105: how often the warning on a mean weight away from 1 comes out with right
probabilities, whether it catches each fault, and whether D105's check is met.

``python ope/tests/segment_rates.py`` draws the logs of D105 and evaluates each with ``segment`` and
without. The parts, each with its seeds in ``run``:

1. probabilities right, in the worlds of ``right``: two families of senders, a template drawn for
   each push or once per user, 60 to 20,000 users
2. shares of the log as ``propensity`` while the sender picks by segment
3. a template never sent to the active users, and 4. to 10% of the users in D103's second world
5. 1/4 written as 1/3 for one template in one segment, and 7. as 1/5, which is not read
6. shares of the log as ``propensity`` after a change of the sender, with the period as ``segment``

Parts 2 to 7 have five pushes a user and, but for part 4, the segments, opening rates and user
effects of ``verdict_rates``, whose segments 0, 1 and 2 are here new, casual and active users and
whose templates 0, 1 and 2 are the reminder, tips and streak. The current policy wrote the log. They
are evaluated without an outcome model and with the opening rate per segment and template of the
other fold of users, with one push at the overall rate added. For each cell the script prints the
counts of the four verdicts under the package's rule and under D103's, which reads every warning but
the new one, then what D105's criterion asks and whether it holds. It takes about 5 minutes on 4
cores.
"""

import os
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any

import numpy as np

from push_lab_ope import estimators as est
from verdict_rates import BASE, BEST, GAIN, LOGGING, SEGMENTS, VERDICTS, _expit, before

PUSHES = 5
STREAK = np.array([2, 2, 2])
# The sender's probabilities [push of the user, segment, template]
LOGGED = np.tile(LOGGING, (PUSHES, 3, 1))
BY_SEGMENT = np.tile([[0.1, 0.1, 0.8], [0.5, 0.3, 0.2], [0.7, 0.25, 0.05]], (PUSHES, 1, 1))
NO_STREAK = np.tile([[0.5, 0.25, 0.25], [0.5, 0.25, 0.25], [0.75, 0.25, 0.0]], (PUSHES, 1, 1))
CHANGED = np.repeat([[[0.8, 0.1, 0.1]]] * 2 + [[[0.2, 0.4, 0.4]]] * 3, 3, axis=1)
# How much lower the logit of the opening rate is in the last three pushes of part 6
FALL = 1.5
# The sender and the target's template of each segment
FAULTS = {
    2: (BY_SEGMENT, STREAK),
    3: (NO_STREAK, BEST),
    5: (LOGGED, BEST),
    6: (CHANGED, STREAK),
    7: (LOGGED, BEST),
}
NAMES = {
    2: "(ii) shares of the log",
    3: "(iii) never sent",
    4: "(iii) never sent, second world",
    5: "(iv) 1/4 as 1/3 in one segment",
    6: "(v) change of the sender",
    7: "1/4 as 1/5 in one segment",
}
FAMILIES, DRAWS = ("spread", "greedy"), ("free", "kept")
# Each log is evaluated with its segments and without
FORMS = ("segment", "log")
# The logs of a cell by its number of users
RIGHT = {60: 2_000, 200: 2_000, 1_000: 2_000, 5_000: 2_000, 20_000: 1_000}
WRONG = {500: 200, 2_000: 200, 20_000: 100}
# Resamples with right probabilities, on which the new warning does not depend
FEW = est.MIN_SAMPLES
WORKERS = 4

Cell = tuple[str | int, ...]


def right(rng: np.random.Generator, greedy: bool, kept: bool, users: int) -> est.Logged:
    """A log of part 1 with the right probabilities in a world drawn for it."""
    segments = int(rng.integers(2, 13))
    share = rng.dirichlet(np.ones(segments))
    rows = np.arange(segments)
    if greedy:
        templates = int(rng.integers(3, 7))
        epsilon = rng.choice([0.05, 0.1, 0.2])
        best = rng.integers(0, templates, segments)
        sender = np.full((segments, templates), epsilon / templates)
        sender[rows, best] += 1 - epsilon
        sent, other = best.copy(), rng.integers(0, segments)
        sent[other] = (best[other] + rng.integers(1, templates)) % templates
        target = np.eye(templates)[sent]
    else:
        templates = int(rng.integers(2, 7))
        sender = 0.1 / templates + 0.9 * rng.dirichlet(np.ones(templates), segments)
        if rng.random() < 0.5:
            target = np.eye(templates)[rng.integers(0, templates, segments)]
        else:
            target = rng.dirichlet(np.ones(templates), segments)
    current = sender if rng.random() < 0.5 else np.eye(templates)[np.zeros(segments, dtype=int)]
    rate = rng.uniform(0.05, 0.35, (segments, templates))
    pushes = rng.integers(1, 10, users)
    user = np.repeat(np.arange(users), pushes)
    segment = rng.choice(segments, users, p=share)[user]
    u = rng.random(users)[user] if kept else rng.random(len(user))
    a = (u[:, None] > sender.cumsum(axis=1)[segment, :-1]).sum(axis=1)
    p = sender[segment, a]
    opened = (rng.random(len(a)) < rate[segment, a]).astype(np.float64)
    weights = target[segment, a] / p, current[segment, a] / p
    return est.Logged(
        opened, weights[0], None, None, user, weights[1], segment=segment, propensity=p
    )


def wrong(part: int, users: int, r: int) -> dict[str, est.Logged]:
    """Log ``r`` of a fault without an outcome model and with one."""
    rng = np.random.default_rng([105, part, users, r])
    user = np.repeat(np.arange(users), PUSHES)
    rows = np.arange(len(user))
    if part == 4:
        segment = (rng.random(users) < 0.1).astype(np.int64)[user]
        chance = np.array([0.3, 0.0])[segment]
        a = (rng.random(len(user)) < chance).astype(np.int64)
        p, sent = np.where(a == 1, chance, 1 - chance), np.ones(len(a), dtype=np.int64)
        rate = np.array([[0.14, 0.145], [0.30, 0.32]])[segment, a]
    else:
        sender, target = FAULTS[part]
        push = np.tile(np.arange(PUSHES), users)
        segment = rng.choice(3, users, p=SEGMENTS)[user]
        chances = sender[push, segment]
        a = (rng.random(len(user))[:, None] > chances.cumsum(axis=1)[:, :-1]).sum(axis=1)
        p, sent = chances[rows, a], target[segment]
        # The target sends each segment the template that it opens more often
        logit = BASE[segment] + GAIN * (a == sent) + rng.normal(0.0, 1.0, users)[user]
        if part == 6:
            # The period, before or after the change, is the segment of the file
            segment = (push >= 2).astype(np.int64)
            logit = logit - FALL * segment
        rate = _expit(logit)
        if part in (2, 6):
            p = (np.bincount(a) / len(a))[a]
        elif part in (5, 7):
            p = np.where((segment == 2) & (a == 2), 1 / 3 if part == 5 else 1 / 5, p)
    opened = (rng.random(len(a)) < rate).astype(np.float64)
    # The current policy wrote the log
    ones = np.ones(len(a))
    log = est.Logged(opened, (a == sent) / p, None, None, user, ones, segment=segment, propensity=p)
    q = opening_rates(user, segment, a, opened)
    # q_logged stands for q_current
    q_logged, q_target = q[rows, a], q[rows, sent]
    model = replace(log, q_logged=q_logged, q_target=q_target, q_current=q_logged)
    return {"none": log, "cells": model}


def opening_rates(
    user: est.IntArray, segment: est.IntArray, a: est.IntArray, opened: est.FloatArray
) -> est.FloatArray:
    """The outcome model's prediction [push, template] from the users of the other fold."""
    q, pair = np.empty((len(a), 3)), 3 * segment + a
    for fold in (0, 1):
        other = user % 2 != fold
        opens = np.bincount(pair[other], weights=opened[other], minlength=9) + opened[other].mean()
        rate = opens / (np.bincount(pair[other], minlength=9) + 1)
        q[~other] = rate.reshape(3, 3)[segment[~other]]
    return q


def outputs(logs: dict[str, est.Logged], samples: int, seed: int) -> dict[str, tuple[Any, Any]]:
    """The outputs of ``est.evaluate`` for each log with its segments and without, on one draw of
    the resamples for all. For seed 0 they are compared with those of ``est.evaluate``."""
    data = [log.clusters() for log in logs.values()]
    tables = [x.sums for d in data for x in (d, d.current) if x is not None]
    boots = est._resample(tables, samples, seed)
    out = {}
    for i, (name, d) in enumerate(zip(logs, data, strict=True)):
        both = boots[2 * i], boots[2 * i + 1]
        found, whole = (est._summarize(x, *both) for x in (d, replace(d, segments=None)))
        if seed == 0:
            log = logs[name]
            alone = est.evaluate(replace(log, segment=None), samples, seed)
            if (found, whole) != (est.evaluate(log, samples, seed), alone):
                raise ValueError(f"{name}: the shared resamples give another output")
        out[name] = found, whole
    return out


def present(out: Any) -> str:
    """The verdict of D103's rule from an output of the package: it reads every warning but those
    of D105 and D107."""
    warnings = [w for w in out.get("warning", "").split("; ") if w]
    if any(not w.startswith(("the mean weight of ", "too few users got ")) for w in warnings):
        return "unreadable"
    return before({**out, "inconclusive": False, "warning": ""})


def run(cell: tuple[int, ...]) -> dict[Cell, list[str]]:
    """What one log adds to the counts of its cells. ``cell`` is the part, the number of users and
    the log's number, for part 1 after the family and the draws."""
    part, *world, users, r = cell
    if part == 1:
        greedy, kept = world
        rng = np.random.default_rng([105, 1, greedy, kept, users, r])
        log = right(rng, bool(greedy), bool(kept), users)
        try:
            found = outputs({f"{FAMILIES[greedy]}, {DRAWS[kept]}": log}, FEW, r)
        except ValueError as e:
            if "never chooses a logged action" not in str(e):
                raise
            return {(part, f"{FAMILIES[greedy]}, {DRAWS[kept]}", users): ["stopped"]}
    else:
        found = outputs(wrong(part, users, r), est.SAMPLES, r)
    out: dict[Cell, list[str]] = {}
    for name, pair in found.items():
        marks = []
        for form, x in zip(FORMS, pair, strict=True):
            marks += [f"{form} new {x['verdict']}", f"{form} D103 {present(x)}"]
            if x["verdict"] == "unreadable" != present(x):
                marks.append(f"{form} alone")
        out[part, name, users] = marks
    return out


def tasks() -> Iterator[tuple[int, ...]]:
    """Every log of every part, the largest first."""
    every: list[tuple[int, ...]] = [
        (1, greedy, kept, users, r)
        for greedy in (0, 1)
        for kept in (0, 1)
        for users, logs in RIGHT.items()
        for r in range(logs)
    ]
    every += [(p, users, r) for p in NAMES for users, logs in WRONG.items() for r in range(logs)]
    yield from sorted(every, key=lambda task: -task[-2])


def asked(cell: Cell, form: str, count: Counter[str]) -> tuple[str, bool] | None:
    """What D105's criterion asks of a cell with ``segment`` or without and whether it holds, or
    None for what is reported and not read."""
    part, _, users = cell
    if part == 1:
        most = {60: 20, 200: 20, 1_000: 4, 5_000: 4, 20_000: 2}[int(users)]
        return f"alone <= {most}", count[f"{form} alone"] <= most
    if users == 500 or part == 7 or (form == "log" and part not in (3, 4)):
        return None
    least = 99 if users == 20_000 else 198
    if users == 2_000 and (part, form) in ((5, "segment"), (4, "log")):
        least = 180 if part == 5 else 150
    return f"unreadable >= {least}", count[f"{form} new unreadable"] >= least


def main() -> None:
    # One thread to a worker, read by the numpy that each worker imports
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    totals: dict[Cell, Counter[str]] = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for found in pool.map(run, tasks(), chunksize=10):
            for cell, marks in found.items():
                totals.setdefault(cell, Counter()).update(marks)
    print(f"counts: {' / '.join(VERDICTS)}; alone: the new warning and no other")
    results = []
    for cell in sorted(totals):
        part, name, users = cell
        count = totals[cell]
        title = "(i) right" if part == 1 else NAMES[int(part)]
        logs = (RIGHT if part == 1 else WRONG)[int(users)]
        for form in FORMS:
            new, old = ([count[f"{form} {rule} {v}"] for v in VERDICTS] for rule in ("new", "D103"))
            assert sum(new) == sum(old) == logs - count["stopped"]
            check = asked(cell, form, count)
            verdict = "not read"
            if check is not None:
                results.append(check[1])
                verdict = f"{check[0]}: {'met' if check[1] else 'NOT MET'}"
            print(
                f"{title}, {name}, {users} users, {form}: new {' / '.join(map(str, new))}, D103 "
                f"{' / '.join(map(str, old))}, alone {count[f'{form} alone']}, stopped "
                f"{count['stopped']} | {verdict}"
            )
    print(f"D105's check: {sum(results)} of {len(results)} met")


if __name__ == "__main__":
    main()
