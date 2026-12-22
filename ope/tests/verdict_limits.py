"""What the verdict of D103 does not see, and what ``check`` of ``ope/examples/push_log.py`` sees of
it: the counts of D103's additions after its result. None of them was registered.

``python ope/tests/verdict_limits.py`` draws logs of five pushes a user in the world of
``verdict_rates``, whose segments 0, 1 and 2 are here new, casual and active users and whose
templates 0, 1 and 2 are the reminder, tips and streak. Its target is ``TARGET`` of the script, and
``GAIN`` goes to the templates that part names. The current policy wrote the log, so
``current_prob`` is ``propensity`` and ``q_logged`` stands for ``q_current``. The outcome models are
the opening rate of the other fold of users, overall (``constant``), per template (``template``) or
per segment and template (``cells``), each with one push at the overall rate added; ``none`` leaves
them out. Log r of a part draws with ``default_rng([104, part, users, r])`` and has 1,000 resamples
with seed r. The first three parts give the verdicts under D103's rule and under D099's:

1. shares of the log: the sender picks by segment, streak mostly for new users; the target sends
   everyone streak, which has the gain in every segment, and is better; the file states each
   template's share of all pushes as ``propensity``
2. missing overlap: the sender never sends streak to active users, and the file is right; the target
   is ``TARGET``, whose templates have the gain, and is better. The second world has two segments
   with 90% and 10% of the users, who open template 0 with probability 0.14 and 0.30 and template 1
   with 0.145 and 0.32, without user effects; the sender picks template 1 for the first segment with
   probability 0.3 and never for the second, the target sends it to everyone and is better, and the
   seeds have 6 in place of the part
3. weights slightly off: ``target_prob`` times 0.9, with the true rates as the outcome model, in
   part 1's world of ``verdict_rates``; also the logs whose estimate is inconclusive while the
   verdict can be read
4. ``check`` on wrong logs: how many get a line, and the lines of the first. In ``changed`` the
   sender changed after two of the five pushes, alike for every segment, and the log states shares
5. ``check`` on logs whose probabilities are right: how many get a line, each a false alarm, with
   the script's ``BOUND`` and with 4
"""

import os
import runpy
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from push_lab_ope import estimators as est
from verdict_rates import BASE, BEST, GAIN, LOGGING, VERDICTS, _expit, before

SCRIPT = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "push_log.py"))
BOUND = SCRIPT["BOUND"]
PUSHES = 5
# Stands for part 2 in its second world
SECOND = 6
SEGMENTS = ("new", "casual", "active")
TEMPLATES = ("reminder", "tips", "streak", *(f"template {i}" for i in range(3, 20)))
STREAK = np.array([2, 2, 2])
WORKERS = 4

Table = est.FloatArray
Pushes = tuple[est.IntArray, est.IntArray, est.FloatArray, est.FloatArray]

# The sender's probabilities [push of the user, segment, template]
LOGGED = np.tile(LOGGING, (PUSHES, 3, 1))
BY_SEGMENT = np.tile([[0.1, 0.1, 0.8], [0.5, 0.3, 0.2], [0.7, 0.25, 0.05]], (PUSHES, 1, 1))
NO_STREAK = np.tile([[0.5, 0.25, 0.25], [0.5, 0.25, 0.25], [0.75, 0.25, 0.0]], (PUSHES, 1, 1))
RARE = np.tile([0.90, 0.08, 0.02], (PUSHES, 3, 1))
TWENTY = np.full((PUSHES, 3, 20), 0.05)
CHANGED = np.repeat([[[0.8, 0.1, 0.1]]] * 2 + [[[0.2, 0.4, 0.4]]] * 3, 3, axis=1)
DAILY = np.repeat(np.roll(np.tile([0.8, 0.15, 0.05], 2), 1)[None, None, :3], 3, axis=1)
DAILY = np.concatenate([np.roll(DAILY, i, axis=2) for i in range(PUSHES)])


def logits(template: est.IntArray) -> Table:
    """The logit of the opening rate [segment, template] of a user whose effect is 0, with the gain
    for the ``template`` of each segment."""
    out: Table = BASE[:, None] + GAIN * (np.arange(len(TEMPLATES)) == template[:, None])
    return out


def true_rates(template: est.IntArray) -> Table:
    """The mean opening rate [segment, template] over the user effects."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    out: Table = _expit(logits(template)[..., None] + nodes) @ (weights / weights.sum())
    return out


def draw(seed: list[int], sender: Table, best: est.IntArray, once: bool = False) -> Pushes:
    """The segment, the template, the probability and the reward of each push, the pushes of a user
    in a row; ``best`` is the template of each segment that has the gain and ``seed`` holds the
    number of users. With ``once`` a user gets the first template in every push."""
    rng, users = np.random.default_rng(seed), seed[2]
    segment = np.repeat(rng.choice(3, users, p=[0.5, 0.3, 0.2]), PUSHES)
    chances = sender[np.tile(np.arange(PUSHES), users), segment]
    a = (rng.random(len(segment))[:, None] > chances.cumsum(axis=1)[:, :-1]).sum(axis=1)
    if once:
        a = np.repeat(a[::PUSHES], PUSHES)
    effect = np.repeat(rng.normal(0.0, 1.0, users), PUSHES)
    opened = rng.random(len(a)) < _expit(logits(best)[segment, a] + effect)
    return segment, a, chances[np.arange(len(a)), a], opened.astype(np.float64)


def draw_second(seed: list[int]) -> Pushes:
    """``draw`` in the second world of part 2."""
    rng, users = np.random.default_rng(seed), seed[2]
    segment = np.repeat((rng.random(users) < 0.1).astype(np.int64), PUSHES)
    chance = np.array([0.3, 0.0])[segment]
    a = (rng.random(len(segment)) < chance).astype(np.int64)
    rate = np.array([[0.14, 0.145], [0.30, 0.32]])[segment, a]
    opened = (rng.random(len(a)) < rate).astype(np.float64)
    return segment, a, np.where(a == 1, chance, 1 - chance), opened


def shares(a: est.IntArray) -> est.FloatArray:
    """For each push the share of all pushes that its template has."""
    out: est.FloatArray = (np.bincount(a) / len(a))[a]
    return out


def predictions(model: str, segment: est.IntArray, a: est.IntArray, opened: Table) -> Table:
    """The outcome model's q [push, template], from the users of the other fold."""
    pairs = {"constant": 0 * np.arange(9), "template": np.arange(9) % 3, "cells": np.arange(9)}
    key, fold, q = (
        pairs[model].reshape(3, 3),
        np.arange(len(a)) // PUSHES % 2,
        np.empty((len(a), 3)),
    )
    for f in (0, 1):
        other = fold != f
        pair = key[segment[other], a[other]]
        opens = np.bincount(pair, weights=opened[other], minlength=9) + opened[other].mean()
        q[~other] = (opens / (np.bincount(pair, minlength=9) + 1))[key[segment[~other]]]
    return q


def logged(pushes: Pushes, target: est.IntArray, q: Table | None) -> est.Logged:
    """The rounds with the ``target`` template of each segment and a current policy that wrote the
    log."""
    segment, a, p, opened = pushes
    user, rows, sent = np.arange(len(a)) // PUSHES, np.arange(len(a)), target[segment]
    weight, ones = (a == sent) / p, np.ones(len(a))
    if q is None:
        return est.Logged(opened, weight, None, None, user, ones)
    return est.Logged(opened, weight, q[rows, a], q[rows, sent], user, ones, q[rows, a])


def check(segment: est.IntArray, a: est.IntArray, p: est.FloatArray) -> list[str]:
    """The lines of the script for these pushes."""
    columns = zip(segment.tolist(), a.tolist(), p.tolist(), strict=True)
    log = [
        {
            "user": str(i // PUSHES),
            "segment": SEGMENTS[s],
            "template": TEMPLATES[t],
            "probability": repr(x),
        }
        for i, (s, t, x) in enumerate(columns)
    ]
    lines: list[str] = SCRIPT["check"](log)
    return lines


def verdicts(task: tuple[int, int, int]) -> dict[str, tuple[Any, ...]]:
    """Log ``r`` of parts 1 to 3: for each outcome model D103's verdict, D099's, whether the
    estimate is inconclusive and the target's mean weight."""
    part, _, r = task
    target = {1: STREAK, SECOND: np.array([1, 1])}.get(part, BEST)
    if part == SECOND:
        segment, a, p, opened = draw_second([104, *task])
    else:
        sender = {1: BY_SEGMENT, 2: NO_STREAK, 3: LOGGED}[part]
        segment, a, p, opened = draw([104, *task], sender, target)
    pushes = segment, a, shares(a) if part == 1 else p, opened
    logs = {}
    if part == 3:
        log = logged(pushes, target, true_rates(target)[segment])
        logs["true rates"] = replace(log, weight=0.9 * log.weight)
    else:
        for model in ("constant", "template", "cells"):
            logs[model] = logged(pushes, target, predictions(model, segment, a, opened))
        logs["none"] = logged(pushes, target, None)
    out = {}
    for model, log in logs.items():
        found: Any = est.evaluate(log, seed=r)
        weight = found["mean_weight"]["value"]
        out[model] = found["verdict"], before(found), found["inconclusive"], weight
    return out


def lines(task: tuple[str, int, int]) -> list[list[str]]:
    """What ``check`` prints for log ``r`` of a case of part 4 or 5, and for ``changed`` also what
    it prints for the pushes before and after the change on their own, for part 5 also with the
    bound at 4."""
    case, users, r = task
    if case in WRONG:
        sender = {"shares": BY_SEGMENT, "changed": CHANGED, "missing": NO_STREAK}.get(case, LOGGED)
        segment, a, p, _ = draw([104, 4, users, r], sender, BEST)
        if case in ("shares", "changed"):
            p = shares(a)
        elif case == "1/3":
            p = np.full(len(a), 1 / 3)
        out = [check(segment, a, p)]
        if case == "changed":
            late = np.arange(len(a)) % PUSHES >= 2
            out += [check(segment[part], a[part], p[part]) for part in (~late, late)]
        return out
    segment, a, p, _ = draw([104, 5, users, r], RIGHT[case], BEST, once=case == "once")
    out = []
    for bound in (BOUND, 4):
        SCRIPT["check"].__globals__["BOUND"] = bound
        out.append([x for x in check(segment, a, p) if "but the log says" in x])
    SCRIPT["check"].__globals__["BOUND"] = BOUND
    return out


WRONG = ("shares", "1/3", "missing", "changed")
RIGHT = {
    "logged": LOGGED,
    "by segment": BY_SEGMENT,
    "daily": DAILY,
    "rare": RARE,
    "twenty": TWENTY,
    "once": LOGGED,
}


def main() -> None:
    # One thread to a worker, read by the numpy that each worker imports
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    logs = 100
    assert [TEMPLATES.index(SCRIPT["TARGET"][segment]) for segment in SEGMENTS] == BEST.tolist()
    with ProcessPoolExecutor(WORKERS) as pool:
        print(f"verdicts of {logs} logs: {' / '.join(VERDICTS)}")
        second = ((SECOND, 2_000), (SECOND, 8_000))
        for part, users in ((1, 2_000), (1, 20_000), (2, 2_000), *second, (3, 2_000)):
            name = "part 2, second world" if part == SECOND else f"part {part}"
            found = list(pool.map(verdicts, [(part, users, r) for r in range(logs)]))
            for model in found[0]:
                new, old, inconclusive, weights = zip(*(x[model] for x in found), strict=True)
                counts = [" / ".join(str(Counter(x)[v]) for v in VERDICTS) for x in (new, old)]
                read = sum(i and v != "unreadable" for i, v in zip(inconclusive, new, strict=True))
                print(
                    f"{name}, {users} users, {model}: D103 {counts[0]}, D099 {counts[1]}, "
                    f"inconclusive and read {read}, mean weight {min(weights):.3f} to "
                    f"{max(weights):.3f}"
                )
        for case in WRONG:
            said = list(pool.map(lines, [(case, 2_000, r) for r in range(logs)], chunksize=5))
            for i, name in enumerate(("whole log", "before", "after")[: len(said[0])]):
                print(f"part 4, {case}, {name}: {sum(bool(x[i]) for x in said)} of {logs} logs")
                print("".join(f"    {line}\n" for line in said[0][i]), end="")
        for case in RIGHT:
            for users in (120, 300, 2_000) if case == "logged" else (120, 300):
                tasks = [(case, users, r) for r in range(1_000)]
                said = list(pool.map(lines, tasks, chunksize=20))
                found_at = [sum(bool(x[i]) for x in said) for i in (0, 1)]
                print(
                    f"part 5, {case}, {users} users: {found_at[0]} of 1000 logs, {found_at[1]} "
                    "with 4"
                )


if __name__ == "__main__":
    main()
