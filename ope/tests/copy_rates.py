"""The runs of D123: how often the warning on copied rewards comes in logs without copies, how often
where a join repeated the rounds with a purchase, and whether the check is met.

``python ope/tests/copy_rates.py`` prints a line for each cell, committed as ``copy_rates.txt``, and
with numbers of parts behind it, those parts alone. It takes about 25 minutes on 4 cores, most of
them for part 2. Every probability is right. The parts:

1. logs of one row per push, ``world``: rewards of ``REWARDS`` in the forms of ``FORMS``
2. the logs of ``direction_rates`` whose rewards are amounts, with the seeds of its own runs
3. joined logs: each purchase of the pushes that ``SIDES`` names stands in as many rows as its order
   has lines, 1 and a Poisson number, 1.5, 2 or 5 on average. Read are the logs whose verdict
   without the warning is a direction that the same log had not before the join
4. logs without copies that the rule can take for joined ones, and joined ones that it cannot see
"""

import os
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

import direction_rates
from push_lab_ope import estimators as est
from segment_rates import WORKERS

# What a round with a reward brings. "cents": a lognormal amount; "list": one of three prices;
# "own": one of four, the same at each purchase of a user; "template": one for each template;
# "sale": "own" in a log where a fifth of the days bring five times the purchases; "opens": 1, and 5
# in one of ten; "counts": 1 and a Poisson number; "habit": a number of days that a user nearly
# always repeats; "costs": "cents" less a cost for each template
REWARDS = ("cents", "list", "own", "template", "sale", "opens", "counts", "habit", "costs")
# How a log of part 1 is written. "moves": the segment follows the user's last rewards; "credit": a
# purchase also counts for the two pushes before it; "day": a cluster is a segment and a day
FORMS = ("time", "user", "kept", "day", "small", "moves", "credit")
SIDES = ("more", "fewer", "all")
LINES = (1.5, 2.0, 5.0)
# The users and pushes of the logs of part 3
SIZES = ((20_000, 1), (6_000, 3), (3_000, 10))
# Part 4: the form and whether a join wrote its purchases 3 times on average
SILENT = (
    ("no segment", False),
    ("moves, no segment", False),
    ("by template", False),
    ("by reward", False),
    ("kept", True),
    ("time", True),
)
RIGHT, JOINED, OTHER = 1_000, 100, 500
# The first number of every seed; another one tries the script
SEED = 123

# The part, the numbers of its kinds and the log's number
Task = tuple[int, int, int, int, int]


@dataclass(frozen=True)
class Rows:
    """A log in the order of its rows: a push to a user, its segment, template, day, probability and
    reward, and the weights of the two policies."""

    user: est.IntArray
    segment: est.IntArray
    template: est.IntArray
    day: est.IntArray
    propensity: est.FloatArray
    reward: est.FloatArray
    target: est.FloatArray
    current: est.FloatArray

    def take(self, rows: est.IntArray) -> "Rows":
        return Rows(*(getattr(self, name)[rows] for name in self.__dataclass_fields__))

    def log(self, segment: bool = True, cluster: est.IntArray | None = None) -> est.Logged:
        return est.Logged(
            self.reward,
            self.target,
            None,
            None,
            self.user if cluster is None else cluster,
            self.current,
            segment=self.segment if segment else None,
            propensity=self.propensity,
        )


def world(
    rng: np.random.Generator, reward: str, users: int, pushes: est.IntArray, form: str, most: float
) -> Rows:
    """A log in the order of time. 1 to 5 segments and 2 to 5 templates, a sender that picks alike,
    by a softmax or its own template in 90%, a target that sends each segment one template, and as
    the current policy the sender or its own template. A round has a reward in up to ``most`` of the
    pushes of a segment, a few users have most of them, and those with more pushes have more."""
    segments, templates = int(rng.integers(1, 6)), int(rng.integers(2, 6))
    segments = 3 if form.startswith("moves") else segments
    sender = np.exp(rng.normal(size=(segments, templates)) * rng.integers(0, 2))
    sender /= sender.sum(axis=1, keepdims=True)
    if rng.random() < 1 / 3:
        own = np.eye(templates)[rng.integers(0, templates, segments)]
        sender = 0.1 / templates + 0.9 * own
    rate = rng.uniform(most / 10, most, (segments, 1)) * np.exp(
        0.4 * rng.normal(size=(segments, templates))
    )
    shape = rng.uniform(0.5, 4)
    often = rng.gamma(shape, 1 / shape, users) * (pushes / pushes.mean()) ** 0.7
    home = rng.choice(segments, users, p=rng.dirichlet(np.full(segments, 2.0)))
    first, prices = rng.random(users), rng.choice([9.99, 14.99, 24.99, 39.99], users)
    steady = np.where(rng.random(users) < most, rng.integers(1, 8, users), 0)
    sigma, busy = rng.choice([0.8, 1.2, 1.6]), np.zeros(users)
    cost = rng.uniform(0.5, 1.0, templates).round(2)
    days: list[list[Any]] = []
    for day in range(int(pushes.max())):
        u = np.flatnonzero(pushes > day)
        s = (1 * (busy > 0.1) + (busy > 0.5))[u] if form.startswith("moves") else home[u]
        draw = first[u] if form.startswith("kept") else rng.random(len(u))
        a = (draw[:, None] > sender[s].cumsum(axis=1)[:, :-1]).sum(axis=1)
        chance = rate[s, a] * often[u]
        if reward == "sale":
            chance = chance * (5 if rng.random() < 0.2 else 1)
        x = rng.random(len(u)) < np.minimum(chance, 0.95)
        busy *= 0.6
        busy[u] += x
        value = {
            "cents": np.exp(rng.normal(3.0, sigma, len(u))).round(2),
            "list": rng.choice([9.99, 14.99, 29.99], len(u), p=[0.5, 0.3, 0.2]),
            "own": prices[u],
            "template": np.array([4.99, 9.99, 19.99, 29.99, 49.99])[a],
            "opens": np.where(rng.random(len(u)) < 0.1, 5.0, 1.0),
            "counts": 1.0 + rng.poisson(0.5, len(u)),
        }.get({"sale": "own", "costs": "cents"}.get(reward, reward), np.zeros(len(u)))
        r = x * value
        if reward == "habit":
            r = np.where(rng.random(len(u)) < 0.9, steady[u], rng.integers(0, 8, len(u))) * 1.0
        elif reward == "costs":
            r = (r - cost[a]).round(2)
        if form == "credit":
            for back in days[-2:]:
                # The rows of these users come first in the rows of an earlier day
                earlier = back[5][np.searchsorted(back[0], u)]
                counts = (r > 0) & (earlier <= 0) & (rng.random(len(u)) < 0.8)
                back[5][np.searchsorted(back[0], u[counts])] = r[counts]
        days.append([u, s, a, np.full(len(u), day), sender[s, a], r])
    u, s, a, at, p, r = (np.concatenate(column) for column in zip(*days, strict=True))
    target = (a == rng.integers(0, templates, segments)[s]) / p
    current = np.ones(len(p)) if rng.random() < 0.5 else (a == sender.argmax(axis=1)[s]) / p
    return Rows(u, s, a, at, p, r, target, current)


def joined(rng: np.random.Generator, rows: Rows, side: str, lines: float) -> Rows:
    """``rows`` with a row for each line of an order, in no order among the pushes of a day."""
    apart = rows.target - rows.current
    on = {"more": apart > 0, "fewer": apart < 0, "all": apart == apart}[side] & (rows.reward > 0)
    times = np.where(on, 1 + rng.poisson(lines - 1, len(on)), 1)
    out = rows.take(np.repeat(np.arange(len(on)), times))
    return out.take(np.lexsort((rng.random(len(out.day)), out.day)))


def written(rng: np.random.Generator, task: Task) -> est.Logged:
    """The log of a task of parts 1, 2 and 4."""
    part, kind, form, size, _ = task
    if part == 2:
        # The seeds of its own runs, and a task without the rounds of a user
        users, rounds, _ = direction_rates.SIZES[kind][size]
        name = (kind, form // 2, form % 2, users, rounds, task[-1])
        return direction_rates.drawn(name)["log"][0]
    reward, name_ = REWARDS[kind], FORMS[form] if part == 1 else SILENT[form][0]
    users = 100 if name_ == "small" else 1_000
    pushes = np.full(users, 5)
    if name_ not in ("small", "kept"):
        pushes = np.clip(rng.lognormal(1.2, 1.0, users).round(), 1, 30).astype(np.int64)
    most = 0.35 if reward in ("opens", "counts", "habit") else 0.06
    rows = world(rng, reward, users, pushes, name_, most)
    if part == 4 and SILENT[form][1]:
        rows = joined(rng, rows, "all", 3.0)
    if name_ in ("user", "by template", "by reward"):
        keys = {"user": rows.day, "by template": rows.template, "by reward": rows.reward}
        rows = rows.take(np.lexsort((rows.day, keys[name_], rows.user)))
    cluster = rows.day * 5 + rows.segment if name_ == "day" else None
    return rows.log("no segment" not in name_, cluster)


def run(task: Task) -> tuple[Task, str]:
    part, kind, form, size, r = task
    rng = np.random.default_rng([SEED, *task])
    if part != 3:
        # The warning rests on ``copies`` alone and on no resample
        data = replace(est.Clusters(np.zeros((1, 5)), 0, 0, 0), copies=written(rng, task).copies())
        return task, "warned" if est._copied(data) else "silent"
    users, pushes = SIZES[size]
    reward = ("cents", "list")[r % 2]
    rows = world(rng, reward, users, np.full(users, pushes), "time", 0.06)
    after = joined(rng, rows, SIDES[kind], LINES[form]).log()
    try:
        before = est.evaluate(rows.log(), 200, r)["verdict"]
        clusters = after.clusters()
        verdict = est.evaluate(replace(clusters, copies=None), 200, r)["verdict"]
    except ValueError as e:
        if "never chooses a logged action" not in str(e):
            raise
        return task, "stopped"
    if verdict not in ("target_better", "target_worse") or verdict == before:
        return task, "other"
    return task, "warned" if est._copied(clusters) else "silent"


def tasks(parts: list[int]) -> Iterator[Task]:
    if 1 in parts:
        for kind in range(len(REWARDS)):
            for form in range(len(FORMS)):
                yield from ((1, kind, form, 0, r) for r in range(RIGHT))
    if 3 in parts:
        for kind in range(len(SIDES)):
            for form in range(len(LINES)):
                for size in range(len(SIZES)):
                    yield from ((3, kind, form, size, r) for r in range(JOINED))
    if 4 in parts:
        for form in range(len(SILENT)):
            for kind in range(len(REWARDS)):
                yield from ((4, kind, form, 0, r) for r in range(OTHER))
    if 2 in parts:
        # Rewards that are 0 or 1, or all differ, cannot bring the warning
        for part, kinds in AMOUNTS.items():
            for size, (_, _, logs) in enumerate(direction_rates.SIZES[part]):
                for form in kinds:
                    yield from ((2, part, form, size, r) for r in range(logs))


# The parts of ``direction_rates`` with amounts, and twice the kind plus the family of their cells
AMOUNTS: dict[int, list[int]] = {
    3: [4, 5],
    4: list(range(2 * len(direction_rates.TAILS))),
    5: list(range(2 * len(direction_rates.COSTS))),
    7: list(range(0, 2 * len(direction_rates.TEAMS), 2)),
    8: list(range(0, 2 * len(direction_rates.SHAPED), 2)),
    9: list(range(0, 2 * len(direction_rates.SIGMAS), 2)),
    10: list(range(0, 2 * len(direction_rates.BETTER), 2)),
    11: list(range(0, 2 * len(direction_rates.EQUAL), 2)),
    12: list(range(0, 2 * len(direction_rates.LONGER), 2)),
}


def main() -> None:
    # One thread to a worker, read by the numpy that each worker imports
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    parts = [int(part) for part in sys.argv[1:]] or [1, 2, 3, 4]
    totals: dict[tuple[int, int, int, int], Counter[str]] = defaultdict(Counter)
    with ProcessPoolExecutor(WORKERS) as pool:
        for task, mark in pool.map(run, tasks(parts), chunksize=16):
            # A line for each part of ``direction_rates``
            cell = (task[0], task[1], 0, 0) if task[0] == 2 else task[:4]
            totals[cell][mark] += 1
    checks, seen = [], Counter[str]()
    for (part, kind, form, size), count in sorted(totals.items()):
        logs, warned = count.total(), count["warned"]
        if part == 1:
            met = warned <= 1
            name = f"no copies, {REWARDS[kind]}, {FORMS[form]}"
            said = f"warned <= 1: {'met' if met else 'NOT MET'}"
        elif part == 2:
            met = warned == 0
            name = f"the logs of part {kind} of direction_rates"
            said = f"warned = 0: {'met' if met else 'NOT MET'}"
        elif part == 3:
            users, pushes = SIZES[size]
            name = f"joined, {SIDES[kind]}, {LINES[form]} lines, {users:,} users x {pushes}"
            turned = warned + count["silent"]
            seen.update({"warned": warned, "turned": turned})
            met = turned < 20 or warned >= 0.8 * turned
            said = f"{turned} with a new direction"
            said += f", warned >= 80%: {'met' if met else 'NOT MET'}" * (turned >= 20)
        else:
            name, copied = SILENT[form]
            name = f"{'joined, 3 lines' if copied else 'no copies'}, {REWARDS[kind]}, {name}"
            met, said = True, "reported"
        checks += [met] * (part in (1, 2) or (part == 3 and "met" in said.lower()))
        print(f"({part}) {name}, {logs:,} logs | {warned} warned | {said}")
    if seen["turned"]:
        met = seen["warned"] >= 0.95 * seen["turned"]
        checks.append(met)
        print(
            f"(3) all joined logs with a new direction: {seen['warned']} of {seen['turned']} warned"
            f" | warned >= 95%: {'met' if met else 'NOT MET'}"
        )
    print(f"D123's check: {sum(checks)} of {len(checks)} met")


if __name__ == "__main__":
    main()
