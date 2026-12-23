"""The runs of D118: how often a log that lacks something for a direction needs about as much more
as its ``reason`` says.

``python ope/tests/longer_rates.py`` prints a line for each cell, committed as ``longer_rates.txt``.
It takes about 4 minutes on 4 cores. Every probability is right, and a world and a pair of policies
are drawn for each log, as in ``direction_rates``. Of each log that the counts of D111, D112 and
D117 stop, the script reads the number in "about 5 times as much log" and makes the log longer,
with more users of the same world. The number is right within a factor of two when a log half that
long still lacks something and one twice as long does not, for the side of 0 on which the difference
intervals of the first log lie. Where a few large rewards stop the direction the reason says "at
least", which is right when a log nine tenths as long as that still lacks something.
"""

import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

import direction_rates
import factor_rates
from push_lab_ope import estimators as est
from segment_rates import WORKERS

# The worlds of a cell and its reward: the kind of ``direction_rates.FEW`` or a tail of its amounts
CELLS = (
    ("softmax", "0.1% to 0.5%"),
    ("softmax", "0.5% to 3%"),
    ("softmax", "tail 0.8"),
    ("softmax", "tail 1.2"),
    ("softmax", "tail 1.6"),
    ("softmax", "tail 2"),
    ("greedy", "0.5% to 3%"),
    ("greedy", "tail 1.2"),
    ("hidden", "medium"),
)
USERS, ROUNDS = (200, 1_000, 5_000), 5
LOGS = {200: 400, 1_000: 400, 5_000: 200}
# Longer logs than this many times the first are not drawn
MOST = 60
# The first number of every seed; another one tries the script
SEED = 118

Task = tuple[int, int, int]


def users_of(task: Task, world: factor_rates.World, part: int) -> est.Logged:
    """The rounds of the ``part``-th group of as many users as the first log has."""
    kind, users, r = task
    rng = np.random.default_rng([SEED, *task, 1 + part])
    reward = CELLS[kind][1]
    user, x, a, value = factor_rates.draw(rng, world, users, ROUNDS, r % 4 == 3)
    if reward.startswith("tail"):
        value = value * direction_rates.amounts(rng, reward.removeprefix("tail "), len(a))
    weight, current, p = factor_rates.written(rng, world, x, a, "none", 0.0)
    return est.Logged(value, weight, None, None, user + part * users, current, propensity=p)


def drawn_world(task: Task) -> factor_rates.World:
    kind, _, _ = task
    rng = np.random.default_rng([SEED, *task, 0])
    family, reward = CELLS[kind]
    if family == "hidden":
        return direction_rates.hidden(rng, 0.05, int(rng.integers(0, 2)))
    mean = direction_rates.FEW.get(reward, direction_rates.FEW["amounts"])
    factor_rates.REWARDS["few"] = mean
    if family == "greedy":
        return direction_rates.greedy(rng, mean)
    return factor_rates.world(rng, "few")


def longer(task: Task, world: factor_rates.World, times: float) -> est.Clusters:
    """The first log with more users, ``times`` as many in all."""
    parts = [users_of(task, world, part) for part in range(int(np.ceil(times)))]
    names = ("reward", "weight", "cluster", "current_weight", "propensity")
    columns = {name: np.concatenate([getattr(x, name) for x in parts]) for name in names}
    kept = columns["cluster"] < times * task[1]
    columns = {name: values[kept] for name, values in columns.items()}
    return est.Logged(q_logged=None, q_target=None, **columns).clusters()


def lacks(data: est.Clusters, side: int) -> bool:
    assert data.current is not None
    return est._lacks(data, data.current, side) is not None


def run(task: Task) -> tuple[Task, str]:
    """What the number in the log's ``reason`` is worth."""
    world = drawn_world(task)
    data = longer(task, world, 1)
    try:
        out: Any = est.evaluate(data, seed=task[-1])
    except ValueError as e:
        if "never chooses a logged action" not in str(e):
            raise
        return task, "stopped"
    reason = out.get("reason", "")
    if out["verdict"] != "cannot_tell" or "times as much" not in reason:
        return task, "no count"
    found = re.search(r"([Aa]bout|at least) ([\d.]+) times as much", reason)
    if found is None:
        return task, "no number"
    times, least = float(found[2]), found[1] == "at least"
    side = -1 if "leans to target_worse" in reason else int("leans to target_better" in reason)
    if (1 if least else 2) * times > MOST:
        return task, "too long to draw"
    if least:
        # The first log lacks something, so a shorter one is not drawn
        short = max(0.9 * times, 1.0)
        return task, "least" if lacks(longer(task, world, short), side) else "not least"
    if lacks(longer(task, world, 2 * times), side):
        return task, "needs more"
    if times > 2 and not lacks(longer(task, world, times / 2), side):
        return task, "needs less"
    return task, "right"


def main() -> None:
    # One thread to a worker, read by the numpy that each worker imports
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    tasks = [
        (kind, users, r)
        for users in reversed(USERS)
        for kind in range(len(CELLS))
        for r in range(LOGS[users])
    ]
    totals: dict[tuple[int, int], Counter[str]] = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for task, mark in pool.map(run, tasks, chunksize=4):
            totals.setdefault(task[:2], Counter())[mark] += 1
    print('"about": true within a factor of two / the log needs more than twice / less than half')
    print('"at least": true / the log needs less; no number: the reason says more than 100 times')
    every: Counter[str] = Counter()
    checks = []
    for (kind, users), count in sorted(totals.items()):
        every.update(count)
        read = sum(count[mark] for mark in ABOUT) >= 50
        said, met = asked(count, ABOUT, 0.6)
        checks += [met] * read
        print(
            f"{', rewards '.join(CELLS[kind])}, {users:,} users x {ROUNDS}, {count.total()} logs | "
            f"about {_counts(count, ABOUT)}; at least {_counts(count, LEAST)}; "
            f"no number {count['no number']}, too long to draw {count['too long to draw']} | "
            f"{said if read else 'reported'}"
        )
    for name, marks, share in (("about", ABOUT, 0.75), ("at least", LEAST, 0.8)):
        said, met = asked(every, marks, share)
        checks.append(met)
        print(f"all, {name} {_counts(every, marks)} | {said}")
    print(f"D118's check: {sum(checks)} of {len(checks)} met")


def asked(count: Counter[str], marks: tuple[str, ...], share: float) -> tuple[str, bool]:
    """Whether the first of ``marks`` has at least this ``share`` of them."""
    found, logs = count[marks[0]], sum(count[mark] for mark in marks)
    met = found >= share * logs
    return f"true >= {share * logs:.1f}: {'met' if met else 'NOT MET'}", met


ABOUT, LEAST = ("right", "needs more", "needs less"), ("least", "not least")


def _counts(count: Counter[str], marks: tuple[str, ...]) -> str:
    return " / ".join(str(count[mark]) for mark in marks)


if __name__ == "__main__":
    main()
