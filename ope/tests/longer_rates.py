"""The runs of D118 and D122: how often a log that lacks something for a direction needs about as
much more as its counts say, and how often it still falls short at the length that ``reason`` gives.

``python ope/tests/longer_rates.py`` prints a line for each cell, committed as ``longer_rates.txt``.
It takes about 6 minutes on 4 cores. Every probability is right, and a world and a pair of policies
are drawn for each log, as in ``direction_rates``. Of each log that the counts of D111, D112 and
D114 stop, the script takes the number of D118's text, "about 5 times as much log", which ``lacks``
gives, and makes the log longer, with more users of the same world. The number is right within a
factor of two when a log half that long still lacks something and one twice as long does not, for
the side of 0 on which the difference intervals of the first log lie. Where a few large rewards stop
the direction D118's text says "at least", which is right when a log nine tenths as long as that
still lacks something.

D122 changed the text: the number is a quarter higher, ``SPARE``, and with other rewards of
different sizes "about" goes with a word that it can take far more. The last lines, which no check
reads, give the logs that still lack something at the length that the counts ask for, at nine tenths
of the length that ``reason`` gives, at that length and at twice that length.
"""

import os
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


def run(task: Task) -> tuple[Task, str, list[str]]:
    """What the number of D118's text is worth for the log, and what it adds to the counts of
    D122."""
    world = drawn_world(task)
    data = longer(task, world, 1)
    try:
        out: Any = est.evaluate(data, seed=task[-1])
    except ValueError as e:
        if "never chooses a logged action" not in str(e):
            raise
        return task, "stopped", []
    if "lacks" not in out:
        return task, "no count", []
    side = -1 if "leans to target_worse" in out["reason"] else 0
    side = side or int("leans to target_better" in out["reason"])
    times = max(x["needed"] / max(x["count"], 1e-9) for x in out["lacks"].values())
    least = "rewards_by_size" in out["lacks"]
    return task, _worth(task, world, side, times, least), _short(task, world, side, times, least)


def _worth(task: Task, world: factor_rates.World, side: int, times: float, least: bool) -> str:
    """What D118 asks of its text."""
    if times > 100 and not least:
        return "no number"
    # As the text rounds it
    times = max(round(times, 1), 1.1) if times < 3 else round(times, -1 if times >= 20 else 0)
    if (1 if least else 2) * times > MOST:
        return "too long to draw"
    if least:
        # The first log lacks something, so a shorter one is not drawn
        short = max(0.9 * times, 1.0)
        return "least" if lacks(longer(task, world, short), side) else "not least"
    if lacks(longer(task, world, 2 * times), side):
        return "needs more"
    if times > 2 and not lacks(longer(task, world, times / 2), side):
        return "needs less"
    return "right"


def _short(
    task: Task, world: factor_rates.World, side: int, times: float, least: bool
) -> list[str]:
    """The kind of the log's rewards and each of ``LENGTHS`` at which it still lacks something."""
    if max(LENGTHS) * times > MOST:
        return []
    data = longer(task, world, 1)
    kind = KINDS[0] if est._alike(data) else KINDS[1 if least else 2]
    found = [x for x in LENGTHS if lacks(longer(task, world, max(x * times, 1)), side)]
    return [kind, *(f"{kind} {x}" for x in found)]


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
    short: Counter[str] = Counter()
    with ProcessPoolExecutor(WORKERS) as pool:
        for task, mark, still in pool.map(run, tasks, chunksize=4):
            totals.setdefault(task[:2], Counter())[mark] += 1
            short.update(still)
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
    lengths = ", ".join(f"{x:g}" for x in LENGTHS)
    print(f"D122, logs that still lack something at {lengths} times the length the counts ask for")
    for name in KINDS:
        logs = short[name]
        counts = " / ".join(f"{short[f'{name} {x}']}" for x in LENGTHS)
        shares = " / ".join(f"{short[f'{name} {x}'] / logs:.0%}" for x in LENGTHS)
        print(f"{name}, {logs} logs | {counts} | {shares}")


def asked(count: Counter[str], marks: tuple[str, ...], share: float) -> tuple[str, bool]:
    """Whether the first of ``marks`` has at least this ``share`` of them."""
    found, logs = count[marks[0]], sum(count[mark] for mark in marks)
    met = found >= share * logs
    return f"true >= {share * logs:.1f}: {'met' if met else 'NOT MET'}", met


KINDS = (
    "rewards of one size",
    "of different sizes, too few by size",
    "of different sizes, enough by size or not asked",
)
LENGTHS = (1, 0.9 * est.SPARE, est.SPARE, 2 * est.SPARE)
ABOUT, LEAST = ("right", "needs more", "needs less"), ("least", "not least")


def _counts(count: Counter[str], marks: tuple[str, ...]) -> str:
    return " / ".join(str(count[mark]) for mark in marks)


if __name__ == "__main__":
    main()
