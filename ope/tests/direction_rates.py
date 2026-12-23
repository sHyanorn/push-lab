"""The runs of D111, D112, D114 and D115: how often the verdict names the wrong policy where the log
hardly shows one of the two, or holds a handful of rewards or a few large ones, how many right
verdicts the three rules cost where it shows both, and whether the checks are met.

``python ope/tests/direction_rates.py`` prints a line for each cell, committed as
``direction_rates.txt``, and with numbers of parts behind it, those parts alone. It takes about 50
minutes on 4 cores. Every probability is right, a world
and a pair of policies are drawn for each log, and a user has 5 pushes on average. The parts:

1. one policy hardly shown (``hidden``): the sender picks any template at random with probability
   0.01, 0.05 or 0.1 and else its own for the segment, and one policy sends some segments another
   template, which they open more often. The other one is the sender or always sends its templates.
   The policy hardly shown is the target or the current one. With 0.01 also with normal rewards
2. both well shown: the worlds of ``factor_rates``, whose sender is a softmax, with opens that are
   medium or common and with normal rewards, which all differ
3. a handful of rewards, ``FEW``: the worlds of ``factor_rates`` and those of a sender that picks at
   random with 0.1 (``greedy``)
4. a few large rewards: the worlds of part 3 with amounts in 0.5% to 3% of the pushes, whose sizes
   have the tails in ``TAILS``
5. rewards less the cost of a push, ``COSTS``: the worlds of part 3 with amounts in 0.1% to 0.5% of
   the pushes
6. one policy hardly shown in two segments and well in the others (``partly``)

Each log is judged with its contexts as ``segment``, without an outcome model, on one draw of the
resamples, by the rule before D111, by that with D111 alone, with D112 alone and with both, and by
that with D114 too, which is the package's.
"""

import os
import sys
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any

import numpy as np

import factor_rates
from factor_rates import World
from push_lab_ope import estimators as est
from segment_rates import DRAWS, WORKERS

# How often the sender of part 1 picks any template at random, and the kind of reward in ``WELL``
HIDDEN = ((0.01, "medium"), (0.01, "normal"), (0.05, "medium"), (0.1, "medium"))
SIDES = ("target", "current")
# The range of the mean reward, by kind. "amounts" are 0 but for a share of the pushes in this
# range, with lognormal amounts, and "normal" adds normal noise to an open
WELL = {"medium": (0.05, 0.35), "common": (0.6, 0.95), "normal": (0.05, 0.35)}
FEW = {
    "0.1% to 0.5%": (0.001, 0.005),
    "0.5% to 3%": (0.005, 0.03),
    "amounts": (0.005, 0.03),
    "97% to 99.5%": (0.97, 0.995),
}
FAMILIES = ("softmax", "greedy")
# The amounts of part 4: lognormal with this sigma or, for "Pareto", with a tail index of 1.5
TAILS = {"0.8": 0.8, "1.2": 1.2, "1.6": 1.6, "2": 2.0, "2.5": 2.5, "Pareto": 1.5}
# The most that a push costs in part 5, as a share of the mean amount: a template costs half of this
# to all of it, and the amounts are lognormal with a sigma of ``SPREAD``
COSTS = {"0.1%": 0.001, "1%": 0.01}
SPREAD = 0.7
# The users of a cell, the rounds of a user and the logs, by part
SIZES = {
    1: ((100, 5, 2_000), (200, 5, 2_000), (500, 5, 2_000), (1_000, 5, 2_000), (2_000, 5, 2_000)),
    2: ((200, 5, 2_000), (1_000, 5, 2_000), (6_000, 5, 400), (6_000, 20, 400)),
    3: ((200, 5, 2_000), (1_000, 5, 2_000), (5_000, 5, 1_000)),
    4: ((200, 5, 2_000), (1_000, 5, 2_000), (5_000, 5, 2_000), (20_000, 5, 400)),
    5: ((200, 5, 2_000), (1_000, 5, 2_000), (5_000, 5, 2_000)),
    6: ((1_000, 5, 2_000), (3_000, 5, 2_000)),
}
RULES = ("before", "D111", "D112", "both", "D114")
# The first number of every seed; another one tries the script
SEED = 111

# The part, its two kinds, the users, the rounds of a user and the log's number
Task = tuple[int, int, int, int, int, int]


def policies(rng: np.random.Generator, sender: est.FloatArray, own: est.IntArray) -> est.FloatArray:
    """The policy that a second one is compared with: the sender, or its own template always."""
    return sender if rng.random() < 0.5 else np.eye(sender.shape[1])[own]


def rates(rng: np.random.Generator, reward: tuple[float, float], shape: Any) -> est.FloatArray:
    """The mean reward [segment, template]: the templates move its logit by 0.05 to 0.5."""
    base, gain = rng.uniform(*reward), np.exp(rng.uniform(np.log(0.05), np.log(0.5)))
    logit = np.log(base / (1 - base)) + 0.5 * rng.normal(size=(shape[0], 1))
    out: est.FloatArray = 1 / (1 + np.exp(-logit - gain * rng.normal(size=shape)))
    return out


def explore(epsilon: float, own: est.IntArray, templates: int) -> est.FloatArray:
    """A sender that picks any template with probability ``epsilon`` and else its own."""
    return epsilon / templates + (1 - epsilon) * np.eye(templates)[own]


def hidden(rng: np.random.Generator, epsilon: float, side: int) -> World:
    """3 to 12 segments and 3 to 7 templates. Up to half of the segments get from one policy, the
    target or with ``side`` the current one, the template that they open most, where the sender's
    own is one of the others."""
    segments, templates = int(rng.integers(3, 13)), int(rng.integers(3, 8))
    rate = rates(rng, WELL["medium"], (segments, templates))
    best = rate.argmax(axis=1)
    changed = rng.permutation(segments) < rng.integers(1, segments // 2 + 1)
    other = (best + rng.integers(1, templates, segments)) % templates
    own = np.where(changed, other, rng.integers(0, templates, segments))
    sender = explore(epsilon, own, templates)
    pair = [np.eye(templates)[np.where(changed, best, own)], policies(rng, sender, own)]
    share = rng.dirichlet(np.full(segments, 2.0))
    return World(share, np.log(sender), sender, rate, pair[side], pair[1 - side])


def greedy(rng: np.random.Generator, reward: tuple[float, float]) -> World:
    """``hidden`` with an ``epsilon`` of 0.1 and rare rewards, where the policy that differs from
    the sender sends the segments it changes any template, better or worse."""
    segments, templates = int(rng.integers(3, 13)), int(rng.integers(3, 8))
    rate = rates(rng, reward, (segments, templates))
    own = rng.integers(0, templates, segments)
    changed = rng.permutation(segments) < rng.integers(1, segments + 1)
    other = (own + changed * rng.integers(1, templates, segments)) % templates
    sender = explore(0.1, own, templates)
    pair = [np.eye(templates)[other], policies(rng, sender, own)]
    side, share = int(rng.integers(0, 2)), rng.dirichlet(np.full(segments, 2.0))
    return World(share, np.log(sender), sender, rate, pair[side], pair[1 - side])


def partly(rng: np.random.Generator) -> World:
    """3 to 12 segments and 3 to 7 templates. One policy sends each segment one template, which is
    not the one that the sender sends most there. In two segments the sender picks at random with
    0.01 and else its own, and that template is the one they open most; in the others the sender is
    a softmax."""
    segments, templates = int(rng.integers(3, 13)), int(rng.integers(3, 8))
    rate = rates(rng, WELL["medium"], (segments, templates))
    sender = factor_rates.softmax(rng.normal(size=rate.shape))
    own = sender.argmax(axis=1)
    sent = (own + rng.integers(1, templates, segments)) % templates
    sent[:2] = rate[:2].argmax(axis=1)
    own[:2] = (sent[:2] + rng.integers(1, templates, 2)) % templates
    sender[:2] = explore(0.01, own[:2], templates)
    pair = [np.eye(templates)[sent], policies(rng, sender, own)]
    side, share = int(rng.integers(0, 2)), rng.dirichlet(np.full(segments, 2.0))
    return World(share, np.log(sender), sender, rate, pair[side], pair[1 - side])


def amounts(rng: np.random.Generator, tail: str, size: int) -> est.FloatArray:
    """The size of each purchase, with a median of about 20 and one of ``TAILS``."""
    if tail == "Pareto":
        out: est.FloatArray = 12.6 * (1 + rng.pareto(TAILS[tail], size))
    else:
        out = np.exp(rng.normal(3.0, TAILS[tail], size))
    return out.round(2)


def drawn(task: Task) -> tuple[est.Logged, bool]:
    """The log of a task and whether the target is better. A quarter of the logs of parts 2 to 6
    keep one draw per user."""
    part, kind, other, users, rounds, r = task
    rng, kept = np.random.default_rng([SEED, *task]), r % 4 == 3
    if part == 1:
        (epsilon, reward), kept = HIDDEN[kind // 2], bool(other)
        w = hidden(rng, epsilon, kind % 2)
    elif part == 6:
        reward, w = "medium", partly(rng)
    else:
        few = {4: "amounts", 5: "0.1% to 0.5%"}.get(part)
        kinds = {few: FEW[few]} if few else WELL if part == 2 else FEW
        reward, mean = list(kinds.items())[0 if few else kind]
        # ``world`` takes the range of the mean reward by its name
        factor_rates.REWARDS[reward] = mean
        w = greedy(rng, mean) if other else factor_rates.world(rng, reward)
    user, x, a, value = factor_rates.draw(rng, w, users, rounds, kept)
    if part == 4:
        value = value * amounts(rng, list(TAILS)[kind], len(a))
    elif reward == "amounts":
        value = value * np.exp(rng.normal(3.0, 0.8, len(a))).round(2)
    elif reward == "normal":
        value = value + rng.normal(size=len(a))
    weight, current, p = factor_rates.written(rng, w, x, a, "none", 0.0)
    if part == 5:
        amount = np.exp(3.0 + SPREAD**2 / 2)
        cost = amount * list(COSTS.values())[kind] * rng.uniform(0.5, 1.0, w.rate.shape[1])
        value = value * np.exp(rng.normal(3.0, SPREAD, len(a))).round(2) - cost[a]
        # The value of a push, for the policy that is the better one
        w = replace(w, rate=w.rate * amount - cost)
    return est.Logged(value, weight, None, None, user, current, segment=x, propensity=p), w.better()


def large_ones_missing(log: est.Logged, worse: bool) -> bool:
    """D114's rule from the rounds, for a direction that calls the target worse or with ``worse``
    False better."""
    assert log.current_weight is not None
    apart, away = log.weight - log.current_weight, log.reward - log.usual()
    loser, winner = np.maximum(apart, 0), np.maximum(-apart, 0)
    if not worse:
        loser, winner = winner, loser
    if est.effective_size(loser) >= est.effective_size(winner):
        return False
    share = est.effective_size(np.abs(away)) / (away != 0).sum()
    user = np.bincount(np.unique(log.cluster, return_inverse=True)[1], weights=apart * away)
    squares = max(((apart * away) ** 2).sum(), (user**2).sum())
    return bool(share < 1 - 1e-9 and np.abs(apart * away).sum() ** 2 / squares * share < 20)


def judged(log: est.Logged, better: bool, seed: int) -> list[str]:
    """What a log adds to the counts of its cell: the verdict of each of ``RULES``."""
    data = log.clusters()
    assert data.current is not None
    out: Any = est.evaluate(data, seed=seed)
    size, rewarded = est._apart(data, data.current)
    differences = [out["estimates"][name]["difference"] for name in ("IPS", "SNIPS")]
    sides = [int((d["ci_low"] or 0) > 0) - int((d["ci_high"] or 0) < 0) for d in differences]
    warned = any(not w.startswith(factor_rates.OPPOSITE) for w in _warnings(out))
    before = factor_rates._read(sides, warned or sides[0] * sides[1] < 0)
    found = []
    both = min(size / 50, rewarded / 20) < 1
    right, wrong = ("target_better", "target_worse")[:: 1 if better else -1]
    said = {right: "right", wrong: "wrong"}
    large = before in said and large_ones_missing(log, before == "target_worse")
    for few in (False, size < 50, rewarded < 20, both, both or large):
        found.append("cannot_tell" if few and not warned else before)
    if found[4] != out["verdict"] or found[4] not in (before, "cannot_tell"):
        raise ValueError(f"the package says {out['verdict']} and not {found[4]}, before {before}")
    marks = [f"log {rule} {said.get(v, v)}" for rule, v in zip(RULES, found, strict=True)]
    # What D112 takes of what D111 leaves
    marks += ["further"] * (found[1] in said and found[3] not in said)
    # What D114 takes of what both leave
    return marks + ["large"] * (found[3] in said and found[4] not in said)


def _warnings(out: Any) -> list[str]:
    return [w for w in out.get("warning", "").split("; ") if w]


def run(task: Task) -> tuple[Task, list[str]]:
    log, better = drawn(task)
    try:
        return task, judged(log, better, task[-1])
    except ValueError as e:
        if "never chooses a logged action" not in str(e):
            raise
        return task, ["stopped"]


def tasks(parts: list[int]) -> Iterator[Task]:
    """Every log of ``parts``, the largest first."""
    kinds = {
        1: [(k, kept) for k in range(2 * len(HIDDEN)) for kept in (0, 1)],
        2: [(k, 0) for k in range(len(WELL))],
        3: [(k, family) for k in range(len(FEW)) for family in (0, 1)],
        4: [(k, family) for k in range(len(TAILS)) for family in (0, 1)],
        5: [(k, family) for k in range(len(COSTS)) for family in (0, 1)],
        6: [(0, 0)],
    }
    cells = [(p, *k, *size) for p in parts for k in kinds[p] for size in SIZES[p]]
    for *cell, logs in sorted(cells, key=lambda c: -c[3] * c[4]):
        yield from ((*cell, r) for r in range(logs))  # type: ignore[misc]


def asked(task: Task, count: Counter[str]) -> list[tuple[str, str, bool]]:
    """What the criteria of D111 to D115 ask of a cell and whether its counts meet it."""
    part, kind, other, users, rounds, _ = task
    logs = next(n for u, m, n in SIZES[part] if (u, m) == (users, rounds))
    out, most = [], logs // 40
    if part == 1 and HIDDEN[kind // 2][0] == 0.01:
        out.append(("D111", f"wrong <= {most}", count["log D111 wrong"] <= most))
    # Normal rewards all differ and are no handful, and 5,000 users have one of the rarest alone
    handful = part == 1 and HIDDEN[kind // 2][1] != "normal"
    if handful or (part == 3 and (users < 5_000 or kind == 0)):
        out.append(("D112", f"wrong <= {most}", count["log D112 wrong"] <= most))
    if part == 4:
        out.append(("D114", f"wrong <= {most}", count["log D114 wrong"] <= most))
    if part == 5:
        out.append(("D115", f"wrong <= {most}", count["log D114 wrong"] <= most))
    # Beside D112, where both policies are well shown
    if (part == 2 and users >= 1_000) or (part == 4 and (kind, other, users) == (0, 0, 5_000)):
        least = 0.95 * count["log both right"]
        out.append(("D114", f"right >= {least:.1f}", count["log D114 right"] >= least))
    if part != 2:
        return out
    if users >= 1_000:
        least = 0.95 * count["log before right"]
        for rule in ("D111", "D112"):
            met = count[f"log {rule} right"] >= least
            out.append((rule, f"right >= {least:.1f}", met))
    if list(WELL)[kind] == "normal":
        out.append(("D112", "further = 0", count["further"] == 0))
    return out


def title(task: Task) -> str:
    """The cell's name in the output."""
    part, kind, other, users, rounds, _ = task
    if part == 1:
        epsilon, reward = HIDDEN[kind // 2]
        name = f"hidden, {SIDES[kind % 2]}, epsilon {epsilon}, {DRAWS[other]}, rewards {reward}"
    elif part == 4:
        name = f"{FAMILIES[other]}, amounts, tail {list(TAILS)[kind]}"
    elif part == 5:
        name = f"{FAMILIES[other]}, amounts less a cost of up to {list(COSTS)[kind]}"
    elif part == 6:
        name = "one policy hardly shown in two segments, all segments differ"
    else:
        name = f"{FAMILIES[other]}, rewards {list(WELL if part == 2 else FEW)[kind]}"
    return f"({part}) {name}, {users:,} users x {rounds}"


def main() -> None:
    # One thread to a worker, read by the numpy that each worker imports
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    parts = [int(part) for part in sys.argv[1:]] or list(SIZES)
    totals: dict[Task, Counter[str]] = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for task, marks in pool.map(run, tasks(parts), chunksize=16):
            totals.setdefault((*task[:5], 0), Counter()).update(["logs", *marks])
    print("counts: wrong / right / cannot_tell / unreadable under each rule; further: a direction")
    print("that D111 leaves and D112 takes; large: one that both leave and D114 takes")
    results: dict[str, list[bool]] = {"D111": [], "D112": [], "D114": [], "D115": []}
    for cell in sorted(totals):
        count, checks = totals[cell], asked(cell, totals[cell])
        for decision, _, met in checks:
            results[decision].append(met)
        said = ", ".join(f"{d} {text}: {'met' if met else 'NOT MET'}" for d, text, met in checks)
        rules = "; ".join(
            f"{rule} {' / '.join(str(count[f'log {rule} {v}']) for v in SAID)}" for rule in RULES
        )
        stopped = f", {count['stopped']} stopped" * (count["stopped"] > 0)
        print(
            f"{title(cell)}, {count['logs']} logs{stopped} | {rules}; further {count['further']}, "
            f"large {count['large']} | "
            f"{said or 'reported'}"
        )
    for decision, met_ in results.items():
        if met_:
            print(f"{decision}'s check: {sum(met_)} of {len(met_)} met")


SAID = ("wrong", "right", "cannot_tell", "unreadable")


if __name__ == "__main__":
    main()
