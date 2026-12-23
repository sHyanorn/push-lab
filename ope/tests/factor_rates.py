"""The runs of D109 and D110: how often a verdict is wrong when the probabilities are a few per cent
off, how many right verdicts the rule costs on logs without a fault, how often the warning on a mean
weight above 1 comes out with right probabilities, and whether the two checks are met.

``python ope/tests/factor_rates.py`` prints a line for each cell, committed as
``factor_rates.txt``. It takes about 45 minutes on 4 cores. The parts:

1. a world, a pair of policies and a perturbation drawn for each log (``world``), without a fault
   and with each of ``FAULTS``, judged on the whole log and with the context as ``segment``
2. the world of D103, where the target is better, and the same logs with the reward 1 - r, where it
   is worse, without a fault and with ``target_prob`` times 0.95 and 1.05
3. probabilities right, in the worlds of ``target_rates``, ``segment_rates`` and ``reach_rates``,
   judged with ``segment`` and without ``propensity_target``

Every log is judged by four rules on the same resamples: that of version 0.3.0, the same with
D109's change, with D110's too, and the package's, which has those of D111, D112 and D114 too. The
checks of D109 and D110 are read from their own rules. The bound of D105 is computed here.
"""

import os
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

import reach_rates
import segment_rates
import target_rates
import verdict_rates
from push_lab_ope import estimators as est
from segment_rates import DRAWS, WORKERS

# The range of the reward's mean, by kind
REWARDS = {"rare": (0.005, 0.03), "medium": (0.05, 0.35), "common": (0.6, 0.95)}
# Users and rounds per user on average
SIZES = ((200, 5), (1_000, 5), (6_000, 5), (6_000, 20))
FAULTS = (
    ("none", 0.0),
    # The probabilities of another model: normal noise on the logits of each context and template
    *(("other model", deviation) for deviation in (0.05, 0.1, 0.15, 0.2, 0.3)),
    # Every probability below this written as this
    ("clipped", 0.05),
    *(("target_prob times", factor) for factor in (0.9, 0.95, 1.05, 1.1)),
    *(("propensity times", factor) for factor in (0.95, 1.05)),
    ("propensity a row off", 1.0),
    ("propensity and target_prob swapped", 0.0),
)
# Reported and not read
GROSS = ("propensity a row off", "propensity and target_prob swapped")
FACTORS = (("none", 0.0), ("target_prob times", 0.95), ("target_prob times", 1.05))
FAMILIES = ("stochastic", "greedy", "explore", "account", "small", "many", "heavy", "follows")
# The logs of a cell of parts 1 and 2, for part 1 of each kind of reward
LOGS = {1: 400, 2: 200}
# The logs of a cell of part 3 by its users, and the most in which the new warning may come alone
RIGHT = {60: (2_000, 20), 200: (2_000, 20), 1_000: (2_000, 4), 5_000: (2_000, 4), 20_000: (500, 1)}
RULES = ("0.3.0", "D109", "D110", "package")
FORMS = ("log", "segment")
OPPOSITE = "the difference intervals lie on opposite sides of 0"
AWAY = "the mean weight of the "
# The first number of every seed; another one tries the script
SEED = 109

Task = tuple[int, int, int, int, int, int]
Cell = tuple[int | str | float, ...]
Marks = dict[Cell, list[str]]


def softmax(x: est.FloatArray) -> est.FloatArray:
    up = np.exp(x - x.max(axis=-1, keepdims=True))
    out: est.FloatArray = up / up.sum(axis=-1, keepdims=True)
    return out


@dataclass(frozen=True)
class World:
    """Contexts by their share of the users, and [context, template] the logits and probabilities of
    the sender, the mean reward and the two policies; the current one is None when it wrote the
    log."""

    share: est.FloatArray
    logits: est.FloatArray
    sender: est.FloatArray
    rate: est.FloatArray
    target: est.FloatArray
    current: est.FloatArray | None

    def better(self) -> bool:
        """Whether the target's true value is the higher one."""
        current = self.sender if self.current is None else self.current
        difference = self.share @ ((self.target - current) * self.rate).sum(axis=1)
        return bool(difference > 0)


def world(rng: np.random.Generator, reward: str) -> World:
    """3 to 30 contexts and 2 to 7 templates. The templates move the logit of the mean reward by
    ``gain``, 0.02 to 0.5, so many pairs of policies are close. The target follows a guess at the
    rates that is right in part: the best template by it, probabilities that rise with it, or the
    sender moved a part of the way to the best. The current policy is the sender in 6 of 10 worlds,
    else template 0 for everyone or another sender."""
    contexts, templates = int(rng.integers(3, 31)), int(rng.integers(2, 8))
    shape = contexts, templates
    logits = rng.uniform(0.3, 1.5) * rng.normal(size=shape)
    base = rng.uniform(*REWARDS[reward])
    gain = np.exp(rng.uniform(np.log(0.02), np.log(0.5)))
    logit = np.log(base / (1 - base)) + 0.4 * rng.normal(size=(contexts, 1))
    logit = logit + gain * (0.5 * rng.normal(size=(1, templates)) + rng.normal(size=shape))
    guess = logit + rng.uniform(0.2, 2.0) * gain * rng.normal(size=shape)
    best = np.eye(templates)[guess.argmax(axis=1)]
    sender, kind = softmax(logits), rng.integers(0, 3)
    if kind == 0:
        target = best
    elif kind == 1:
        target = softmax(rng.uniform(0.5, 3.0) / gain * guess)
    else:
        part = rng.uniform(0.1, 0.9)
        target = (1 - part) * sender + part * best
    chosen, current = rng.random(), None
    if chosen > 0.8:
        current = np.eye(templates)[np.zeros(contexts, dtype=np.int64)]
    elif chosen > 0.6:
        current = softmax(rng.normal(size=shape))
    share = rng.dirichlet(np.full(contexts, 2.0))
    rate: est.FloatArray = 1 / (1 + np.exp(-logit))
    return World(share, logits, sender, rate, target, current)


def draw(
    rng: np.random.Generator, w: World, users: int, rounds: int, kept: bool
) -> tuple[est.IntArray, est.IntArray, est.IntArray, est.FloatArray]:
    """Each round's user, context, template and reward. A user has 1 to 2 ``rounds`` - 1 rounds in
    one context, and the template is drawn for each or once per user. Half of the users have the
    rarer of the two outcomes 1.5 times as often as the others' average and half 0.5 times, which
    leaves the means as they are."""
    user = np.repeat(np.arange(users), rng.integers(1, 2 * rounds, users))
    x = rng.choice(len(w.share), users, p=w.share)[user]
    u = rng.random(users)[user] if kept else rng.random(len(user))
    a = (u[:, None] > w.sender.cumsum(axis=1)[x, :-1]).sum(axis=1)
    rate, factor = w.rate[x, a], rng.choice([0.5, 1.5], users)[user]
    chance = np.where(rate <= 0.5, rate * factor, 1 - (1 - rate) * factor)
    return user, x, a, (rng.random(len(a)) < chance).astype(np.float64)


def cell_means(
    user: est.IntArray, x: est.IntArray, a: est.IntArray, reward: est.FloatArray, w: World
) -> est.FloatArray:
    """The outcome model [round, template]: the mean reward of the context and template among the
    users of the other fold, with 5 rounds at their overall mean added."""
    templates = w.rate.shape[1]
    q, pair = np.empty((len(a), templates)), x * templates + a
    for fold in (0, 1):
        other = user % 2 != fold
        total = np.bincount(pair[other], weights=reward[other], minlength=w.rate.size)
        rate = total + 5 * reward[other].mean()
        rate = rate / (np.bincount(pair[other], minlength=w.rate.size) + 5)
        q[~other] = rate.reshape(w.rate.shape)[x[~other]]
    return q


def written(
    rng: np.random.Generator, w: World, x: est.IntArray, a: est.IntArray, fault: str, size: float
) -> tuple[est.FloatArray, est.FloatArray, est.FloatArray]:
    """The weights of the target and the current policy and the propensities as a file with
    ``fault`` gives them. A current policy that wrote the log has the propensity as its column."""
    b, target = w.sender[x, a], w.target[x, a]
    p = b
    if fault == "other model":
        p = softmax(w.logits + size * rng.normal(size=w.logits.shape))[x, a]
    elif fault == "clipped":
        p = np.maximum(b, size)
    elif fault == "target_prob times":
        target = target * size
    elif fault == "propensity times":
        p = np.minimum(b * size, 1.0)
    elif fault == "propensity a row off":
        p = np.roll(b, 1)
    elif fault == "propensity and target_prob swapped":
        # Rounds with a target_prob of 0 cannot be written as a propensity and are left out
        target, p = np.where(target > 0, b, 0.0), np.where(target > 0, target, 1.0)
    current = np.ones(len(a)) if w.current is None else w.current[x, a] / p
    return target / p, current, p


def bound(data: est.Clusters, out: Any) -> tuple[bool, bool]:
    """Whether D105's rule warns on the whole log, and there or in a segment. ``out``, the output
    for the same log, must give D105's distance below 1 and none above it above 1."""
    assert data.current is not None
    found: list[tuple[bool, bool]] = []
    for i, policy in enumerate((data, data.current)):
        prefix, effect = "current_" * i, est._design_effect(policy)
        groups = [(policy.sums[:, [0, 2]], out[f"{prefix}mean_weight"]["warns_beyond"])]
        groups += [
            (x[:, [0, 2 * i + 1]], out["segments"][name][f"{prefix}warns_beyond"])
            for name, x in (data.segments or {}).items()
        ]
        for j, (sums, given) in enumerate(groups):
            n, w = sums.T
            if len(n) < 50:
                continue
            rounds, mean = n.sum(), w.sum() / n.sum()
            floor = effect * rounds * (1 / data.lowest - 1)
            distance = max(5 * np.sqrt(max(((w - mean * n) ** 2).sum(), floor)) / rounds, 0.001)
            ratio = given / distance
            if ratio > 1 + 1e-9 or (mean <= 1 and ratio < 1 - 1e-9):
                raise ValueError(f"warns_beyond {given} beside D105's {distance}, mean {mean}")
            found.append((j == 0, bool(abs(mean - 1) > distance)))
    return any(far for whole, far in found if whole), any(far for _, far in found)


def verdicts(out: Any, far: bool) -> tuple[tuple[str, ...], bool]:
    """The verdict of each of ``RULES`` from an output of the package, D105's rule warning or not
    (``far``), and whether difference intervals lie on opposite sides of 0. The package does not
    warn of that where it gives a ``reason``."""
    warnings = [w for w in _warnings(out) if not w.startswith(OPPOSITE)]
    other = far or any(not w.startswith(AWAY) for w in warnings)
    names = [name for name in ("IPS", "SNIPS", "DR") if name in out["estimates"]]
    sides = {}
    for name in names:
        difference = out["estimates"][name]["difference"]
        low, high = difference["ci_low"], difference["ci_high"]
        sides[name] = 0 if low is None else int(low > 0) - int(high < 0)
    opposite = {1, -1} <= set(sides.values())
    old = _read([sides[name] for name in names if name != "SNIPS"], other)
    read = list(sides.values())
    new = _read(read, other or opposite), _read(read, bool(warnings) or opposite)
    return (old, *new, out["verdict"]), opposite


def _warnings(out: Any) -> list[str]:
    return [w for w in out.get("warning", "").split("; ") if w]


def _read(sides: list[int], unreadable: bool) -> str:
    if unreadable:
        return "unreadable"
    return {len(sides): "target_better", -len(sides): "target_worse"}.get(sum(sides), "cannot_tell")


def judged(logs: dict[Cell, est.Logged], better: bool, samples: int, seed: int) -> Marks:
    """What each of ``logs``, which hold the same rounds, adds to the counts of its cell, on one
    draw of the resamples. For seed 0 the outputs are compared with those of ``est.evaluate``."""
    data = [log.clusters() for log in logs.values()]
    boots = est._resample([t.sums for d in data for t in (d, d.current) if t], samples, seed)
    right, wrong = ("target_better", "target_worse")[:: 1 if better else -1]
    marks: Marks = {}
    for i, ((cell, log), d) in enumerate(zip(logs.items(), data, strict=True)):
        found = []
        outs: list[Any] = [
            est._summarize(x, boots[2 * i], boots[2 * i + 1])
            for x in (replace(d, segments=None), d)
        ]
        for form, out, far in zip(FORMS, outs, bound(d, outs[1]), strict=True):
            if seed == 0:
                alone = log if form == "segment" else replace(log, segment=None)
                if out != est.evaluate(alone, samples, seed):
                    raise ValueError(f"{cell}: the shared resamples give another output")
            said_by, opposite = verdicts(out, far)
            for rule, verdict in zip(RULES, said_by, strict=True):
                said = {right: "right", wrong: "wrong"}.get(verdict, verdict)
                found.append(f"{form} {rule} {said}")
            found += [f"{form} opposite"] * opposite
            found += [f"{form} said"] * (OPPOSITE in out.get("warning", ""))
            if AWAY in out.get("warning", "") and not far:
                found.append(f"{form} new")
                rest = [w for w in _warnings(out) if not w.startswith((AWAY, OPPOSITE))]
                found += [f"{form} alone"] * (not rest and not opposite)
        marks[cell] = found
    return marks


def run(task: Task) -> Marks:
    """The marks of one log for its cells: the part, its kind of reward or family, whether the
    template is kept, the users, the rounds of a user and the log's number."""
    part, kind, kept, users, rounds, r = task
    rng = np.random.default_rng([SEED, *task])
    logs: dict[Cell, est.Logged] = {}
    if part == 1:
        reward = list(REWARDS)[kind]
        w = world(rng, reward)
        user, x, a, opened = draw(rng, w, users, rounds, bool(kept))
        q, rows = cell_means(user, x, a, opened, w), np.arange(len(a))
        q_logged, q_target = q[rows, a], (q * w.target[x]).sum(axis=1)
        q_current = q_logged if w.current is None else (q * w.current[x]).sum(axis=1)
        for fault, size in FAULTS:
            weight, current, p = written(rng, w, x, a, fault, size)
            none = est.Logged(opened, weight, None, None, user, current, segment=x, propensity=p)
            cells = replace(none, q_logged=q_logged, q_target=q_target, q_current=q_current)
            for model, log in (("none", none), ("cells", cells)):
                logs[1, fault, size, users, rounds, model, reward] = log
        return judged(logs, w.better(), est.SAMPLES, r)
    if part == 2:
        # Logs that no run of D103 drew
        segment, a, opened = verdict_rates.draw(1, users, 1_000 * SEED + r)
        better = not kind
        for model in ("none", "additive"):
            log = verdict_rates.logged(model, segment, a, opened if better else 1 - opened)
            log = replace(log, propensity=verdict_rates.LOGGING[a])
            for fault, size in FACTORS:
                cell = 2, fault, size or 1.0, users, rounds, model, "r" if better else "1 - r"
                logs[cell] = replace(log, weight=log.weight * (size or 1.0))
        return judged(logs, better, est.SAMPLES, r)
    family = FAMILIES[kind]
    if family == "follows":
        log = reach_rates.follows(rng, 0.35, users, bool(kept))
        name = f"{family}, segment by the last open" if kept else family
    else:
        if family == "stochastic":
            log = segment_rates.right(rng, False, bool(kept), users)
        else:
            log = target_rates.right(rng, family, bool(kept), users, bool(rng.random() < 0.5))
        name = f"{family}, {DRAWS[kept]}"
    log = replace(log, propensity_target=None)
    if log.segment is None:
        log = replace(log, segment=np.zeros(len(log.reward), dtype=np.int64))
    try:
        # The warning on a mean weight does not depend on the resamples
        return judged({(3, name, users): log}, True, est.MIN_SAMPLES, r)
    except ValueError as e:
        if "never chooses a logged action" not in str(e):
            raise
        return {(3, name, users): ["stopped"]}


def tasks() -> Iterator[Task]:
    """Every log of every part, the largest first."""
    every = [
        (1, kind, r % 4 == 3, users, rounds, r)
        for kind in range(len(REWARDS))
        for users, rounds in SIZES
        for r in range(LOGS[1])
    ]
    every += [
        (2, worse, False, users, verdict_rates.ROUNDS, r)
        for worse in (0, 1)
        for users in (2_000, 20_000)
        for r in range(LOGS[2])
    ]
    every += [
        (3, family, kept, users, 0, r)
        for family in range(len(FAMILIES))
        for kept in (False, True)
        for users, (logs, _) in RIGHT.items()
        for r in range(logs)
    ]
    order = sorted(every, key=lambda task: (task[0] == 3, -task[3] * task[4]))
    yield from ((p, kind, int(kept), users, rounds, r) for p, kind, kept, users, rounds, r in order)


def asked(cell: Cell, count: Counter[str]) -> list[tuple[str, str, bool]]:
    """What the criteria of D109 and D110 ask of a cell and whether its counts meet it."""
    if cell[0] == 3:
        most = RIGHT[int(cell[2])][1]
        return [("D110", f"alone <= {most}", count["segment alone"] <= most)]
    part, fault, size, users, _, _, last = cell
    right, wrong = count["log D109 right"], count["log D109 wrong"]
    few, out = users in (200, 1_000), []
    if part == 2 or last != "all":
        if part == 2 and fault != "none":
            out.append(("D109", "wrong <= 7", wrong <= 7))
        elif part == 2 and (last == "r" or users == 20_000):
            least = (0.95 if users == 20_000 else 0.85) * count["log 0.3.0 right"]
            out.append(("D109", f"right >= {least:.1f}", right >= least))
        return out
    if fault == "none":
        if users != 200:
            least = (0.8 if few else 0.9) * count["log 0.3.0 right"]
            out.append(("D109", f"right >= {least:.1f}", right >= least))
        out.append(("D109", "opposite <= 2", count["log opposite"] <= 2))
        most = 12 if users == 200 else 2
        alone = max(count[f"{form} alone"] for form in FORMS)
        out.append(("D110", f"alone <= {most}", alone <= most))
    elif users != 200 and fault not in GROSS:
        most = 42 if few else 24
        out.append(("D109", f"wrong <= {most}", wrong <= most))
    if cell[1:5] in {("target_prob times", 1.05, 6_000, 20), ("target_prob times", 1.1, 6_000, 20)}:
        least = 720 if size == 1.05 else 900
        met = count["log D110 unreadable"] >= least
        out.append(("D110", f"unreadable >= {least}", met))
    return out


def counts(count: Counter[str], form: str) -> str:
    """The verdicts of a cell under each rule, and its marks on the warnings."""
    said = ("wrong", "right", "cannot_tell", "unreadable")
    rules = [
        f"{rule} {' / '.join(str(count[f'{form} {rule} {v}']) for v in said)}" for rule in RULES
    ]
    names = ("opposite", "said", "new", "alone")
    marks = ", ".join(f"{mark} {count[f'{form} {mark}']}" for mark in names)
    return f"{form}: {'; '.join(rules)}; {marks}"


def title(cell: Cell) -> str:
    """The cell's name in the output."""
    if cell[0] == 3:
        return f"right, {cell[1]}, {cell[2]:,} users"
    part, fault, size, users, rounds, model, last = cell
    named = fault if fault == "none" or fault in GROSS else f"{fault} {size}"
    world_ = {1: f"rewards {last}", 2: f"D103's world, reward {last}"}[int(part)]
    return f"{named}, {users:,} users x {rounds}, model {model}, {world_}"


def main() -> None:
    # One thread to a worker, read by the numpy that each worker imports
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    totals: dict[Cell, Counter[str]] = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for found in pool.map(run, tasks(), chunksize=4):
            for cell, marks in found.items():
                # Part 1 is read over the three kinds of reward together
                for key in {cell, (*cell[:-1], "all") if cell[0] == 1 else cell}:
                    totals.setdefault(key, Counter()).update(["logs", *marks])
    print("counts: wrong / right / cannot_tell / unreadable; opposite: difference intervals on")
    print("opposite sides of 0; said: the package warns of that; new: a warning on a mean weight")
    print(
        "that 0.3.0 did not give; alone: a new one and no other. Part 3 has no true verdict to be"
    )
    print("read")
    results: dict[str, list[bool]] = {"D109": [], "D110": []}
    for cell in sorted(totals, key=lambda c: (c[0], *map(str, c[1:3]), *c[3:])):
        count, checks = totals[cell], asked(cell, totals[cell])
        # The kinds of reward one by one only for the logs without a fault
        if cell[0] == 1 and cell[1] != "none" and cell[-1] != "all":
            continue
        for decision, _, met in checks:
            results[decision].append(met)
        said = ", ".join(f"{d} {text}: {'met' if met else 'NOT MET'}" for d, text, met in checks)
        stopped = f", {count['stopped']} stopped" * (count["stopped"] > 0)
        print(
            f"{title(cell)}, {count['logs']} logs{stopped} | "
            f"{' | '.join(counts(count, form) for form in FORMS)} | {said or 'reported'}"
        )
    for decision, met_ in results.items():
        print(f"{decision}'s check: {sum(met_)} of {len(met_)} met")


if __name__ == "__main__":
    main()
