"""Push logs joined with a table of order lines or of clicks, the logs of D123's user and of D124.

``python ope/tests/joined_logs.py`` prints the lines committed as ``joined_logs.txt``, in about two
minutes on 4 cores. The world is that user's own: eight weeks, 1 to 200 pushes to each user, sent at
random to the minute, three segments and four templates, and a purchase after an open. Every
probability is right. The logs go through ``read``, ``rounds`` and ``evaluate`` of ``push_log.py``.
The parts:

1. the user's 24 logs of 6,000 users. The new rule sends all segments ``news``, which sells less,
   and its orders have 5 lines on average and the others 1. The verdicts, with the outcome model,
   before the join and after it, the rewards in equal rows of the command's file, and whether the
   script stops when it knows the time
2. whether the script stops, on the logs on which the 5% of ``TWICE`` was chosen and on others, of
   1,500 and of 6,000 users in turn, with times cut to the minute and to the day
3. the verdicts with and without the outcome model on small logs, for a rule that is better
4. the user's 24 logs with an id of the push in ``TIME``, given in the push log before the join or
   to the rows after it
5. the same logs with a rule that is better, whose orders have 5 lines on average, each line with an
   amount of its own: the verdict when only the first line of an order is kept. The sum of the lines
   is the log before the join
6. logs without a join of 400 users with 4 pushes a day, whose times are dates, by opens: whether
   the script stops, with the date and with an id of the push in ``TIME``
"""

import csv
import importlib.util
import os
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from push_lab_ope import estimators as est
from segment_rates import WORKERS

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "push_log.py"
TEMPLATES, SEGMENTS = ("deal", "news", "cart", "streak"), ("vip", "regular", "lapsed")
SHARE = np.array([0.15, 0.55, 0.30])
# By segment and template: the sender's probabilities, how often a push is opened and how often an
# open ends in a purchase. "streak" opens as often as the sender's mix of the others
SENDER = np.array([[0.4, 0.2, 0.2, 0.2], [0.25, 0.25, 0.25, 0.25], [0.1, 0.5, 0.2, 0.2]])
OPENS = np.array([[0.20, 0.16, 0.24, 0], [0.09, 0.07, 0.11, 0], [0.050, 0.030, 0.045, 0]])
OPENS[:, 3] = (SENDER * OPENS).sum(axis=1) / (1 - SENDER[:, 3])
BUYS = np.array([[0.10, 0.05, 0.12, 0.08], [0.06, 0.03, 0.08, 0.055], [0.05, 0.02, 0.06, 0.035]])
# Lognormal amounts
CENTER, SIGMA = 3.3, 0.8
DAY = 24 * 60
MINUTES = 56 * DAY
WORSE = dict.fromkeys(SEGMENTS, "news")
BETTER = {"vip": "cart", "regular": "cart", "lapsed": "deal"}
# The first seeds and the logs of the parts
USER, CHOSEN, OTHERS, SMALL, DAILY = (500, 24), (700, 60), (800, 40), (3_000, 40), (900, 24)
# Part 2: the reward, the mean number of rows beyond the first of a push with one, and the templates
# whose pushes the join repeats
JOINS = {
    "orders of 5 lines": ("amount", 4.0, "news"),
    "orders of 1.5 lines": ("amount", 0.5, "news"),
    "1.5 clicks an open": ("opened", 0.5, ""),
    "1.5 clicks an open, news alone": ("opened", 0.5, "news"),
}


@dataclass(frozen=True)
class Pushes:
    """A log in the order of time, a value to a push, and the true difference of ``WORSE`` and of
    ``BETTER`` less the sender in revenue a push."""

    user: est.IntArray
    segment: est.IntArray
    template: est.IntArray
    minute: est.IntArray
    opened: est.FloatArray
    amount: est.FloatArray
    truth: tuple[float, float]


def world(seed: int, users: int, daily: int = 0) -> Pushes:
    """The user's world or, with ``daily``, one with that many pushes a day to each user."""
    rng = np.random.default_rng([seed, 5])
    of = rng.choice(3, users, p=SHARE)
    pushes = np.clip(np.round(rng.lognormal(2.0, 1.2, users)), 1, 200).astype(np.int64)
    often = rng.gamma(4, 0.25, users)
    if daily:
        pushes = np.full(users, daily * MINUTES // DAY)
    user = np.repeat(np.arange(users), pushes)
    s, n = of[user], len(user)
    a = (rng.random(n)[:, None] > SENDER[s].cumsum(axis=1)[:, :-1]).sum(axis=1)
    opened = rng.random(n) < np.minimum(OPENS[s, a] * often[user], 1)
    bought = opened & (rng.random(n) < BUYS[s, a])
    amount = np.round(bought * np.exp(rng.normal(CENTER, SIGMA, n)), 2).astype(np.float64)
    minute = rng.integers(0, MINUTES, n)
    if daily:
        minute = np.tile(np.repeat(np.arange(MINUTES // DAY), daily), users) * DAY + minute % DAY
    sells = np.minimum(OPENS[s] * often[user][:, None], 1) * BUYS[s]
    now, mean = (SENDER[s] * sells).sum(axis=1).mean(), np.exp(CENTER + SIGMA**2 / 2)
    worse, better = (
        float((sells[np.arange(n), sent(rule)[s]].mean() - now) * mean) for rule in (WORSE, BETTER)
    )
    by = np.argsort(minute, kind="stable")
    opens = opened.astype(np.float64)
    return Pushes(user[by], s[by], a[by], minute[by], opens[by], amount[by], (worse, better))


def sent(rule: dict[str, str]) -> est.IntArray:
    """The number of the template that a rule sends each segment."""
    return np.array([TEMPLATES.index(rule[segment]) for segment in SEGMENTS])


def rows(log: Pushes, reward: str, at: est.IntArray, unit: int = 1) -> list[dict[str, str]]:
    """The pushes ``at`` these places as ``push_log.py`` reads them, times cut to ``unit``
    minutes, with an id of the push, "push", and the number of the row, "row"."""
    value = getattr(log, reward)
    return [
        {
            "time": str(np.datetime64("2025-10-06T00:00") + int(log.minute[i] // unit * unit)),
            "user": f"M{log.user[i]:06d}",
            "segment": SEGMENTS[log.segment[i]],
            "template": TEMPLATES[log.template[i]],
            "probability": str(SENDER[log.segment[i], log.template[i]]),
            "opened": str(value[i]),
            "push": str(i),
            "row": str(row),
        }
        for row, i in enumerate(at.tolist())
    ]


def script(target: dict[str, str], time: str) -> Any:
    """``push_log.py`` with this rule and this name of the time."""
    spec = importlib.util.spec_from_file_location("push_log", SCRIPT)
    assert spec is not None and spec.loader is not None
    module: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.TARGET, module.TIME = target, time
    return module


def read(module: Any, log: list[dict[str, str]]) -> Any:
    """The log as the script reads it from a file."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "push_log.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, list(log[0]))
            writer.writeheader()
            writer.writerows(log)
        return module.read(str(path))


def repeated(rng: np.random.Generator, log: Pushes, reward: str, more: float, only: str) -> Any:
    """The places of the pushes after a join, a push once for each of its lines."""
    lines = 1 + rng.poisson(more, len(log.user))
    on = getattr(log, reward) > 0
    if only:
        on &= log.template == TEMPLATES.index(only)
    return np.repeat(np.arange(len(on)), np.where(on, lines, 1))


def stopped(time: str, log: list[dict[str, str]]) -> bool:
    """Whether the script stops at a log with ``time`` in ``TIME``."""
    try:
        read(script(WORSE, time), log)
    except ValueError as e:
        if "one push written twice" not in str(e):
            raise
        return True
    return False


def users_log(r: int) -> dict[str, Any]:
    """A log of part 1."""
    log = world(USER[0] + r, 6_000)
    after = repeated(np.random.default_rng(r), log, "amount", 4.0, "news")
    out: dict[str, Any] = {"truth": log.truth, "bought": float((log.amount > 0).mean())}
    out["first line"] = first_line(r, log)
    for name, at in (("before", np.arange(len(log.user))), ("after", after)):
        pushes = rows(log, "amount", at)
        module = script(WORSE, "")
        found = module.rounds(read(module, pushes), True)
        result = module.evaluate(found)
        equal = Counter(tuple(row.values()) for row in found if float(row["reward"]) > 0)
        seen = Counter((push["user"], push["time"], push["template"]) for push in pushes)
        out[name] = {
            "verdict": result["verdict"],
            "said": "warning" in result or "note" in result,
            "ips": result["estimates"]["IPS"]["difference"]["value"],
            "mean_weight": result["mean_weight"]["value"],
            "equal": (equal.total() - len(equal)) / equal.total(),
            "alike": seen.total() - len(seen),
            **{f"stops by {time}": stopped(time, pushes) for time in ("time", "push", "row")},
        }
    return out


def first_line(r: int, log: Pushes) -> tuple[str, str]:
    """The verdicts of part 5 on a log before the join and with the first line of each order."""
    rng = np.random.default_rng([r, 5])
    on = (log.amount > 0) & (log.template == sent(BETTER)[log.segment])
    lines = np.where(on, 1 + rng.poisson(4, len(on)), 1)
    cents = np.round(100 * log.amount).astype(np.int64)
    # Each cent of an order falls on any of its lines alike
    first = replace(log, amount=np.where(on, rng.binomial(cents, 1 / lines), cents) / 100)
    module, at = script(BETTER, "time"), np.arange(len(on))
    found = [
        module.evaluate(module.rounds(read(module, rows(x, "amount", at)), True))["verdict"]
        for x in (log, first)
    ]
    return found[0], found[1]


def daily(r: int) -> tuple[bool, bool, float]:
    """Whether the script stops at a log of part 6 by the date and by the id, and the share of the
    pushes that are opened."""
    log = world(DAILY[0] + r, 400, 4)
    pushes = rows(log, "opened", np.arange(len(log.user)), DAY)
    return stopped("time", pushes), stopped("push", pushes), float(log.opened.mean())


def stops(task: tuple[int, int]) -> dict[tuple[str, str, str], float]:
    """The share of the rewards that count twice in each form of a log of part 2."""
    first, r = task
    log, rng = world(first + r, 6_000 if r % 2 else 1_500), np.random.default_rng(r)
    module, out = script(WORSE, "time"), {}
    for name, (reward, more, only) in JOINS.items():
        after = repeated(rng, log, reward, more, only)
        for unit, cut in ((1, "minute"), (DAY, "day")):
            for when, at in (("before", np.arange(len(log.user))), ("after", after)):
                # The script passes over the pushes without a reward
                paid = at[getattr(log, reward)[at] > 0]
                out[name, cut, when] = module.written_twice(rows(log, reward, paid, unit))[1]
    return out


def verdicts(task: tuple[int, int]) -> tuple[str, str]:
    """The verdicts on a log of part 3 with and without the outcome model."""
    users, r = task
    log, module = world(SMALL[0] + r, users), script(BETTER, "")
    pushes = read(module, rows(log, "opened", np.arange(len(log.user))))
    with_model, without = (module.evaluate(module.rounds(pushes, x)) for x in (True, False))
    return with_model["verdict"], without["verdict"]


def main() -> None:
    # One thread to a worker, read by the numpy that each worker imports
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(WORKERS) as pool:
        logs = list(pool.map(users_log, range(USER[1])))
        chosen = list(pool.map(stops, [(CHOSEN[0], r) for r in range(CHOSEN[1])]))
        others = list(pool.map(stops, [(OTHERS[0], r) for r in range(OTHERS[1])]))
        sizes = (300, 600, 1_200)
        dates = list(pool.map(daily, range(DAILY[1])))
        small = {
            users: Counter(pool.map(verdicts, [(users, r) for r in range(SMALL[1])]))
            for users in sizes
        }
    truth, better = np.mean([x["truth"] for x in logs], axis=0)
    bought = np.mean([x["bought"] for x in logs])
    print(
        f"(1) {len(logs)} logs of D123's user: true difference {truth:+.4f} a push on average, "
        f"a purchase in {bought:.2%} of the pushes"
    )
    for when in ("before", "after"):
        found = [x[when] for x in logs]
        said = ", ".join(f"{v} {n}" for v, n in Counter(x["verdict"] for x in found).most_common())
        told, halted = (sum(x[name] for x in found) for name in ("said", "stops by time"))
        equal, alike = ([x[name] for x in found] for name in ("equal", "alike"))
        ips, weight = (np.mean([x[name] for x in found]) for name in ("ips", "mean_weight"))
        print(
            f"(1) {when} the join: {said}; with a warning or a note {told}; IPS {ips:+.4f}, mean "
            f"weight {weight:.3f}; rewards in equal rows {min(equal):.1%} to {max(equal):.1%}; "
            f"{min(alike)} to {max(alike)} rows with the user, time and template of another; "
            f"push_log.py stops at {halted}"
        )
    for name, found in (("chosen on", chosen), ("others", others)):
        shares: dict[tuple[str, str, str], list[float]] = defaultdict(list)
        for log in found:
            for form, share in log.items():
                shares[form].append(share)
        twice = script(WORSE, "time").TWICE
        for (join, cut, when), x in shares.items():
            halted = sum(share > twice for share in x)
            print(
                f"(2) {name}, {join}, times to the {cut}, {when} the join: stops at {halted} of "
                f"{len(x)}, share {min(x):.2%} to {max(x):.2%}"
            )
    for users, count in small.items():
        same = sum(n for (a, b), n in count.items() if a == b)
        differ = "; ".join(f"{a} with, {b} without: {n}" for (a, b), n in count.items() if a != b)
        print(
            f"(3) {users:,} users: the two verdicts are the same in {same} of {count.total()}"
            f"{'; ' * bool(differ)}{differ}"
        )
    for when in ("before", "after"):
        push, row = (sum(x[when][f"stops by {time}"] for x in logs) for time in ("push", "row"))
        print(
            f"(4) {when} the join: push_log.py stops at {push} of {len(logs)} by ids of the push "
            f"log and at {row} by ids given to the rows of the file"
        )
    print(
        f"(5) a rule with a true difference of {better:+.4f} a push on average, lines with "
        "amounts of their own"
    )
    names = ("all lines added up", "the first line alone")
    for name, verdict in zip(
        names, zip(*(x["first line"] for x in logs), strict=True), strict=True
    ):
        said = ", ".join(f"{v} {n}" for v, n in Counter(verdict).most_common())
        print(f"(5) {name}: {said}")
    date, push, opened = zip(*dates, strict=True)
    print(
        f"(6) 4 pushes a day, {min(opened):.1%} to {max(opened):.1%} opened, no join: push_log.py "
        f"stops at {sum(date)} of {len(dates)} by the date and at {sum(push)} by an id of the push"
    )


if __name__ == "__main__":
    main()
