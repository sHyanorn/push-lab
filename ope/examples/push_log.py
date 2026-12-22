"""From a raw push log to the verdict of ``push-lab-ope``: would a new rule for which template to
send get more opens per push than the sender that wrote the log?

``python push_log.py push_log.csv`` reads a log with one row per push: its time, the user, the
user's segment at that time, the template sent, the probability with which the sender picked that
template for this push, and whether it was opened. ``python push_log.py`` makes a synthetic one:

    time,user,segment,template,probability,opened
    2026-12-01T18:00,u0000,new,tips,0.25,0

For a log of your own, set ``TARGET`` to the rule you want to try. Lines that start with "check the
log" say where the log cannot be right or cannot answer the question (``check``).
"""

import csv
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from push_lab_ope import estimators, logs

# The target policy: the template it sends each segment
TARGET = {"new": "tips", "casual": "streak", "active": "streak"}
# ``check`` names a share that lies more than ``BOUND`` standard errors from the probability stated,
# in segments of ``USERS`` or more. Of 13,000 simulated logs with right probabilities 10
# passed 4 and none 5 (ope/tests/verdict_limits.py)
BOUND, USERS = 5, 50

Log = list[dict[str, str]]


def synthetic_log(users: int = 2_000, days: int = 5) -> Log:
    """One push a day to each user. The sender picks the reminder half the time and the two other
    templates a quarter each, and a segment opens the template of ``TARGET`` more often."""
    rng = np.random.default_rng(20261222)
    probability = {"reminder": 0.5, "tips": 0.25, "streak": 0.25}
    rate = {"new": 0.08, "casual": 0.15, "active": 0.30}
    segments = rng.choice(list(rate), users, p=[0.5, 0.3, 0.2]).tolist()
    log = []
    for day in range(1, days + 1):
        for i, segment in enumerate(segments):
            template = str(rng.choice(list(probability), p=list(probability.values())))
            opens = rate[segment] + 0.06 * (template == TARGET[segment])
            log.append(
                {
                    "time": f"2026-12-{day:02d}T18:00",
                    "user": f"u{i:04d}",
                    "segment": segment,
                    "template": template,
                    "probability": str(probability[template]),
                    "opened": str(int(rng.random() < opens)),
                }
            )
    return log


def rounds(log: Log, model: bool) -> list[dict[str, Any]]:
    """A row of push-lab-ope's file for each push."""
    fold = {user: i % 2 for i, user in enumerate(sorted({push["user"] for push in log}))}
    rates = [opening_rates([push for push in log if fold[push["user"]] != f]) for f in (0, 1)]
    out = []
    for push in log:
        segment, template = push["segment"], push["template"]
        row: dict[str, Any] = {
            "cluster": push["user"],
            "reward": push["opened"],
            "propensity": push["probability"],
            # The target always sends a segment the same template
            "target_prob": int(template == TARGET[segment]),
            # The current policy is the sender that wrote the log
            "current_prob": push["probability"],
        }
        if model:
            # Rates from the users of the other fold, so no push is scored by a model that saw it
            rate = rates[fold[push["user"]]]
            row["q_logged"] = rate[segment, template]
            row["q_target"] = rate[segment, TARGET[segment]]
            # It stands for the current policy's own prediction, since that policy wrote the log
            row["q_current"] = row["q_logged"]
        out.append(row)
    return out


def opening_rates(log: Log) -> dict[tuple[str, str], float]:
    """The outcome model: the opening rate of each segment and template, with one push at the
    overall rate added, which is the prediction for a pair the log does not have."""
    overall = sum(int(push["opened"]) for push in log) / len(log)
    pairs: dict[tuple[str, str], list[float]] = defaultdict(lambda: [overall])
    for push in log:
        pairs[push["segment"], push["template"]].append(int(push["opened"]))
    return defaultdict(lambda: overall, {pair: sum(v) / len(v) for pair, v in pairs.items()})


def check(log: Log) -> list[str]:
    """Where the probabilities do not fit the pushes sent, and where a segment never got the
    template of ``TARGET``. Over the pushes of a segment, 1{template sent} / probability has mean 1
    when the probabilities are right and the sender could always pick the template. If the sender
    changed during the log, also check the pushes before and after the change on their own."""
    lines = []
    for segment in sorted({push["segment"] for push in log}):
        pushes = [push for push in log if push["segment"] == segment]
        templates = sorted({push["template"] for push in pushes})
        users = {push["user"] for push in pushes}
        if TARGET[segment] not in templates:
            lines.append(f"{segment} users never got {TARGET[segment]}, the template of TARGET")
        if len(users) < USERS:
            few = f"{len(users)} {segment} users are fewer than {USERS}"
            lines.append(f"{few}, so their shares are not compared")
            continue
        for template in templates:
            excess = dict.fromkeys(users, 0.0)
            for push in pushes:
                same = push["template"] == template
                excess[push["user"]] += same / float(push["probability"]) - 1
            p = [float(push["probability"]) for push in pushes if push["template"] == template]
            total, n = sum(excess.values()), len(pushes)
            share, stated = len(p) / n, len(p) / (n + total)
            # The variance between users, and at least that of drawing each push on its own at the
            # lowest probability, since a few sends leave almost all users with the same sum
            between = sum(x**2 for x in excess.values()) - total**2 / len(users)
            error = max(between, n * (1 / min(p) - 1)) ** 0.5
            if abs(total) > BOUND * error:
                lines.append(
                    f"{segment} users got {template} in {100 * share:.3g}% of pushes, but the log "
                    f"says {100 * stated:.3g}%"
                )
    return lines


def write(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """What the command prints for a file with these rows: push-lab-ope logs.csv."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "logs.csv"
        write(path, rows)
        return estimators.evaluate(logs.read_logs(path))


def main() -> None:
    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8-sig", newline="") as f:
            log = list(csv.DictReader(f))
    else:
        log = synthetic_log()
    for line in check(log):
        print(f"check the log: {line}")
    outputs = {model: evaluate(rounds(log, model)) for model in (True, False)}
    for policy, key in (("target", "mean_weight"), ("current policy", "current_mean_weight")):
        print(f"mean weight of the {policy}: {_interval(outputs[True][key], '.3f')}")
    for model, out in outputs.items():
        print(f"{'with' if model else 'without'} an outcome model: {out['verdict']}")
        for name in ("IPS", "DR") if model else ("IPS",):
            difference = out["estimates"][name]["difference"]
            print(f"  opens a push, {name}: {_interval(difference, '+.4f')}")
        if "warning" in out:
            print(f"  warning: {out['warning']}")


def _interval(x: dict[str, float], form: str) -> str:
    return f"{x['value']:{form}} ({x['ci_low']:{form}} to {x['ci_high']:{form}})"


if __name__ == "__main__":
    main()
