"""From a raw push log to the verdict of ``push-lab-ope``: would a new rule for which template to
send get more opens per push than the sender that wrote the log?

``python push_log.py push_log.csv`` reads a log with one row per push: its time, the user, the
user's segment at that time, the template sent, the probability with which the sender picked that
template for this push, and whether it was opened. ``python push_log.py`` makes a synthetic one:

    time,user,segment,template,probability,opened,p_reminder,p_tips,p_streak
    2026-12-01T18:00,u0000,new,tips,0.25,0,0.5,0.25,0.25

The columns from ``p_reminder`` on are optional: the probability of every template at the moment of
the push, which a sender has at hand when it picks one. With those of the templates in ``TARGET``
the script writes ``propensity_target``, and a rare template of another segment hides no fault.

For a log of your own, set ``TARGET`` to the rule you want to try. ``segment`` is the group by which
the sender picked, as it was at the time of the push; if the sender changed during the log, add the
period to it, as in "new, before 5 December", with a line for each in ``TARGET``.

A line for each segment gives the share of its pushes that sent the template of ``TARGET`` and the
share that the log's probabilities state. The mean weight is the first over the second, about 1 when
the probabilities are right. Further from 1 than the distance in the line, the verdict is
"unreadable" and a warning names the segment. A segment with few pushes, or without the optional
columns a low probability anywhere in the log, widens that distance; at 1 or more a template that
was never sent can go without a warning, and only the line says so.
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
                    **{f"p_{name}": str(p) for name, p in probability.items()},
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
            "segment": segment,
            "reward": push["opened"],
            "propensity": push["probability"],
            # The target always sends a segment the same template
            "target_prob": int(template == TARGET[segment]),
            # The current policy is the sender that wrote the log
            "current_prob": push["probability"],
        }
        if all(f"p_{name}" in push for name in TARGET.values()):
            row["propensity_target"] = push[f"p_{TARGET[segment]}"]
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


def sent(log: Log, segment: str, found: dict[str, Any]) -> str:
    """How often the segment got the template of ``TARGET``, beside what the log states, from
    ``found``, the output's entry for the segment."""
    template, mean, beyond = TARGET[segment], found["mean_weight"], found["warns_beyond"]
    got = [push["template"] == template for push in log if push["segment"] == segment]
    share = sum(got) / len(got)
    if share:
        stated = share / mean
        said = (
            f"got {template} in {100 * share:.3g}% of pushes, and the log says {100 * stated:.3g}%"
        )
    else:
        said = f"never got {template}, the template of TARGET"
    limit = "too few users to warn" if beyond is None else f"warns beyond {beyond:.2g} from 1"
    size = f"{found['rounds']} pushes, {found['clusters']} users"
    return f"{segment} users {said}: mean weight {mean:.3f}, {limit} ({size})"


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
    outputs = {model: evaluate(rounds(log, model)) for model in (True, False)}
    for segment, x in outputs[True]["segments"].items():
        print(sent(log, segment, x))
    for policy, key in (("target", "mean_weight"), ("current policy", "current_mean_weight")):
        print(f"mean weight of the {policy}: {_interval(outputs[True][key], '.3f')}")
    for model, out in outputs.items():
        print(f"{'with' if model else 'without'} an outcome model: {out['verdict']}")
        # The differences that the verdict reads
        for name in ("IPS", "SNIPS", "DR") if model else ("IPS", "SNIPS"):
            difference = out["estimates"][name]["difference"]
            print(f"  opens a push, {name}: {_interval(difference, '+.4f')}")
        for key in ("reason", "warning"):
            if key in out:
                print(f"  {key}: {out[key]}")


def _interval(x: dict[str, float], form: str) -> str:
    # SNIPS has none when some resamples hold no push with the template of ``TARGET``
    if x["ci_low"] is None:
        return f"{x['value']:{form}} (no interval)"
    return f"{x['value']:{form}} ({x['ci_low']:{form}} to {x['ci_high']:{form}})"


if __name__ == "__main__":
    main()
