"""From a raw push log to the verdict of ``push-lab-ope``: would a new rule for which template to
send get more opens, or more revenue, per push than the sender that wrote the log?

``python push_log.py push_log.csv`` reads a log with one row per push: its time, the user, the
user's segment at that time, the template sent, the probability with which the sender picked that
template for this push, and its reward, here whether it was opened. ``python push_log.py`` makes a
synthetic one:

    time,user,segment,template,probability,opened,p_reminder,p_tips,p_streak
    2026-12-01T18:00,u0000,new,tips,0.25,0,0.5,0.25,0.25

The columns from ``p_reminder`` on are optional: the probability of every template at the moment of
the push, which a sender has at hand when it picks one. With those of the templates in ``TARGET``
the script writes ``propensity_target``, and a rare template of another segment hides no fault.

For a log of your own, set the names of its columns and ``TARGET``, the rule you want to try. If
your rule goes by something else, such as a feature of the user, or picks at random with shares of
your own, write the file of USAGE.md yourself: ``target_prob`` is the probability that your rule
gives the template sent.

Write one row per push. A join with a table of order lines writes a push once for each line of its
order: write the order's total once, or the sum where each line has an amount of its own. Rewards
that stand twice for the same user, time and template stop the script. ``TIME`` can also name an id
of the push, which tells two pushes at one time apart. Give the ids in the push log, before the
join, since ids given after it hide the copies.

The reward can be an amount, 0 where nothing was bought. With a column ``COST``, what the push cost,
the answer is about the reward less the cost. ``segment`` is the group by which the sender picked,
as it was at the time of the push; if the sender changed during the log, add the period to it, as in
"new, before 5 December", with a line for each in ``TARGET``.

A line for each segment gives the share of its pushes that sent the template of ``TARGET`` and the
share that the log's probabilities state. The mean weight is the first over the second, about 1 when
the probabilities are right. Further from 1 than the distance in the line, the verdict is
"unreadable" and a warning names the segment. A segment with few pushes, or without the optional
columns a low probability anywhere in the log, widens that distance; at 1 or more a template that
was never sent can go without a warning, and only the line says so.

Of the two verdicts, follow the one with an outcome model. It gives a direction only where the other
gives the same one and a third estimate, DR, agrees. If only the one without gives a direction, log
for longer.
"""

import csv
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from push_lab_ope import estimators, logs

# The names of the columns in your log; one named COST is read if the log has it
USER, SEGMENT, TEMPLATE = "user", "segment", "template"
PROBABILITY, REWARD, COST = "probability", "opened", "cost"
# When the push was sent, or better an id of the push, given before any join with orders, and ""
# if the log has neither. Then the optional columns with the probability of every template, {} in
# place of the template's name
TIME, CHANCE = "time", "p_{}"
# The target policy: the template it sends each segment
TARGET = {"new": "tips", "casual": "streak", "active": "streak"}
# Rewards that count twice stop the script above this share of the rewards. Two pushes to a user in
# one minute, or on one day where the time is a date, can look like one without an id of the push
TWICE = 0.05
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
                    TIME: f"2026-12-{day:02d}T18:00",
                    USER: f"u{i:04d}",
                    SEGMENT: segment,
                    TEMPLATE: template,
                    PROBABILITY: str(probability[template]),
                    REWARD: str(int(rng.random() < opens)),
                    **{CHANCE.format(name): str(p) for name, p in probability.items()},
                }
            )
    return log


def read(path: str) -> Log:
    """The pushes of a CSV file. A column that the file lacks, a missing or wrong value, or pushes
    written twice stop it with an error that names the line, the column and what to do."""
    missing = {
        USER: "write the user's id",
        SEGMENT: "write the group by which the sender picked. If it had none for this user, give "
        'those pushes a name of their own, such as "unknown", with a line in TARGET',
        TEMPLATE: "write the template sent. A push that was not sent is a template too",
        PROBABILITY: "write the probability with which the sender picked this template",
        REWARD: "write 0 where nothing was opened or bought",
        COST: "write 0 where the push cost nothing",
    }
    if TIME:
        missing[TIME] = "write when the push was sent, or its id"
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or [])
        absent = [name for name in missing if name not in header and name != COST]
        if absent:
            timeless = '. If the log has no time and no id of the push, set TIME = "" there' * (
                TIME in absent
            )
            raise ValueError(
                f"{path} has no column {', '.join(absent)}. Its columns are {', '.join(header)}: "
                f"set the names at the top of push_log.py{timeless}"
            )
        log = []
        # The line of each push
        lines = []
        for push in reader:
            for name in filter(header.__contains__, missing):
                value, where = push[name], f"line {reader.line_num}, {name}"
                if not (value or "").strip():
                    raise ValueError(f"{where}: missing; {missing[name]}")
                if name in (PROBABILITY, REWARD, COST):
                    try:
                        float(value)
                    except ValueError:
                        raise ValueError(f"{where}: expected a number, found {value!r}") from None
            if push[SEGMENT] not in TARGET:
                raise ValueError(
                    f"line {reader.line_num}, {SEGMENT}: {push[SEGMENT]!r} has no line in TARGET, "
                    f"which has {', '.join(TARGET)}; add one with the template to send it"
                )
            log.append(push)
            lines.append(reader.line_num)
    if not log:
        raise ValueError(f"{path}: expected at least one push, found none")
    again, share = written_twice(log)
    if share > TWICE:
        first, second = (lines[i] for i in again[0])
        raise ValueError(
            f"lines {first} and {second} have the same {USER}, {TIME} and {TEMPLATE}, and both "
            f"have a reward: one push written twice. In all {len(again):,} rewards count once more "
            "that way, as after a join with a table of order lines. Write one row per push: the "
            "order's total once, or the sum where each line has an amount of its own. If they are "
            "two pushes, name a column with an id of the push in TIME. Give the ids in the push "
            "log, before the join: ids given after it hide the copies"
        )
    return log


def written_twice(log: Log) -> tuple[list[tuple[int, int]], float]:
    """The pushes with a reward that repeat the user, time and template of one with a reward, each
    behind that one, by their places in the log, and their share of the rewards. It is the larger
    share of the pushes with the template of ``TARGET`` and of the others, since rewards that count
    twice on one side alone can turn the verdict round."""
    places: dict[tuple[str, ...], int] = {}
    again = []
    rewards, twice = [0, 0], [0, 0]
    for i, push in enumerate(log if TIME else []):
        if float(push[REWARD]) == 0:
            continue
        side = int(push[TEMPLATE] == TARGET[push[SEGMENT]])
        rewards[side] += 1
        first = places.setdefault((push[USER], push[TIME], push[TEMPLATE]), i)
        if first != i:
            again.append((first, i))
            twice[side] += 1
    return again, max(n / max(of, 1) for n, of in zip(twice, rewards, strict=True))


def remarks(log: Log) -> list[str]:
    """What the script says of a log before its result: a time or probabilities of every template
    that it does not find under their names, and a few rewards that may count twice."""
    said = []
    again, _ = written_twice(log)
    if again:
        said.append(
            f"{len(again):,} rewards stand in a line with the {USER}, {TIME} and {TEMPLATE} of "
            "another reward: if two such lines are one push, keep one of them"
        )
    if not TIME:
        said.append(
            "without a time a push written twice goes unseen, as after a join with a table of "
            "order lines"
        )
    lacking = [name for name in map(CHANCE.format, TARGET.values()) if name not in log[0]]
    # The columns that hold the probability of the push wherever their template was sent, by the
    # form of their names
    forms: dict[str, list[str]] = defaultdict(list)
    for template in sorted({push[TEMPLATE] for push in log}) if lacking else []:
        for name in log[0]:
            if not (name.startswith(template) or name.endswith(template)):
                continue
            if all(
                _alike(push[name], push[PROBABILITY]) for push in log if push[TEMPLATE] == template
            ):
                forms["{}".join(name.rsplit(template, 1))].append(name)
    for form, names in forms.items():
        todo = f'set CHANCE = "{form}" at the top of push_log.py'
        if form == CHANCE:
            todo = f"the log lacks {', '.join(dict.fromkeys(lacking))}"
        said.append(f"{', '.join(names)}: probabilities of a template that are not read; {todo}")
    return said


def _alike(value: str, probability: str) -> bool:
    try:
        return abs(float(value) - float(probability)) < 0.001
    except ValueError:
        return False


def gain(push: dict[str, str]) -> float:
    """The reward of a push less its cost."""
    return float(push[REWARD]) - float(push.get(COST, 0))


def rounds(log: Log, model: bool) -> list[dict[str, Any]]:
    """A row of push-lab-ope's file for each push."""
    fold = {user: i % 2 for i, user in enumerate(sorted({push[USER] for push in log}))}
    rates = [mean_gains([push for push in log if fold[push[USER]] != f]) for f in (0, 1)]
    out = []
    for push in log:
        segment, template = push[SEGMENT], push[TEMPLATE]
        row: dict[str, Any] = {
            "cluster": push[USER],
            "segment": segment,
            "reward": push[REWARD],
            "propensity": push[PROBABILITY],
            # The target always sends a segment the same template
            "target_prob": int(template == TARGET[segment]),
            # The current policy is the sender that wrote the log
            "current_prob": push[PROBABILITY],
        }
        if COST in push:
            row["cost"] = push[COST]
        if all(CHANCE.format(name) in push for name in TARGET.values()):
            row["propensity_target"] = push[CHANCE.format(TARGET[segment])]
        if model:
            # Means over the users of the other fold, so no push is scored by a model that saw it
            rate = rates[fold[push[USER]]]
            row["q_logged"] = rate[segment, template]
            row["q_target"] = rate[segment, TARGET[segment]]
            # It stands for the current policy's own prediction, since that policy wrote the log
            row["q_current"] = row["q_logged"]
        out.append(row)
    return out


def mean_gains(log: Log) -> dict[tuple[str, str], float]:
    """The outcome model: the mean reward less cost of each segment and template, with one push at
    the overall mean added, which is the prediction for a pair the log does not have."""
    overall = sum(map(gain, log)) / len(log)
    pairs: dict[tuple[str, str], list[float]] = defaultdict(lambda: [overall])
    for push in log:
        pairs[push[SEGMENT], push[TEMPLATE]].append(gain(push))
    return defaultdict(lambda: overall, {pair: sum(v) / len(v) for pair, v in pairs.items()})


def sent(log: Log, segment: str, found: dict[str, Any]) -> str:
    """How often the segment got the template of ``TARGET``, beside what the log states, from
    ``found``, the output's entry for the segment."""
    template, mean, beyond = TARGET[segment], found["mean_weight"], found["warns_beyond"]
    got = [push[TEMPLATE] == template for push in log if push[SEGMENT] == segment]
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
    try:
        log = read(sys.argv[1]) if len(sys.argv) > 1 else synthetic_log()
        outputs = {model: evaluate(rounds(log, model)) for model in (True, False)}
    except (OSError, ValueError) as e:
        sys.exit(f"push_log.py: {e}")
    for line in remarks(log):
        print(line)
    for segment, x in outputs[True]["segments"].items():
        print(sent(log, segment, x))
    for policy, key in (("target", "mean_weight"), ("current policy", "current_mean_weight")):
        print(f"mean weight of the {policy}: {_interval(outputs[True][key], '.3f')}")
    if "cost_per_push" in outputs[True]:
        print(f"cost taken off the reward: {outputs[True]['cost_per_push']:.4g} a push")
    for model, out in outputs.items():
        print(f"{'with' if model else 'without'} an outcome model: {out['verdict']}")
        # The differences that the verdict reads
        for name in ("IPS", "SNIPS", "DR") if model else ("IPS", "SNIPS"):
            difference = out["estimates"][name]["difference"]
            print(f"  difference a push, {name}: {_interval(difference, '+.4f')}")
        for key in ("reason", "note", "warning"):
            if key in out:
                print(f"  {key}: {out[key]}")


def _interval(x: dict[str, float], form: str) -> str:
    # SNIPS has none when some resamples hold no push with the template of ``TARGET``
    if x["ci_low"] is None:
        return f"{x['value']:{form}} (no interval)"
    return f"{x['value']:{form}} ({x['ci_low']:{form}} to {x['ci_high']:{form}})"


if __name__ == "__main__":
    main()
