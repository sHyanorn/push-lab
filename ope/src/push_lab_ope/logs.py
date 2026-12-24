"""The estimators of ``estimators`` on logs of your own, read from a CSV file (USAGE.md).

``push-lab-ope logs.csv`` reads one row per logged round with the columns of ``COLUMNS`` and
``MODEL`` and prints ``estimators.evaluate`` as JSON: DM, IPS, SNIPS and DR with 95% percentile
intervals over resamples of whole clusters, the inconclusive flag, the number of clusters, the
effective sample size, the largest weight and the mean weight with its interval. Without the columns
of ``MODEL`` it gives IPS and SNIPS alone. With ``current_prob``, and ``q_current`` when the file
has the columns of ``MODEL``, it adds each estimator's value for the current policy and the
difference target minus current with its interval, that policy's effective sample size, largest and
mean weight, and a ``verdict``, the answer of USAGE.md's reading rule. With ``segment`` it adds the
rounds, the clusters and the mean weights of each segment. With ``propensity_target`` it judges the
target's mean weight by the variance of each round's own weight. With ``cost`` every estimate is of
the reward less the cost, and the output gives the mean cost taken off a push. Logs with fewer than
two clusters give no intervals and stop with an error; fewer than 50, fewer than 50 in which the two
policies' weights differ, an effective sample size below 50 for either policy, intervals of IPS,
SNIPS and DR that do not all overlap for either policy, difference intervals of theirs on opposite
sides of 0, a mean weight of either policy that lies away from 1 on the log or in a segment, a
``propensity_target`` of 0 or too high for the few clusters that logged the target's action, or
rewards that stand in copies of a row add a warning, also printed to stderr. Resamples whose weights
sum to 0 leave SNIPS without intervals and add a warning, and a policy whose weights are all 0 stops
with an error.
Any warning makes the verdict "unreadable". Too few pushes that tell the two policies apart, or a
handful of rewards among them, or a few large ones that can turn the result, make it "cannot_tell".
A line ``reason`` beside it says what the log lacks. The weight of a round is
``target_prob / propensity``.
``push-lab-ope --example`` does the same on the synthetic logs shipped in ``example/logs.csv``,
written by ``ope/tests/example_logs.py``.
"""

import argparse
import csv
import json
import math
import re
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from importlib import resources
from itertools import chain, islice
from pathlib import Path
from typing import TextIO, TypeVar

import numpy as np

from push_lab_ope import __version__
from push_lab_ope import estimators as est

# cluster: the unit resampled as a whole (a user id, any text); propensity: b(a_i | x_i) of the
# logged action; target_prob: pi(a_i | x_i)
COLUMNS = ("cluster", "reward", "propensity", "target_prob")
# Optional, together, for DM and DR: q(x_i, a_i) and q(x_i, pi) from an outcome model that did
# not see the round
MODEL = ("q_logged", "q_target")
# Optional: pi_0(a_i | x_i) of the current policy pi_0 and, with the columns of MODEL,
# q(x_i, pi_0)
CURRENT = ("current_prob", "q_current")
# Optional: a group of rounds that the logging policy may treat differently (any text)
SEGMENT = "segment"
# Optional, for a target that picks one action: the probability with which the logging policy would
# have picked that action in the round, whatever it logged
KNOWN = "propensity_target"
# Optional: what the push cost, taken off the reward and left out when the rewards are counted
COST = "cost"
EXAMPLE = ("example", "logs.csv")
USAGE = "https://github.com/sHyanorn/push-lab/blob/main/USAGE.md"
# Rounds read before they are added to the sums per cluster
ROWS = 100_000
# Lines read at a time on the way to ROWS rounds, at most ROWS
BLOCK = 10_000
# Largest weight whose square is a finite number, as the effective sample size needs
LARGEST = math.sqrt(sys.float_info.max)
# The step that mends a missing value, and that for a reward, which many logs leave empty where
# there was none: without those rounds the rewarded ones are left
FILL = "fill it in or leave the round out"
FILLS = {
    "reward": "write 0 where there was none, and leave a round out only when its reward was lost "
    "for a reason that has nothing to do with the template or the reward",
    COST: "write 0 where the push cost nothing",
}
# Largest absolute value read, so that differences of values and of estimates are finite
HUGE = sys.float_info.max / 4


def _number(text: str, column: str, line: int) -> float:
    fill = FILLS.get(column, FILL)
    try:
        value = float(text)
    except ValueError:
        found = repr(text) if text.strip() else f"an empty field; {fill}"
        raise ValueError(f"line {line}, {column}: expected a number, found {found}") from None
    if not math.isfinite(value):
        raise ValueError(f"line {line}, {column}: expected a finite number, found {text!r}; {fill}")
    if abs(value) > HUGE:
        raise ValueError(
            f"line {line}, {column}: expected a number of at most {HUGE:.3g} in absolute value, "
            f"found {text!r}"
        )
    return value


def read_logs(path: Path) -> est.Clusters:
    """The rounds of a CSV file whose header names every column of ``COLUMNS``, both or neither of
    ``MODEL``, for a current policy current_prob and with ``MODEL`` q_current and, if wanted,
    ``SEGMENT`` and ``KNOWN``, summed per cluster, and per cluster in a segment, as they are read,
    so memory grows with the number of those, not of rounds; other columns and blank lines are
    ignored. The clusters are in the sorted order of their ids. Blocks of ``BLOCK`` lines are
    checked and converted by column and added to the sums ``ROWS`` rounds at a time; a file with a
    bad round is read again row by row, which stops at the first bad line and names it. A path that
    is not a regular file, such as a pipe, cannot be read twice and is read row by row from the
    start."""
    if not path.is_file():
        return _sums(path, _rounds)
    try:
        return _sums(path, _chunks)
    except (ValueError, csv.Error):
        return _sums(path, _rounds)


_Key = TypeVar("_Key")


class _Ids(dict[_Key, int]):
    """The number of each key, given to keys in the order they are first looked up."""

    def __missing__(self, key: _Key) -> int:
        self[key] = number = len(self)
        return number


# The names of the columns of numbers, a row of numbers of ids for each column of labels, the
# cluster and with ``SEGMENT`` the segment, and the numbers, a row to a round
Chunks = Iterator[tuple[tuple[str, ...], est.IntArray, est.FloatArray]]
# The ids of each column of labels
Labels = dict[str, _Ids[str]]


def _sums(path: Path, chunks: Callable[[Path, Labels], Chunks]) -> est.Clusters:
    """``read_logs`` from the ``chunks`` of ``path``."""
    ids: Labels = {"cluster": _Ids(), SEGMENT: _Ids()}
    # The clusters in a segment, as the segment's number times 2^40 plus the cluster's
    pairs: _Ids[int] = _Ids()
    parts: est.FloatArray | None = None
    totals: est.FloatArray | None = None
    known: est.FloatArray | None = None
    weights: est.FloatArray | None = None
    lowest, usual = 1.0, None
    paid: float | None = None
    copies = np.zeros((3, 4))
    for names, labels, values in chunks(path, ids):
        col = dict(zip(names, values.T, strict=True))
        propensity = col["propensity"]
        logged = est.Logged(
            col["reward"],
            col["target_prob"] / propensity,
            col.get("q_logged"),
            col.get("q_target"),
            labels[0],
            current_weight=col["current_prob"] / propensity if "current_prob" in col else None,
            q_current=col.get("q_current"),
            propensity=propensity,
            propensity_target=col.get(KNOWN),
            cost=col.get(COST),
        )
        totals = est.add(totals, len(ids["cluster"]), logged.cluster, logged.terms(), False)
        own = logged.known()
        if own is not None:
            known = est.add(known, len(ids["cluster"]), logged.cluster, own, True)
        if len(labels) > 1:
            keys = map(pairs.__getitem__, ((labels[1] << 40) + labels[0]).tolist())
            pair = np.fromiter(keys, np.int64, len(propensity))
            parts = est.add(parts, len(pairs), pair, logged.mean_terms(), own is not None)
        # The most common reward of the first ROWS rounds. Where the file has a more common one,
        # both are too frequent for the rounds with another reward to be few
        usual = logged.usual() if usual is None else usual
        w = logged.weights(usual)
        if weights is not None:
            largest = np.maximum(w[:, 2], weights[:, 2])
            # The sums of squares to the scale of the largest weight of both
            for x in (w, weights):
                x[:, 1] *= (est.scale(x[:, 2]) / est.scale(largest)) ** 2
            w[:, :2] += weights[:, :2]
            w[:, 2] = largest
        weights = w
        lowest = min(lowest, logged.lowest())
        copies += logged.copies()
        if logged.cost is not None:
            paid = (paid or 0.0) + float(logged.cost.sum())
    if totals is None or weights is None or usual is None:
        raise ValueError(f"{path}: expected at least one round, found none")
    order = _order(ids["cluster"])
    segments = None
    if parts is not None:
        segment, cluster = np.divmod(np.fromiter(pairs, np.int64, len(pairs)), 1 << 40)
        # The place of each segment and cluster among the sorted ids
        place = [np.argsort(o) for o in (_order(ids[SEGMENT]), order)]
        segment, cluster = place[0][segment], place[1][cluster]
        rows = np.lexsort((cluster, segment))
        segments = est.split(sorted(ids[SEGMENT]), segment[rows], parts.T[rows])
    known = None if known is None else known.T[order]
    return est.Clusters.of(totals.T[order], weights, usual, lowest, segments, known, paid, copies)


def _order(ids: _Ids[str]) -> est.IntArray:
    """The numbers of the ids in the sorted order of the ids."""
    return np.array([ids[x] for x in sorted(ids)], dtype=np.int64)


def _columns(path: Path, header: list[str]) -> tuple[tuple[str, ...], list[int]]:
    """The names of the columns read from a file with ``header``, the cluster and the segment
    first, and their positions in it."""
    missing = [c for c in COLUMNS if c not in header]
    if missing:
        raise ValueError(
            f"{path}: expected the columns {', '.join(COLUMNS)}; missing {missing} "
            f"in the header {header}. Rename your columns to these or add them; for a verdict add "
            f"{CURRENT[0]} too, a copy of propensity if the policy you run wrote the log: {USAGE}"
        )
    model = any(c in header for c in (*MODEL, "q_current"))
    current = (CURRENT if model else CURRENT[:1]) if any(c in header for c in CURRENT) else ()
    optional = (MODEL if model else ()) + current
    absent = [c for c in optional if c not in header]
    if absent:
        step = (
            f". If the policy you run wrote the log, copy propensity to {CURRENT[0]} and q_logged "
            f"to {CURRENT[1]}"
        )
        raise ValueError(
            f"{path}: expected {', '.join(optional)} together; missing {absent}"
            f"{step * (set(absent) <= set(CURRENT))}"
        )
    names = COLUMNS[:1] + (SEGMENT,) * (SEGMENT in header) + COLUMNS[1:] + optional
    names += tuple(c for c in (KNOWN, COST) if c in header)
    repeated = [c for c in names if header.count(c) > 1]
    if repeated:
        raise ValueError(
            f"{path}: expected each column once; found {repeated} twice or more in the "
            f"header {header}"
        )
    return names, [header.index(c) for c in names]


def _numbers(names: tuple[str, ...]) -> int:
    """Where the columns of numbers start in ``names``, after the labels."""
    return names.index(COLUMNS[1])


def _chunks(path: Path, ids: Labels) -> Chunks:
    """``_rounds`` with the rows checked and converted by column. A bad round stops it with an
    error that names no line."""
    # utf-8-sig also reads a file that starts with a byte order mark, as spreadsheets write
    with path.open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f), [])
        names, index = _columns(path, header)
        first = _numbers(names)
        labels: list[est.IntArray] = []
        values: list[est.FloatArray] = []
        held = 0
        for fields, stride in _fields(f, len(header)):
            c, v = _convert(fields, stride, names, index, ids)
            labels.append(c)
            values.append(v)
            held += v.shape[1]
            # Chunks of ROWS rounds, as _rounds gives them, so that the weights add up alike
            while held >= ROWS:
                c, v = np.concatenate(labels, axis=1), np.concatenate(values, axis=1)
                yield names[first:], c[:, :ROWS], v[:, :ROWS].T
                labels, values, held = [c[:, ROWS:]], [v[:, ROWS:]], held - ROWS
        if held:
            yield names[first:], np.concatenate(labels, axis=1), np.concatenate(values, axis=1).T


def _fields(f: TextIO, width: int) -> Iterator[tuple[list[str], int]]:
    """The fields of the rows of ``f`` that are not blank, one list for each ``BLOCK`` lines,
    with the number of fields from a row to the next, and an error for a row with another number
    of fields than ``width``. Lines are split at commas, as ``csv`` splits a line without quotes,
    with a field "\\n" after each row, until a block has a quote, a NUL or a line longer than
    ``csv``'s field limit; ``csv`` reads the lines from that block on."""
    while lines := list(islice(f, min(BLOCK, ROWS))):
        text = "".join(lines)
        if '"' in text or "\0" in text or max(map(len, lines)) > csv.field_size_limit():
            break
        if "\r" in text:
            text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = text.strip("\n")
        while "\n\n" in text:
            text = text.replace("\n\n", "\n")
        rows = text.count("\n") + 1 if text else 0
        fields = (text + "\n").replace("\n", ",\n,").split(",") if text else [""]
        # Each row has width fields when the fields "\n" are the last of every width + 1
        if len(fields) != rows * (width + 1) + 1 or fields[width :: width + 1].count("\n") != rows:
            raise ValueError("a row with another number of fields")
        fields.pop()
        yield fields, width + 1
    else:
        return
    reader = csv.reader(chain(lines, f))
    while block := list(islice(reader, min(BLOCK, ROWS))):
        if set(map(len, block)) - {0, width}:
            raise ValueError("a row with another number of fields")
        yield list(chain.from_iterable(block)), width


def _convert(
    fields: list[str], stride: int, names: tuple[str, ...], index: list[int], ids: Labels
) -> tuple[est.IntArray, est.FloatArray]:
    """The numbers of the labels and the values of the rounds whose ``fields`` follow each other,
    ``stride`` fields from one round to the next, as ``_rounds`` gives them but a column to a
    row, and an error at the first check that one of them fails. ``names`` are read at ``index``."""
    rows, first = len(fields) // stride, _numbers(names)
    numbers = np.empty((first, rows), dtype=np.int64)
    for j, (name, i) in enumerate(zip(names[:first], index[:first], strict=True)):
        numbers[j] = np.fromiter(map(ids[name].__getitem__, fields[i::stride]), np.int64, rows)
        if "" in ids[name]:
            raise ValueError(f"an empty {name}")
    values = np.empty((len(index) - first, rows))
    for j, i in enumerate(index[first:]):
        values[j] = np.fromiter(map(float, fields[i::stride]), np.float64, rows)
    probabilities = [i for i, c in enumerate(names[first:]) if c in ("target_prob", "current_prob")]
    propensity, chances = values[1], values[probabilities]
    if KNOWN in names:
        # ``est.Logged`` compares it with the propensity where the target's action was logged
        known, target = values[names.index(KNOWN) - first], values[2]
        if not (((known >= 0) & (known <= 1)).all() and ((target == 0) | (target == 1)).all()):
            raise ValueError("a target that picks at random, or a value outside its range")
    if not (
        (np.abs(values) <= HUGE).all()
        and ((propensity > 0) & (propensity <= 1)).all()
        and ((chances >= 0) & (chances <= 1)).all()
        and (chances <= propensity * LARGEST).all()
    ):
        raise ValueError("a value that is not a finite number or outside its range")
    return numbers, values


def _rounds(path: Path, ids: Labels) -> Chunks:
    """The rounds of ``path``, up to ``ROWS`` at a time: the names of the columns of numbers, the
    number of each round's cluster and segment, entered in ``ids`` in the order they first appear,
    and its values of those columns. Each row is checked as it is read, and the first bad one stops
    it with an error that names its line."""
    labels: list[list[int]] = []
    values: list[list[float]] = []
    with path.open(encoding="utf-8-sig", errors="surrogateescape", newline="") as f:
        reader = csv.reader(_utf8(f))
        header = next(reader, [])
        names, index = _columns(path, header)
        first = _numbers(names)
        for fields in reader:
            line = reader.line_num
            if not fields:
                continue
            if len(fields) != len(header):
                raise ValueError(f"line {line}: expected {len(header)} fields, found {len(fields)}")
            found = [fields[i] for i in index]
            for name, label in zip(names[:first], found, strict=False):
                if not label:
                    expected = "a label" if name == SEGMENT else "an id"
                    raise ValueError(
                        f"line {line}, {name}: expected {expected}, found an empty field; {FILL}"
                    )
            pairs = zip(found[first:], names[first:], strict=True)
            row = [_number(text, c, line) for text, c in pairs]
            if not 0 < row[1] <= 1:
                raise ValueError(f"line {line}, propensity: expected (0, 1], found {row[1]!r}")
            for c, value in zip(names[first:], row, strict=True):
                if c not in ("target_prob", "current_prob"):
                    continue
                if not 0 <= value <= 1:
                    raise ValueError(f"line {line}, {c}: expected [0, 1], found {value!r}")
                if value > row[1] * LARGEST:
                    raise ValueError(
                        f"line {line}, propensity: expected a weight {c} / propensity whose "
                        f"square is a finite number, found {row[1]!r}"
                    )
            if KNOWN in names:
                known = row[names.index(KNOWN) - first]
                if not 0 <= known <= 1:
                    raise ValueError(f"line {line}, {KNOWN}: expected [0, 1], found {known!r}")
                if row[2] not in (0, 1):
                    raise ValueError(
                        f"line {line}, target_prob: expected 0 or 1, since {KNOWN} is for a target "
                        f"that always picks one action, found {row[2]!r}"
                    )
                if row[2] and abs(row[2] / row[1] * known - 1) > est.SAME:
                    raise ValueError(
                        f"line {line}, {KNOWN}: expected the propensity {row[1]!r}, since the "
                        f"target's action was logged, found {known!r}"
                    )
            if COST in names and row[names.index(COST) - first] < 0:
                raise ValueError(
                    f"line {line}, {COST}: expected 0 or more, found "
                    f"{row[names.index(COST) - first]!r}; write what the push cost, and the "
                    "command takes it off the reward"
                )
            labels.append([ids[c][text] for c, text in zip(names[:first], found, strict=False)])
            values.append(row)
            if len(values) == ROWS:
                yield names[first:], np.array(labels, dtype=np.int64).T, np.array(values)
                labels, values = [], []
    if values:
        yield names[first:], np.array(labels, dtype=np.int64).T, np.array(values)


def _utf8(lines: Iterable[str]) -> Iterator[str]:
    """``lines`` of a file read with ``errors="surrogateescape"``, stopping at the first that
    is not UTF-8 with an error that gives its number and the byte."""
    for line, text in enumerate(lines, 1):
        if not text.isascii():
            try:
                text.encode("utf-8")
            except UnicodeEncodeError as e:
                byte = ord(text[e.start]) - 0xDC00
                raise ValueError(
                    f"line {line}: expected UTF-8, found the byte {byte:#04x}; "
                    "save the file as UTF-8"
                ) from None
        yield text


def _json(result: dict[str, object]) -> str:
    """``result`` as JSON, a number to a line and a segment to a line."""
    return re.sub(
        r'\{\n +"rounds": [^{}]*\}',
        lambda found: json.dumps(json.loads(found[0])),
        json.dumps(result, indent=1),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="push-lab-ope",
        description="Off-policy estimates with intervals for logged rounds. With current_prob the "
        "output starts with verdict: target_better, target_worse, cannot_tell or unreadable, the "
        "last with a warning that says why. A reason after cannot_tell says what the log lacks.",
        epilog=f"The CSV format, the output and the Python use: {USAGE}",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "logs",
        type=Path,
        nargs="?",
        help=f"CSV file with the columns {', '.join(COLUMNS)}, for DM and DR the outcome model's "
        f"{' and '.join(MODEL)} and, to compare the target with the current policy, "
        f"{CURRENT[0]} and, with the model's columns, {CURRENT[1]}. With {SEGMENT}, any label "
        "of a group that the sender may treat differently, the output also judges each segment. "
        f"With {KNOWN}, the sender's probability of the target's action in each round, a rare "
        f"action elsewhere in the log does not hide a fault. With {COST}, what each round cost, "
        "the answer is about the reward less the cost",
    )
    source.add_argument("--example", action="store_true", help="use the example logs shipped")
    parser.add_argument(
        "--samples",
        type=int,
        default=est.SAMPLES,
        help=f"bootstrap resamples (default {est.SAMPLES})",
    )
    parser.add_argument("--seed", type=int, default=0, help="bootstrap seed (default 0)")
    args = parser.parse_args(argv)
    if args.samples < est.MIN_SAMPLES:
        parser.error(f"--samples: expected at least {est.MIN_SAMPLES}, found {args.samples}")
    if args.seed < 0:
        parser.error(f"--seed: expected 0 or more, found {args.seed}")
    try:
        if args.example:
            with resources.as_file(resources.files("push_lab_ope").joinpath(*EXAMPLE)) as path:
                logged = read_logs(path)
        else:
            logged = read_logs(args.logs)
        result = est.evaluate(logged, args.samples, args.seed)
    except (OSError, ValueError, csv.Error) as e:
        print(f"push-lab-ope: {e}", file=sys.stderr)
        return 1
    if "warning" in result:
        print(f"push-lab-ope: warning: {result['warning']}", file=sys.stderr)
    print(_json(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
