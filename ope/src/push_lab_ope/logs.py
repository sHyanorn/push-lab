"""The estimators of ``estimators`` on logs of your own, read from a CSV file (USAGE.md).

``push-lab-ope logs.csv`` reads one row per logged round with the columns of ``COLUMNS`` and
``MODEL`` and prints ``estimators.evaluate`` as JSON: DM, IPS, SNIPS and DR with 95% percentile
intervals over resamples of whole clusters, the inconclusive flag, the number of clusters, the
effective sample size, the largest weight and the mean weight with its interval. Without the
columns of ``MODEL`` it gives IPS and SNIPS alone. With ``current_prob``, and ``q_current`` when
the file has the columns of ``MODEL``, it adds each estimator's value for the current policy and
the difference target minus current with its interval, that policy's effective sample size,
largest and mean weight, and a ``verdict``, the answer of USAGE.md's reading rule. Logs with fewer
than two clusters give no intervals and stop with an error; fewer than 50, fewer than 50 in which
the two policies' weights differ, or an effective sample size below 50 for either policy add a
warning, also printed to stderr. Resamples whose weights sum to 0 leave SNIPS without intervals
and add a warning, and a policy whose weights are all 0 stops with an error. The weight of a round
is ``target_prob / propensity``. With two to ``TARGETS`` columns target_prob_<name> in place of
target_prob, each with q_target_<name> in place of q_target, and current_prob, it compares every
target with the current policy under joint intervals and gives that output per target (D102).
``push-lab-ope --example`` does the same on the synthetic logs shipped in ``example/logs.csv``,
written by ``ope/tests/example_logs.py``.
"""

import argparse
import csv
import json
import math
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import replace
from importlib import resources
from itertools import chain, islice
from pathlib import Path
from typing import TextIO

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
# For several targets, target_prob_<name> and q_target_<name> in place of target_prob and q_target
TARGET = "target_prob_"
EXAMPLE = ("example", "logs.csv")
USAGE = "https://github.com/sHyanorn/push-lab/blob/main/USAGE.md"
# Rounds read before they are added to the sums per cluster
ROWS = 100_000
# Lines read at a time on the way to ROWS rounds, at most ROWS
BLOCK = 10_000
# Largest weight whose square is a finite number, as the effective sample size needs
LARGEST = math.sqrt(sys.float_info.max)
# Largest absolute value read, so that differences of values and of estimates are finite
HUGE = sys.float_info.max / 4


def _number(text: str, column: str, line: int) -> float:
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"line {line}, {column}: expected a number, found {text!r}") from None
    if not math.isfinite(value):
        raise ValueError(f"line {line}, {column}: expected a finite number, found {text!r}")
    if abs(value) > HUGE:
        raise ValueError(
            f"line {line}, {column}: expected a number of at most {HUGE:.3g} in absolute value, "
            f"found {text!r}"
        )
    return value


def read_logs(path: Path) -> est.Clusters | dict[str, est.Clusters]:
    """The rounds of a CSV file whose header names every column of ``COLUMNS``, both or
    neither of ``MODEL`` and, for a current policy, current_prob and with ``MODEL`` q_current,
    summed per cluster as they are read, so memory grows with the number of clusters, not of
    rounds; other columns and blank lines are ignored. Columns target_prob_<name>, with
    q_target_<name> for each where ``MODEL`` is given, take the place of target_prob and
    q_target, and two to ``TARGETS`` of them, which need current_prob, give the sums of each
    target by name, all with the same current policy. The clusters are in the sorted order of
    their ids. Blocks of ``BLOCK`` lines are checked and converted by column and added to the
    sums ``ROWS`` rounds at a time; a file with a bad round is read again row by row, which stops
    at the first bad line and names it. A path that is not a regular file, such as a pipe, cannot
    be read twice and is read row by row from the start."""
    if not path.is_file():
        return _sums(path, _rounds)
    try:
        return _sums(path, _chunks)
    except (ValueError, csv.Error):
        return _sums(path, _rounds)


Chunks = Iterator[tuple[tuple[str, ...], est.IntArray, est.FloatArray]]


def _sums(
    path: Path, chunks: Callable[[Path, dict[str, int]], Chunks]
) -> est.Clusters | dict[str, est.Clusters]:
    """``read_logs`` from the ``chunks`` of ``path``."""
    ids: dict[str, int] = _Ids()
    totals: est.FloatArray | None = None
    weights: list[est.FloatArray] = []
    names: tuple[str, ...] = ()
    for names, clusters, values in chunks(path, ids):
        col = dict(zip(names, values.T, strict=True))
        propensity = col["propensity"]
        logged = [
            est.Logged(
                col["reward"],
                col[f"target_prob{suffix}"] / propensity,
                col.get("q_logged"),
                col.get(f"q_target{suffix}"),
                clusters,
                current_weight=col["current_prob"] / propensity if "current_prob" in col else None,
                q_current=col.get("q_current"),
            )
            for suffix in _suffixes(names)
        ]
        # The terms of the first target and the current policy, then of each other target its
        # own five and whether its weights differ from the current policy's
        terms = [logged[0].terms(), *(t.terms()[:, [0, 1, 2, 3, 4, 10]] for t in logged[1:])]
        totals = _add(totals, len(ids), clusters, np.hstack(terms))
        found = [t.weights() for t in logged]
        if weights:
            for w, before in zip(found, weights, strict=True):
                largest = np.maximum(w[:, 2], before[:, 2])
                # The sums of squares to the scale of the largest weight of both
                for x in (w, before):
                    x[:, 1] *= (est.scale(x[:, 2]) / est.scale(largest)) ** 2
                w[:, :2] += before[:, :2]
                w[:, 2] = largest
        weights = found
    if totals is None:
        raise ValueError(f"{path}: expected at least one round, found none")
    order = [ids[c] for c in sorted(ids)]
    table = totals.T[order]
    first = est.Clusters.of(table[:, :11] if len(weights) > 1 else table, weights[0])
    if len(weights) == 1:
        return first
    out = {_suffixes(names)[0][1:]: first}
    for j, suffix in enumerate(_suffixes(names)[1:]):
        own = table[:, 11 + 6 * j : 17 + 6 * j]
        out[suffix[1:]] = replace(
            est.Clusters.of(own[:, :5], weights[j + 1][:1]),
            current=first.current,
            differ=int((own[:, 5] > 0).sum()),
        )
    return out


def _probability(column: str) -> bool:
    """Whether a column read is a policy's probability of the logged action."""
    return column == "current_prob" or column.startswith("target_prob")


def _suffixes(names: Sequence[str]) -> list[str]:
    """What follows target_prob in the names of the target columns of ``names``: "" for
    target_prob, "_<name>" for target_prob_<name>."""
    return [c.removeprefix("target_prob") for c in names if c.startswith("target_prob")]


class _Ids(dict[str, int]):
    """The number of each cluster id, given to ids in the order they are first looked up."""

    def __missing__(self, key: str) -> int:
        self[key] = number = len(self)
        return number


def _columns(path: Path, header: list[str]) -> tuple[tuple[str, ...], list[int]]:
    """The names of the columns read from a file with ``header``, the cluster first, and their
    positions in it."""
    targets = tuple(dict.fromkeys(c for c in header if c.startswith(TARGET)))
    if targets and "target_prob" in header:
        raise ValueError(
            f"{path}: expected target_prob or target_prob_<name> columns, not both; found "
            f"{['target_prob', *targets]}"
        )
    bad = [c for c in targets if not est.NAME.fullmatch(c.removeprefix(TARGET))]
    if bad:
        raise ValueError(
            f"{path}: expected target_prob_<name> columns with a name of letters, digits and "
            f"underscores; found {bad}"
        )
    if len(targets) > est.TARGETS:
        raise ValueError(
            f"{path}: expected at most {est.TARGETS} target_prob_<name> columns, "
            f"found {len(targets)}"
        )
    required = COLUMNS[:-1] + targets if targets else COLUMNS
    missing = [c for c in required if c not in header]
    if missing:
        raise ValueError(
            f"{path}: expected the columns {', '.join(COLUMNS)}; missing {missing} "
            f"in the header {header}"
        )
    if len(targets) > 1 and "current_prob" not in header:
        raise ValueError(
            f"{path}: expected current_prob to compare the {len(targets)} targets with"
        )
    model_columns = (
        ("q_logged", *(f"q_target_{c.removeprefix(TARGET)}" for c in targets)) if targets else MODEL
    )
    model = any(c in header for c in (*model_columns, "q_current"))
    current = (CURRENT if model else CURRENT[:1]) if any(c in header for c in CURRENT) else ()
    optional = (model_columns if model else ()) + current
    absent = [c for c in optional if c not in header]
    if absent:
        raise ValueError(f"{path}: expected {', '.join(optional)} together; missing {absent}")
    names = required + optional
    repeated = [c for c in names if header.count(c) > 1]
    if repeated:
        raise ValueError(
            f"{path}: expected each column once; found {repeated} twice or more in the "
            f"header {header}"
        )
    return names, [header.index(c) for c in names]


def _chunks(path: Path, ids: dict[str, int]) -> Chunks:
    """``_rounds`` with the rows checked and converted by column. A bad round stops it with an
    error that names no line."""
    # utf-8-sig also reads a file that starts with a byte order mark, as spreadsheets write
    with path.open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f), [])
        names, index = _columns(path, header)
        probabilities = [i for i, c in enumerate(names[1:]) if _probability(c)]
        clusters: list[est.IntArray] = []
        values: list[est.FloatArray] = []
        held = 0
        for fields, stride in _fields(f, len(header)):
            c, v = _convert(fields, stride, index, probabilities, ids)
            clusters.append(c)
            values.append(v)
            held += len(c)
            # Chunks of ROWS rounds, as _rounds gives them, so that the weights add up alike
            while held >= ROWS:
                c, v = np.concatenate(clusters), np.concatenate(values, axis=1)
                yield names[1:], c[:ROWS], v[:, :ROWS].T
                clusters, values, held = [c[ROWS:]], [v[:, ROWS:]], held - ROWS
        if held:
            yield names[1:], np.concatenate(clusters), np.concatenate(values, axis=1).T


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
    fields: list[str],
    stride: int,
    index: list[int],
    probabilities: list[int],
    ids: dict[str, int],
) -> tuple[est.IntArray, est.FloatArray]:
    """The cluster numbers and values of the rounds whose ``fields`` follow each other,
    ``stride`` fields from one round to the next, as ``_rounds`` gives them but a column to a
    row, and an error at the first check that one of them fails."""
    rows = len(fields) // stride
    numbers = np.array(list(map(ids.__getitem__, fields[index[0] :: stride])), dtype=np.int64)
    if "" in ids:
        raise ValueError("an empty cluster id")
    values = np.empty((len(index) - 1, rows))
    for j, i in enumerate(index[1:]):
        values[j] = np.fromiter(map(float, fields[i::stride]), np.float64, rows)
    propensity, chances = values[1], values[probabilities]
    if not (
        (np.abs(values) <= HUGE).all()
        and ((propensity > 0) & (propensity <= 1)).all()
        and ((chances >= 0) & (chances <= 1)).all()
        and (chances <= propensity * LARGEST).all()
    ):
        raise ValueError("a value that is not a finite number or outside its range")
    return numbers, values


def _rounds(path: Path, ids: dict[str, int]) -> Chunks:
    """The rounds of ``path``, up to ``ROWS`` at a time: the names of the columns read after
    the cluster, the number of each round's cluster, entered in ``ids`` in the order the
    clusters first appear, and its values of those columns. Each row is checked as it is read,
    and the first bad one stops it with an error that names its line."""
    clusters: list[int] = []
    values: list[list[float]] = []
    with path.open(encoding="utf-8-sig", errors="surrogateescape", newline="") as f:
        reader = csv.reader(_utf8(f))
        header = next(reader, [])
        names, index = _columns(path, header)
        for fields in reader:
            line = reader.line_num
            if not fields:
                continue
            if len(fields) != len(header):
                raise ValueError(f"line {line}: expected {len(header)} fields, found {len(fields)}")
            cluster_id, *numbers = (fields[i] for i in index)
            if not cluster_id:
                raise ValueError(f"line {line}, cluster: expected an id, found an empty field")
            row = [_number(text, c, line) for text, c in zip(numbers, names[1:], strict=True)]
            if not 0 < row[1] <= 1:
                raise ValueError(f"line {line}, propensity: expected (0, 1], found {row[1]!r}")
            for c, value in zip(names[1:], row, strict=True):
                if not _probability(c):
                    continue
                if not 0 <= value <= 1:
                    raise ValueError(f"line {line}, {c}: expected [0, 1], found {value!r}")
                if value > row[1] * LARGEST:
                    raise ValueError(
                        f"line {line}, propensity: expected a weight {c} / propensity whose "
                        f"square is a finite number, found {row[1]!r}"
                    )
            clusters.append(ids.setdefault(cluster_id, len(ids)))
            values.append(row)
            if len(values) == ROWS:
                yield names[1:], np.array(clusters, dtype=np.int64), np.array(values)
                clusters, values = [], []
    if values:
        yield names[1:], np.array(clusters, dtype=np.int64), np.array(values)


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


def _add(
    totals: est.FloatArray | None, k: int, cluster: est.IntArray, terms: est.FloatArray
) -> est.FloatArray:
    """``totals`` of ``k`` clusters, a row to a term, with the ``terms`` of rounds in
    ``cluster`` added. Each cluster's total comes first in its new sum, so the totals equal the
    sums over all rounds in one pass to the last bit."""
    grown = np.zeros((terms.shape[1], k))
    if totals is not None:
        grown[:, : totals.shape[1]] = totals
    # The clusters present and the place of each round's among them, as np.unique gives them
    seen = np.bincount(cluster, minlength=k) > 0
    present = np.flatnonzero(seen)
    keys = np.concatenate([np.arange(len(present)), (np.cumsum(seen) - 1)[cluster]])
    for j, (before, t) in enumerate(zip(grown[:, present], terms.T, strict=True)):
        grown[j, present] = np.bincount(keys, weights=np.concatenate([before, t]))
    return grown


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="push-lab-ope",
        description="Off-policy estimates with intervals for logged rounds.",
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
        f"{CURRENT[0]} and, with the model's columns, {CURRENT[1]}; to compare 2 to "
        f"{est.TARGETS} targets at once, target_prob_<name> and q_target_<name> for each in place "
        "of target_prob and q_target, with a name of letters, digits and underscores, and "
        f"{CURRENT[0]}",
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
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
