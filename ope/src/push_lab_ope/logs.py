"""The estimators of ``estimators`` on logs of your own, read from a CSV file (USAGE.md).

``push-lab-ope logs.csv`` reads one row per logged round with the columns of ``COLUMNS`` and
``MODEL`` and prints ``estimators.evaluate`` as JSON: DM, IPS, SNIPS and DR with 95% percentile
intervals over resamples of whole clusters, the inconclusive flag, the number of clusters, the
effective sample size and the largest weight. Without the columns of ``MODEL`` it gives IPS and
SNIPS alone. With ``current_prob``, and ``q_current`` when the file has the columns of ``MODEL``,
it adds each estimator's value for the current policy and the difference target minus current with
its interval, that policy's effective sample size and largest weight, and a ``verdict``, the answer
of USAGE.md's reading rule. Logs with fewer than two clusters give no intervals and stop with an
error; fewer than 50, fewer than 50 in which the two policies' weights differ, or an effective
sample size below 50 for either policy add a warning, also printed to stderr. Resamples whose
weights sum to 0 leave SNIPS without intervals and add a warning, and a policy whose weights are
all 0 stops with an error. The weight of a round is ``target_prob / propensity``.
``push-lab-ope --example`` does the same on the synthetic logs shipped in ``example/logs.csv``,
written by ``ope/tests/example_logs.py``.
"""

import argparse
import csv
import json
import math
import sys
from collections.abc import Iterable, Iterator, Sequence
from importlib import resources
from pathlib import Path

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
EXAMPLE = ("example", "logs.csv")
USAGE = "https://github.com/sHyanorn/push-lab/blob/main/USAGE.md"
# Rounds read before they are added to the sums per cluster
ROWS = 100_000
# Fewest resamples the command takes: with fewer, the 2.5% and 97.5% percentiles rest on a few
# resamples each, and one resample gave an interval of a single value
SAMPLES = 100


def _number(text: str, column: str, line: int) -> float:
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"line {line}, {column}: expected a number, found {text!r}") from None
    if not math.isfinite(value):
        raise ValueError(f"line {line}, {column}: expected a finite number, found {text!r}")
    return value


def read_logs(path: Path) -> est.Clusters:
    """The rounds of a CSV file whose header names every column of ``COLUMNS``, both or
    neither of ``MODEL`` and, for a current policy, current_prob and with ``MODEL`` q_current,
    summed per cluster as they are read, so memory grows with the number of clusters, not of
    rounds; other columns and blank lines are ignored. The clusters are in the sorted order of
    their ids."""
    ids: dict[str, int] = {}
    totals: est.FloatArray | None = None
    weights: est.FloatArray | None = None
    for names, clusters, values in _rounds(path, ids):
        col = dict(zip(names, np.array(values).T, strict=True))
        propensity = col["propensity"]
        logged = est.Logged(
            col["reward"],
            col["target_prob"] / propensity,
            col.get("q_logged"),
            col.get("q_target"),
            np.array(clusters, dtype=np.int64),
            current_weight=col["current_prob"] / propensity if "current_prob" in col else None,
            q_current=col.get("q_current"),
        )
        totals = _add(totals, len(ids), logged.cluster, logged.terms())
        w = logged.weights()
        if weights is not None:
            w[:, :2] += weights[:, :2]
            w[:, 2] = np.maximum(w[:, 2], weights[:, 2])
        weights = w
    if totals is None or weights is None:
        raise ValueError(f"{path}: expected at least one round, found none")
    order = [ids[c] for c in sorted(ids)]
    return est.Clusters.of(totals[order], weights)


def _rounds(
    path: Path, ids: dict[str, int]
) -> Iterator[tuple[tuple[str, ...], list[int], list[list[float]]]]:
    """The rounds of ``path``, up to ``ROWS`` at a time: the names of the columns read after
    the cluster, the number of each round's cluster, entered in ``ids`` in the order the
    clusters first appear, and its values of those columns."""
    clusters: list[int] = []
    values: list[list[float]] = []
    # utf-8-sig also reads a file that starts with a byte order mark, as spreadsheets write
    with path.open(encoding="utf-8-sig", errors="surrogateescape", newline="") as f:
        reader = csv.reader(_utf8(f))
        header = next(reader, [])
        missing = [c for c in COLUMNS if c not in header]
        if missing:
            raise ValueError(
                f"{path}: expected the columns {', '.join(COLUMNS)}; missing {missing} "
                f"in the header {header}"
            )
        model = any(c in header for c in (*MODEL, "q_current"))
        current = (CURRENT if model else CURRENT[:1]) if any(c in header for c in CURRENT) else ()
        optional = (MODEL if model else ()) + current
        absent = [c for c in optional if c not in header]
        if absent:
            raise ValueError(f"{path}: expected {', '.join(optional)} together; missing {absent}")
        names = COLUMNS + optional
        repeated = [c for c in names if header.count(c) > 1]
        if repeated:
            raise ValueError(
                f"{path}: expected each column once; found {repeated} twice or more in the "
                f"header {header}"
            )
        index = [header.index(c) for c in names]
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
                if c in ("target_prob", "current_prob") and not 0 <= value <= 1:
                    raise ValueError(f"line {line}, {c}: expected [0, 1], found {value!r}")
            clusters.append(ids.setdefault(cluster_id, len(ids)))
            values.append(row)
            if len(values) == ROWS:
                yield names[1:], clusters, values
                clusters, values = [], []
    if values:
        yield names[1:], clusters, values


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
    """``totals`` of ``k`` clusters with the ``terms`` of rounds in ``cluster`` added. Each
    cluster's total comes first in its new sum, so the totals equal the sums over all rounds in
    one pass to the last bit."""
    grown = np.zeros((k, terms.shape[1]))
    if totals is not None:
        grown[: len(totals)] = totals
    present, idx = np.unique(cluster, return_inverse=True)
    keys = np.concatenate([np.arange(len(present)), idx])
    sums = [
        np.bincount(keys, weights=np.concatenate([before, t]))
        for before, t in zip(grown[present].T, terms.T, strict=True)
    ]
    grown[present] = np.stack(sums, axis=1)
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
        f"{CURRENT[0]} and, with the model's columns, {CURRENT[1]}",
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
    if args.samples < SAMPLES:
        parser.error(f"--samples: expected at least {SAMPLES}, found {args.samples}")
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
