"""The estimators of ``estimators`` on logs of your own, read from a CSV file (USAGE.md).

``push-lab-ope logs.csv`` reads one row per logged round with the columns of ``COLUMNS``
and prints ``estimators.evaluate`` as JSON: DM, IPS, SNIPS and DR with 95% percentile
intervals over resamples of whole clusters, the inconclusive flag, the number of clusters, the
effective sample size and the largest weight. With the columns of ``CURRENT`` it adds each
estimator's value for the current policy and the difference target minus current with its
interval. Logs with fewer than two clusters give no intervals and stop with an error; fewer
than 50, or fewer than 50 in which the two policies' weights differ, add a warning, also
printed to stderr. The weight of a round is ``target_prob / propensity``.
``push-lab-ope --example`` does the same on the synthetic logs shipped in ``example/logs.csv``,
written by ``tests/ope/example_logs.py``.
"""

import argparse
import csv
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import replace
from importlib import resources
from pathlib import Path

import numpy as np

from push_lab.ope import estimators as est

# cluster: the unit resampled as a whole (a user id, any text); propensity: b(a_i | x_i) of the
# logged action; target_prob: pi(a_i | x_i); q_logged and q_target: q(x_i, a_i) and q(x_i, pi)
# from an outcome model that did not see the round
COLUMNS = ("cluster", "reward", "propensity", "target_prob", "q_logged", "q_target")
# Optional, together: pi_0(a_i | x_i) and q(x_i, pi_0) of the current policy pi_0
CURRENT = ("current_prob", "q_current")
EXAMPLE = ("example", "logs.csv")


def _number(text: str, column: str, line: int) -> float:
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"line {line}, {column}: expected a number, found {text!r}") from None
    if not math.isfinite(value):
        raise ValueError(f"line {line}, {column}: expected a finite number, found {text!r}")
    return value


def read_logs(path: Path) -> est.Logged:
    """The rounds of a CSV file whose header names every column of ``COLUMNS``, and both or
    neither of ``CURRENT``; other columns and blank lines are ignored. Clusters are numbered in
    the sorted order of their ids."""
    clusters: list[str] = []
    values: list[list[float]] = []
    # utf-8-sig also reads a file that starts with a byte order mark, as spreadsheets write
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        missing = [c for c in COLUMNS if c not in header]
        if missing:
            raise ValueError(
                f"{path}: expected the columns {', '.join(COLUMNS)}; missing {missing}"
            )
        absent = [c for c in CURRENT if c not in header]
        if len(absent) == 1:
            raise ValueError(
                f"{path}: expected both or neither of {', '.join(CURRENT)}; missing {absent}"
            )
        names = COLUMNS if absent else COLUMNS + CURRENT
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
            clusters.append(cluster_id)
            values.append(row)
    if not values:
        raise ValueError(f"{path}: expected at least one round, found none")
    reward, propensity, target, q_logged, q_target, *current = np.array(values).T
    _, cluster = np.unique(np.array(clusters), return_inverse=True)
    logged = est.Logged(reward, target / propensity, q_logged, q_target, cluster.astype(np.int64))
    if current:
        logged = replace(logged, current_weight=current[0] / propensity, q_current=current[1])
    return logged


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="push-lab-ope", description="Off-policy estimates with intervals for logged rounds."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "logs", type=Path, nargs="?", help="CSV file with the columns " + ", ".join(COLUMNS)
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
    if args.samples < 1:
        parser.error(f"--samples: expected at least 1, found {args.samples}")
    try:
        if args.example:
            with resources.as_file(resources.files("push_lab.ope").joinpath(*EXAMPLE)) as path:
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
