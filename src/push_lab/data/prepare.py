"""Convert downloaded datasets to Parquet."""

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from push_lab.data import duolingo, kuairand, obd, paths, uplift_trials
from push_lab.data.sources import CRITEO_UPLIFT, HILLSTROM, KUAIRAND_PURE, OBD_FULL
from push_lab.runtime import code_commit


def _kuairand(root: Path) -> list[Path]:
    raw = paths.raw_dir(root, "kuairand")
    return kuairand.convert(
        raw / KUAIRAND_PURE.filename, raw / "extracted", paths.processed_dir(root, "kuairand")
    )


def _hillstrom(root: Path) -> list[Path]:
    csv = paths.raw_dir(root, "hillstrom") / HILLSTROM.filename
    out = paths.processed_dir(root, "hillstrom") / "hillstrom.parquet"
    return [uplift_trials.convert_hillstrom(csv, out)]


def _criteo(root: Path) -> list[Path]:
    csv_gz = paths.raw_dir(root, "criteo") / CRITEO_UPLIFT.filename
    out = paths.processed_dir(root, "criteo") / "criteo.parquet"
    return [uplift_trials.convert_criteo(csv_gz, out)]


def _obd(root: Path) -> list[Path]:
    return obd.convert(paths.raw_dir(root, "obd"), paths.processed_dir(root, "obd"))


def _obd_full(root: Path) -> list[Path]:
    archive = paths.raw_dir(root, "obd_full") / OBD_FULL.filename
    return obd.convert_full(archive, paths.processed_dir(root, "obd_full"))


def _duolingo(root: Path) -> list[Path]:
    """Records the commit of the conversion code, so it refuses uncommitted code."""
    return duolingo.convert(
        paths.raw_dir(root, "duolingo"),
        paths.processed_dir(root, "duolingo"),
        commit=code_commit(root),
    )


def _duolingo_train(root: Path) -> list[Path]:
    """The training archives only, for the pilot of METHODS 16.2: the report holds the training
    split, no test archive is opened, and the conversion stops at the pilot's line (D083)."""
    return duolingo.convert(
        paths.raw_dir(root, "duolingo"),
        paths.processed_dir(root, "duolingo"),
        rows={"train": duolingo.ROWS["train"]},
        archives={"train": duolingo.ARCHIVES["train"]},
        commit=code_commit(root),
        line=duolingo.PILOT_STOP_LINE_S,
    )


PREPARERS: dict[str, Callable[[Path], list[Path]]] = {
    "kuairand": _kuairand,
    "hillstrom": _hillstrom,
    "criteo": _criteo,
    "obd": _obd,
}
# Run only when named with --only
OPTIONAL: dict[str, Callable[[Path], list[Path]]] = {
    "obd_full": _obd_full,
    "duolingo": _duolingo,
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert downloaded datasets to Parquet.")
    parser.add_argument(
        "--only", nargs="+", choices=sorted(PREPARERS | OPTIONAL), help="datasets to convert"
    )
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository root")
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="with --only duolingo: the training archives only (D083)",
    )
    args = parser.parse_args(argv)
    if args.train_only and args.only != ["duolingo"]:
        parser.error("--train-only goes with --only duolingo")
    for dataset in args.only or sorted(PREPARERS):
        prepare = _duolingo_train if args.train_only else (PREPARERS | OPTIONAL)[dataset]
        for path in prepare(args.root):
            print(f"{dataset}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
