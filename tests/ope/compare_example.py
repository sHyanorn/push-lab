"""Compares an output of ``push-lab-ope --example`` with ``tests/ope/example.json``: the same
keys, booleans and integers, and floats within 1e-12, since the last bit of a matrix product
can differ between platforms.

``python tests/ope/compare_example.py output.json tests/ope/example.json`` exits with 1 on a
difference. It uses the standard library only, so the CI example job runs it without the
project installed.
"""

import json
import sys
from collections.abc import Sequence
from typing import Any

TOLERANCE = 1e-12


def close(found: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        return (
            isinstance(found, dict)
            and found.keys() == expected.keys()
            and all(close(found[k], expected[k]) for k in expected)
        )
    if isinstance(expected, float):
        return (
            isinstance(found, int | float)
            and not isinstance(found, bool)
            and abs(found - expected) <= TOLERANCE
        )
    return type(found) is type(expected) and bool(found == expected)


def main(argv: Sequence[str] | None = None) -> int:
    found_path, expected_path = sys.argv[1:] if argv is None else argv
    with open(found_path, encoding="utf-8") as f, open(expected_path, encoding="utf-8") as g:
        found, expected = json.load(f), json.load(g)
    if not close(found, expected):
        print(f"{found_path} differs from {expected_path} by more than {TOLERANCE}")
        return 1
    print(f"{found_path} matches {expected_path} within {TOLERANCE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
