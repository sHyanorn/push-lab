"""``ope/examples/push_log.py``, run as USAGE.md says."""

import csv
import re
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from push_lab_ope import estimators, logs

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "push_log.py"


def _run(*args: str) -> str:
    done = subprocess.run(
        [sys.executable, "-W", "error", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assert done.stderr == ""
    return done.stdout


@pytest.fixture(scope="module")
def example() -> dict[str, Any]:
    return runpy.run_path(str(SCRIPT))


@pytest.fixture(scope="module")
def push_log(example: dict[str, Any]) -> list[dict[str, str]]:
    log: list[dict[str, str]] = example["synthetic_log"]()
    return log


def test_the_example_ends_at_a_verdict_with_and_without_a_model(
    push_log: list[dict[str, str]], tmp_path: Path
) -> None:
    out = _run()
    found = re.findall(r"^(with|without) an outcome model: (\w+)$", out, re.M)
    assert found == [("with", "target_better"), ("without", "target_better")]
    # The same log read from a file gives the same output
    path = tmp_path / "push_log.csv"
    header, first = ",".join(push_log[0]), ",".join(push_log[0].values())
    assert f"    {header}\n    {first}\n" in SCRIPT.read_text("utf-8")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(push_log[0]))
        writer.writeheader()
        writer.writerows(push_log)
    assert _run(str(path)) == out


def test_the_model_does_not_see_the_users_it_scores(
    example: dict[str, Any], push_log: list[dict[str, str]]
) -> None:
    # Reversing one user's opens changes the predictions for other users and none of its own
    user = push_log[0]["user"]
    changed = [
        push | {"opened": str(1 - int(push["opened"]))} if push["user"] == user else push
        for push in push_log
    ]
    before, after = (example["rounds"](log, True) for log in (push_log, changed))
    model = ("q_logged", "q_target", "q_current")
    moved = {
        b["cluster"]
        for b, a in zip(before, after, strict=True)
        if any(b[name] != a[name] for name in model)
    }
    assert moved and user not in moved


def test_the_columns_describe_the_two_policies(
    example: dict[str, Any], push_log: list[dict[str, str]], tmp_path: Path
) -> None:
    path = tmp_path / "logs.csv"
    example["write"](path, example["rounds"](push_log, True))
    out: Any = estimators.evaluate(logs.read_logs(path))
    # The current policy wrote the log, so each of its weights is 1 and its value is the opening
    # rate of the log, also for DR, with q_logged in place of q_current
    opened = sum(int(push["opened"]) for push in push_log) / len(push_log)
    assert out["current_mean_weight"] == {"value": 1.0, "ci_low": 1.0, "ci_high": 1.0}
    for name in ("IPS", "SNIPS", "DR"):
        assert out["estimates"][name]["current"] == pytest.approx(opened)
    assert out["mean_weight"]["ci_low"] < 1 < out["mean_weight"]["ci_high"]
    assert "warning" not in out
