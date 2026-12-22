"""``ope/examples/push_log.py``, run as USAGE.md says."""

import csv
import re
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from push_lab_ope import estimators, logs

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "push_log.py"
Log = list[dict[str, str]]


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


def _file(folder: Path, log: Log) -> str:
    path = folder / "push_log.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(log[0]))
        writer.writeheader()
        writer.writerows(log)
    return str(path)


@pytest.fixture(scope="module")
def example() -> dict[str, Any]:
    return runpy.run_path(str(SCRIPT))


@pytest.fixture(scope="module")
def push_log(example: dict[str, Any]) -> Log:
    log: Log = example["synthetic_log"]()
    return log


def test_the_example_ends_at_a_verdict_with_and_without_a_model(
    push_log: Log, tmp_path: Path
) -> None:
    out = _run()
    # The probabilities are right, so the check of the log prints nothing before the mean weights
    assert re.match(
        r"mean weight of the target: 1\.0\d\d \(0\.9\d\d to 1\.0\d\d\)\n"
        r"mean weight of the current policy: 1\.000 \(1\.000 to 1\.000\)\nwith an outcome model: ",
        out,
    )
    found = re.findall(r"^(with|without) an outcome model: (\w+)$", out, re.M)
    assert found == [("with", "target_better"), ("without", "target_better")]
    # The same log read from a file gives the same output
    header, first = ",".join(push_log[0]), ",".join(push_log[0].values())
    assert f"    {header}\n    {first}\n" in SCRIPT.read_text("utf-8")
    assert _run(_file(tmp_path, push_log)) == out


def test_the_example_prints_the_warnings(push_log: Log, tmp_path: Path) -> None:
    # 40 users, fewer than the 50 clusters below which the output warns
    out = _run(_file(tmp_path, [push for push in push_log if push["user"] < "u0040"]))
    assert out.count("an outcome model: unreadable\n") == 2
    assert out.count("\n  warning: 40 clusters: intervals over fewer than 50 ") == 2


def _sent(log: Log, segment: str, template: str) -> float:
    pushes = [push["template"] for push in log if push["segment"] == segment]
    return pushes.count(template) / len(pushes)


def test_the_check_names_the_share_sent_and_the_probability_stated(
    example: dict[str, Any], push_log: Log
) -> None:
    check = example["check"]
    assert check(push_log) == []
    # One probability wrong in one segment: active users get streak in about 25% of pushes, and the
    # log says 10%. The other cells are right and give no line
    wrong = [
        push | {"probability": "0.1"}
        if (push["segment"], push["template"]) == ("active", "streak")
        else push
        for push in push_log
    ]
    share = f"{100 * _sent(push_log, 'active', 'streak'):.3g}"
    assert share.startswith("25") or share.startswith("24")
    assert check(wrong) == [f"active users got streak in {share}% of pushes, but the log says 10%"]
    # Too high a probability gives a line too, also where it is 1 in every row
    ones = check([push | {"probability": "1"} for push in push_log])
    assert len(ones) == 9 and all(line.endswith("but the log says 100%") for line in ones)


def test_the_check_shows_shares_of_the_log_that_the_mean_weight_hides(
    example: dict[str, Any], push_log: Log
) -> None:
    # The sender picks streak for new users most of the time and the log states each template's
    # share of all pushes
    rng = np.random.default_rng(0)
    by_segment = {"new": (0.1, 0.1, 0.8), "casual": (0.5, 0.3, 0.2), "active": (0.7, 0.25, 0.05)}
    templates = ("reminder", "tips", "streak")
    sent = [
        push | {"template": templates[rng.choice(3, p=by_segment[push["segment"]])]}
        for push in push_log
    ]
    count = {t: sum(push["template"] == t for push in sent) for t in templates}
    log = [push | {"probability": repr(count[push["template"]] / len(sent))} for push in sent]
    mean = sum((push["template"] == "streak") / float(push["probability"]) for push in log)
    assert mean / len(log) == pytest.approx(1)
    lines = example["check"](log)
    assert len(lines) == 9
    share, stated = _sent(log, "new", "streak"), count["streak"] / len(log)
    said = f"but the log says {100 * stated:.3g}%"
    assert f"new users got streak in {100 * share:.3g}% of pushes, {said}" in lines


def test_the_check_names_a_template_of_the_target_that_the_segment_never_got(
    example: dict[str, Any], push_log: Log, tmp_path: Path
) -> None:
    # The sender picks reminder or tips for active users, with the probabilities right
    log = [
        push
        | {"probability": str({"reminder": 0.75, "tips": 0.25}[template])}
        | {"template": template}
        if push["segment"] == "active"
        else push
        for push in push_log
        for template in [push["template"].replace("streak", "reminder")]
    ]
    line = "active users never got streak, the template of TARGET"
    assert example["check"](log) == [line]
    # It comes before the verdicts
    assert _run(_file(tmp_path, log)).startswith(
        f"check the log: {line}\nmean weight of the target"
    )


def test_the_check_adds_up_the_pushes_of_a_user(example: dict[str, Any]) -> None:
    # A template drawn once per user and sent 50 times: 20 of 60 users got streak at a probability
    # of 0.2, 2.6 standard deviations above 12, and 18 if each push had been drawn by itself
    log = [
        {"user": f"u{i:02d}", "segment": "new", "template": t, "probability": p}
        for i in range(60)
        for t, p in [("streak", "0.2") if i < 20 else ("tips", "0.8")]
        for _ in range(50)
    ]
    assert example["check"](log) == []


def test_the_check_needs_50_users_in_a_segment(example: dict[str, Any]) -> None:
    # Everyone got tips, which the log states at 0.5
    log = [
        {"user": f"u{i:02d}", "segment": "new", "template": "tips", "probability": "0.5"}
        for i in range(50)
        for _ in range(5)
    ]
    line = "new users got tips in 100% of pushes, but the log says 50%"
    assert example["check"](log) == [line]
    # With one user fewer the output says that the segment was not looked at
    few = "49 new users are fewer than 50, so their shares are not compared"
    assert example["check"](log[5:]) == [few]


def test_the_check_gives_no_line_for_a_rare_template(example: dict[str, Any]) -> None:
    # One push of streak where 8 are expected, 2.5 standard deviations below. The spread of the
    # sums per user alone would put it 7 below, since almost all of them are equal
    log = [
        {"user": f"u{i:03d}", "segment": "new", "template": t, "probability": p}
        for i in range(400)
        for t, p in [("streak", "0.02") if i == 0 else ("tips", "0.98")]
    ]
    assert example["check"](log) == []


def test_a_pair_that_the_log_does_not_have_gets_the_overall_rate(
    example: dict[str, Any], push_log: Log
) -> None:
    rates = example["opening_rates"](push_log)
    opened = sum(int(push["opened"]) for push in push_log) / len(push_log)
    assert rates["active", "none"] == pytest.approx(opened)
    pair = [
        int(push["opened"])
        for push in push_log
        if (push["segment"], push["template"]) == ("active", "streak")
    ]
    assert rates["active", "streak"] == pytest.approx((sum(pair) + opened) / (len(pair) + 1))


def test_the_model_does_not_see_the_users_it_scores(example: dict[str, Any], push_log: Log) -> None:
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
    example: dict[str, Any], push_log: Log, tmp_path: Path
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
