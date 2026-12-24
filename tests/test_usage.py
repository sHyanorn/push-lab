import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_the_example_output_in_usage_is_the_committed_one() -> None:
    usage = (ROOT / "USAGE.md").read_text("utf-8")
    shown = re.search(
        r"The output, from \[`ope/tests/example\.json`\].*?```json\n(.*?)```", usage, re.S
    )
    assert shown is not None
    expected = json.loads((ROOT / "ope" / "tests" / "example.json").read_text("utf-8"))
    assert json.loads(shown[1]) == expected


def test_the_sample_lines_in_usage_open_the_example_file() -> None:
    usage = (ROOT / "USAGE.md").read_text("utf-8")
    shown = re.search(r"## Your own logs\n.*?```csv\n(.*?)```", usage, re.S)
    assert shown is not None
    example = ROOT / "ope" / "src" / "push_lab_ope" / "example" / "logs.csv"
    assert shown[1].splitlines() == example.read_text("utf-8").splitlines()[:3]


def test_the_count_of_equal_rows_in_usage_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    usage = (ROOT / "USAGE.md").read_text("utf-8")
    code = re.search(r"```python\n(import pandas.*?)```", usage, re.S)
    assert code is not None
    # An order of three lines, one of a single line and two equal pushes without an order
    rows = ["u1,24.5,0.5,1"] * 3 + ["u2,24.5,0.5,1"] + ["u3,0,0.5,1"] * 2
    text = "\n".join(["cluster,reward,propensity,target_prob", *rows, ""])
    (tmp_path / "logs.csv").write_text(text, "utf-8")
    monkeypatch.chdir(tmp_path)
    exec(code[1], {})
    assert capsys.readouterr().out == "2 of 4 rewards\n"
