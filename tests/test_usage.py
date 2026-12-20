import json
import re
from pathlib import Path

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
