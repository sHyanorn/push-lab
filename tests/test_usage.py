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
