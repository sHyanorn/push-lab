import csv
import json
import os
import tracemalloc
from dataclasses import fields, replace
from importlib import resources
from importlib.metadata import entry_points, version
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import compare_example
import example_logs
import push_lab_ope
from push_lab_ope import estimators as est
from push_lab_ope import logs

HEADER = [*logs.COLUMNS, *logs.MODEL]


def _rounds(
    n: int = 60, seed: int = 0, current: bool = False, users: int = 12
) -> tuple[list[list[str]], est.Logged]:
    """Rounds of ``users`` users with a different logging probability in each round, as CSV
    rows and as the ``Logged`` built from the same numbers; with ``current``, rows and
    ``Logged`` also carry a current policy."""
    rng = np.random.default_rng(seed)
    user = rng.integers(0, users, n)
    reward = (rng.random(n) < 0.3).astype(np.float64)
    propensity = rng.uniform(0.05, 1.0, n)
    target = rng.uniform(0.0, 1.0, n)
    q_logged, q_target = rng.uniform(0.1, 0.5, n), rng.uniform(0.1, 0.5, n)
    columns = [reward, propensity, target, q_logged, q_target]
    logged = est.Logged(
        reward, target / propensity, q_logged, q_target, user, propensity=propensity
    )
    if current:
        current_prob, q_current = rng.uniform(0.0, 1.0, n), rng.uniform(0.1, 0.5, n)
        columns += [current_prob, q_current]
        logged = replace(logged, current_weight=current_prob / propensity, q_current=q_current)
    rows = [
        [f"user-{u:04d}", *map(repr, values)]
        for u, *values in zip(user.tolist(), *(a.tolist() for a in columns), strict=True)
    ]
    return rows, logged


def _with_segments(rows: list[list[str]], logged: est.Logged) -> tuple[list[str], est.Logged]:
    """``rows`` with a segment as their last field and ``logged`` with the same segments. A user's
    first rounds are in ``new`` and the later ones in ``10%, "vip"``, whose name needs quotes."""
    names = np.array(["new", '10%, "vip"'])
    segment = names[(np.arange(len(rows)) >= len(rows) // 3).astype(int)]
    quoted = {"new": "new", '10%, "vip"': '"10%, ""vip"""'}
    return [quoted[s] for s in segment.tolist()], replace(logged, segment=segment)


def _write(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    path.write_text(
        "\n".join(",".join(line) for line in [header, *rows]) + "\n", "utf-8", newline="\n"
    )
    return path


def _assert_same(found: est.Clusters, expected: est.Logged | est.Clusters) -> None:
    """``found`` equals the rounds of ``expected`` summed per cluster, those of the current
    policy included, to the last bit."""
    if isinstance(expected, est.Logged):
        expected = expected.clusters()
    for field in fields(est.Clusters):
        a, b = getattr(found, field.name), getattr(expected, field.name)
        if isinstance(b, est.Clusters):
            _assert_same(a, b)
        elif isinstance(b, dict):
            assert list(a) == list(b)
            for name in b:
                np.testing.assert_array_equal(a[name], b[name])
        else:
            np.testing.assert_array_equal(a, b)


def test_read_logs_sums_the_rounds_per_cluster(tmp_path: Path) -> None:
    rows, expected = _rounds()
    _assert_same(logs.read_logs(_write(tmp_path / "logs.csv", HEADER, rows)), expected)


def test_read_logs_holds_a_few_rounds_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 40,000 rounds of 500 users read 1,000 at a time: the memory taken is that of about 1,000
    # rounds, and the sums are those of all rounds in one pass
    monkeypatch.setattr(logs, "ROWS", 1_000, raising=False)
    rows, expected = _rounds(40_000, current=True, users=500)
    path = _write(tmp_path / "logs.csv", [*HEADER, *logs.CURRENT], rows)
    tracemalloc.start()
    try:
        found = logs.read_logs(path)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2_000_000
    # The weights and their squares are summed 1,000 at a time, so only their sums can differ
    # from one pass, in the last bits, for both policies
    clusters = expected.clusters()
    assert found.current is not None and clusters.current is not None
    for a, b in ((found, clusters), (found.current, clusters.current)):
        np.testing.assert_allclose(a.weight_sum, b.weight_sum, rtol=1e-12)
        np.testing.assert_allclose(a.square_sum, b.square_sum, rtol=1e-12)
    assert found.apart is not None and clusters.apart is not None
    np.testing.assert_allclose(found.apart, clusters.apart, rtol=1e-12)
    current = clusters.current
    found = replace(
        found,
        weight_sum=clusters.weight_sum,
        square_sum=clusters.square_sum,
        apart=clusters.apart,
        current=replace(
            found.current, weight_sum=current.weight_sum, square_sum=current.square_sum
        ),
    )
    _assert_same(found, clusters)


def test_every_part_of_a_file_leaves_out_the_most_common_reward_of_the_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logs, "ROWS", 100)
    rows, logged = _rounds(300, current=True)
    reward = np.where(np.arange(300) < 100, 0.0, 1.0)
    rows = [[row[0], repr(r), *row[2:]] for row, r in zip(rows, reward.tolist(), strict=True)]
    found = logs.read_logs(_write(tmp_path / "logs.csv", [*HEADER, *logs.CURRENT], rows))
    expected = replace(logged, reward=reward).weights(0.0)[2:]
    assert found.apart is not None and found.usual == 0
    np.testing.assert_allclose(found.apart, expected, rtol=1e-12)


def test_a_good_file_is_not_read_row_by_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reading row by row took over 4 times a bare CSV parse of 1,000,000 rounds; it now only
    # names the line of a bad row
    rows, expected = _rounds(current=True)
    path = _write(tmp_path / "logs.csv", [*HEADER, *logs.CURRENT], rows)

    def refuse(*args: object) -> None:
        raise AssertionError("read row by row")

    monkeypatch.setattr(logs, "_rounds", refuse)
    _assert_same(logs.read_logs(path), expected)


def test_reading_by_chunk_gives_the_sums_of_reading_row_by_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Chunks of 7 rounds, with a blank line after every fifth, which does not count as a round
    monkeypatch.setattr(logs, "ROWS", 7)
    rows, _ = _rounds(current=True)
    lines = [",".join(row) for row in rows]
    lines = [line + "\n" * (i % 5 == 4) for i, line in enumerate(lines)]
    path = _write(tmp_path / "logs.csv", [*HEADER, *logs.CURRENT], [[line] for line in lines])
    found = logs.read_logs(path)
    monkeypatch.setattr(logs, "_chunks", logs._rounds)
    _assert_same(found, logs.read_logs(path))


def test_quotes_and_crlf_are_read_by_chunk_as_row_by_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Lines are split at commas until a quote turns up, then csv reads the rest
    monkeypatch.setattr(logs, "ROWS", 7)
    rows, _ = _rounds(current=True)
    for row in rows[30:]:
        row[0] = f'"{row[0]}"'
    lines = [",".join([*HEADER, *logs.CURRENT]), *(",".join(row) for row in rows)]
    path = tmp_path / "logs.csv"
    path.write_bytes("\r\n".join([*lines[:9], "", *lines[9:]]).encode())
    expected = logs._sums(path, logs._rounds)
    monkeypatch.setattr(logs, "_rounds", None)
    _assert_same(logs.read_logs(path), expected)


@pytest.mark.parametrize("current", [False, True])
def test_the_segments_are_read_by_chunk_and_row_by_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, current: bool
) -> None:
    # Chunks of 7 rounds, and a user's rounds of one segment spread over several of them
    monkeypatch.setattr(logs, "ROWS", 7)
    rows, logged = _rounds(600, current=current, users=120)
    labels, expected = _with_segments(rows, logged)
    header = [*HEADER, *(logs.CURRENT if current else ()), "segment"]
    lines = [[*row, label] for row, label in zip(rows, labels, strict=True)]
    path = _write(tmp_path / "logs.csv", header, lines)
    found = logs.read_logs(path)
    clusters = expected.clusters()
    assert found.lowest == clusters.lowest
    assert found.segments is not None and clusters.segments is not None
    # Labels in the order of the text
    assert list(found.segments) == list(clusters.segments) == ['10%, "vip"', "new"]
    for name, sums in clusters.segments.items():
        assert found.segments[name].shape == sums.shape == (len(sums), 3 + 2 * current)
        np.testing.assert_allclose(found.segments[name], sums, rtol=1e-12)
    monkeypatch.setattr(logs, "_chunks", logs._rounds)
    _assert_same(logs.read_logs(path), found)


def test_the_propensity_of_the_targets_action_is_read_by_chunk_and_row_by_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logs, "ROWS", 7)
    rows, logged = _rounds(600, current=True, users=120)
    assert logged.propensity is not None
    # A target that picks one action, logged in a third of the rounds, and which the sender could
    # not pick in a ninth
    third, ninth = np.arange(600) % 3 == 0, np.arange(600) % 9 == 1
    known = np.where(third, logged.propensity, np.where(ninth, 0, 0.01))
    logged = replace(logged, weight=third / logged.propensity, propensity_target=known)
    labels, expected = _with_segments(rows, logged)
    header = ["propensity_target", *HEADER, *logs.CURRENT, "segment"]
    lines = [
        [repr(p), *row[:3], str(int(got)), *row[4:], label]
        for p, row, got, label in zip(known.tolist(), rows, third, labels, strict=True)
    ]
    path = _write(tmp_path / "logs.csv", header, lines)
    found, clusters = logs.read_logs(path), expected.clusters()
    assert found.known is not None and clusters.known is not None
    np.testing.assert_allclose(found.known, clusters.known, rtol=1e-12)
    assert found.known[:, 1].sum() == ninth.sum()
    # The smallest probability of each user, whose rounds are spread over the chunks
    smallest = [known[logged.cluster == user].min() for user in np.unique(logged.cluster)]
    np.testing.assert_array_equal(found.known[:, -1], smallest)
    assert found.segments is not None and clusters.segments is not None
    for name, sums in clusters.segments.items():
        np.testing.assert_allclose(found.segments[name], sums, rtol=1e-12)
    monkeypatch.setattr(logs, "_chunks", logs._rounds)
    _assert_same(logs.read_logs(path), found)


def test_the_costs_are_read_by_chunk_and_row_by_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logs, "ROWS", 7)
    rows, logged = _rounds(600, current=True, users=120)
    cost = np.random.default_rng(1).uniform(0, 0.1, 600)
    path = _write(
        tmp_path / "logs.csv",
        [*HEADER, "cost", *logs.CURRENT],
        [[*row[:6], repr(c), *row[6:]] for row, c in zip(rows, cost.tolist(), strict=True)],
    )
    found, clusters = logs.read_logs(path), replace(logged, cost=cost).clusters()
    assert found.cost is not None and clusters.cost is not None and found.usual == 0
    assert found.apart is not None and clusters.apart is not None
    np.testing.assert_allclose(found.cost, clusters.cost, rtol=1e-12)
    np.testing.assert_allclose(found.sums, clusters.sums, rtol=1e-12)
    np.testing.assert_allclose(found.apart, clusters.apart, rtol=1e-12)
    # The costs of all parts of the file
    assert found.paid == pytest.approx(cost.sum())
    monkeypatch.setattr(logs, "_chunks", logs._rounds)
    _assert_same(logs.read_logs(path), found)


def test_copies_are_counted_in_every_part_of_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logs, "ROWS", 100)
    rows, logged = _rounds(300, current=True)
    # Two rewards of each part stand three times, one behind the other
    reward = np.where(np.arange(300) % 50 < 3, 5.0 + np.arange(300) // 50 % 2, 0.0)
    of = np.where(reward > 0, np.arange(300) // 50 * 50, np.arange(300))
    rows = [[rows[i][0], repr(r), *rows[i][2:]] for i, r in zip(of, reward.tolist(), strict=True)]
    path = _write(tmp_path / "logs.csv", [*HEADER, *logs.CURRENT], rows)
    found = logs.read_logs(path).copies
    assert found is not None
    columns: dict[str, Any] = {f.name: getattr(logged, f.name) for f in fields(logged)}
    columns = {k: x[of] for k, x in columns.items() if x is not None} | {"reward": reward}
    parts = [
        est.Logged(**{k: x[i : i + 100] for k, x in columns.items()}).copies()
        for i in (0, 100, 200)
    ]
    np.testing.assert_allclose(found, sum(parts), rtol=1e-12)
    # Four of the six rewards of each part are copies
    assert found[:, 0].sum() == 18 and 9 < found[:, 1].sum() <= 12
    monkeypatch.setattr(logs, "_chunks", logs._rounds)
    np.testing.assert_array_equal(logs.read_logs(path).copies, found)


def test_blanks_around_a_label_are_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Two labels, and two ids, that differ in a blank stay apart in both ways to read a file
    rows = [[c, *GOOD[1:], s] for c, s in (("u", "vip"), ("u ", " vip"), ("v", "vip "))]
    path = _write(tmp_path / "logs.csv", SEGMENT, rows)
    found = logs.read_logs(path)
    assert found.segments is not None and list(found.segments) == [" vip", "vip", "vip "]
    assert len(found.sums) == 3
    monkeypatch.setattr(logs, "_chunks", logs._rounds)
    _assert_same(logs.read_logs(path), found)


def test_the_command_gives_a_line_to_a_segment(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows, logged = _rounds(600, current=True, users=120)
    labels, expected = _with_segments(rows, logged)
    # The column can stand anywhere
    lines = [[label, *row] for row, label in zip(rows, labels, strict=True)]
    path = _write(tmp_path / "logs.csv", ["segment", *HEADER, *logs.CURRENT], lines)
    assert logs.main([str(path)]) == 0
    out, err = capsys.readouterr()
    found = json.loads(out)
    assert found == est.evaluate(expected)
    for name, segment in found["segments"].items():
        assert f"\n  {json.dumps(name)}: {json.dumps(segment)}" in out
        assert segment["rounds"] == {"new": 200}.get(name, 400)
    assert err == f"push-lab-ope: warning: {found['warning']}\n"


def test_a_row_with_a_field_too_many_next_to_one_with_a_field_too_few_is_named(
    tmp_path: Path,
) -> None:
    # Numeric ids and a reward of 1 in the short row would let the fields between the two
    # shift by a column and still pass as numbers
    rows, _ = _rounds()
    for i, row in enumerate(rows):
        row[0] = str(i % 12)
    rows[20].append("0.5")
    rows[21][1] = "1.0"
    rows[21].pop()
    path = _write(tmp_path / "logs.csv", HEADER, rows)
    with pytest.raises(ValueError, match=r"^line 22: expected 6 fields, found 7$"):
        logs.read_logs(path)


def test_a_bad_row_after_the_first_chunk_is_named_by_its_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logs, "ROWS", 10)
    rows, _ = _rounds()
    rows[44][2] = "0"
    rows[50][1] = "x"
    path = _write(tmp_path / "logs.csv", HEADER, rows)
    with pytest.raises(ValueError, match=r"^line 46, propensity: expected \(0, 1\], found 0.0$"):
        logs.read_logs(path)


def test_the_command_prints_evaluate_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows, expected = _rounds()
    path = _write(tmp_path / "logs.csv", HEADER, rows)
    assert logs.main([str(path)]) == 0
    assert capsys.readouterr().out == json.dumps(est.evaluate(expected), indent=1) + "\n"
    assert logs.main([str(path), "--samples", "200", "--seed", "3"]) == 0
    out = capsys.readouterr().out
    assert out == json.dumps(est.evaluate(expected, 200, 3), indent=1) + "\n"
    assert json.loads(out)["clusters"] == len(np.unique(expected.cluster))


def test_the_command_compares_with_the_current_policy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows, expected = _rounds(current=True)
    path = _write(tmp_path / "logs.csv", [*HEADER, *logs.CURRENT], rows)
    _assert_same(logs.read_logs(path), expected)
    assert logs.main([str(path), "--samples", "200", "--seed", "3"]) == 0
    out = capsys.readouterr().out
    assert out == json.dumps(est.evaluate(expected, 200, 3), indent=1) + "\n"
    snips = json.loads(out)["estimates"]["SNIPS"]
    assert set(snips) == {"value", "ci_low", "ci_high", "current", "difference"}


def test_the_command_runs_without_the_outcome_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The rounds of the current policy's test without q_logged, q_target and q_current
    rows, expected = _rounds(current=True)
    rows = [[*row[:4], row[6]] for row in rows]
    path = _write(tmp_path / "logs.csv", [*logs.COLUMNS, "current_prob"], rows)
    without = replace(expected, q_logged=None, q_target=None, q_current=None)
    _assert_same(logs.read_logs(path), without)
    assert logs.main([str(path), "--samples", "200", "--seed", "3"]) == 0
    out = capsys.readouterr().out
    assert out == json.dumps(est.evaluate(without, 200, 3), indent=1) + "\n"
    assert set(json.loads(out)["estimates"]) == {"IPS", "SNIPS"}


def test_the_example_without_its_q_columns_gives_ips_and_snips(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The columns of COLUMNS and current_prob
    lines, _ = example_logs.rounds()
    assert lines[0].split(",")[4:] == [*logs.MODEL, *logs.CURRENT]
    rows = [line.split(",") for line in lines]
    path = tmp_path / "logs.csv"
    path.write_text("\n".join(",".join([*row[:4], row[6]]) for row in rows) + "\n", "utf-8")
    assert logs.main([str(path)]) == 0
    out, err = capsys.readouterr()
    found, expected = json.loads(out), json.loads(example_logs.EXPECTED.read_text("utf-8"))
    assert err == "" and found["inconclusive"] is False
    expected["estimates"] = {name: expected["estimates"][name] for name in ("IPS", "SNIPS")}
    assert compare_example.close(found, expected)


def test_the_command_warns_on_fewer_than_50_clusters(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows, expected = _rounds()
    assert logs.main([str(_write(tmp_path / "logs.csv", HEADER, rows))]) == 0
    out, err = capsys.readouterr()
    warning = json.loads(out)["warning"]
    assert warning.startswith(f"{len(np.unique(expected.cluster))} clusters: ")
    assert err == f"push-lab-ope: warning: {warning}\n"


def test_the_command_refuses_one_cluster(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Two rounds of one user, rewards 0 and 1, every probability and prediction 0.5
    rows = [["u", reward, "0.5", "0.5", "0.5", "0.5"] for reward in ("0", "1")]
    assert logs.main([str(_write(tmp_path / "logs.csv", HEADER, rows))]) == 1
    out, err = capsys.readouterr()
    assert out == "" and err.startswith("push-lab-ope: the intervals resample whole clusters")
    assert err.endswith(": expected at least 2 clusters, found 1\n")


def test_columns_in_any_order_and_extra_columns(tmp_path: Path) -> None:
    rows, expected = _rounds()
    order = [5, 0, 3, 1, 4, 2]
    header = [HEADER[i] for i in order] + ["note"]
    shuffled = [[row[i] for i in order] + ["x"] for row in rows]
    _assert_same(logs.read_logs(_write(tmp_path / "logs.csv", header, shuffled)), expected)


def test_a_byte_order_mark_is_read(tmp_path: Path) -> None:
    rows, expected = _rounds()
    path = _write(tmp_path / "logs.csv", HEADER, rows)
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    _assert_same(logs.read_logs(path), expected)


def test_clusters_are_in_the_sorted_order_of_their_ids(tmp_path: Path) -> None:
    rows = [[c, "1", "0.5", "1", "0.5", "0.5"] for c in ("b", "a 1", "b", "10", "9")]
    found = logs.read_logs(_write(tmp_path / "logs.csv", HEADER, rows))
    # Sorted as text: "10" < "9" < "a 1" < "b"
    np.testing.assert_array_equal(found.sums[:, 0], [1, 1, 1, 2])


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    rows, expected = _rounds()
    path = _write(tmp_path / "logs.csv", HEADER, rows)
    # A blank line after the fourth round and one at the end of the file
    text = path.read_text("utf-8").split("\n")
    path.write_text("\n".join([*text[:5], "", *text[5:]]) + "\n", "utf-8", newline="\n")
    _assert_same(logs.read_logs(path), expected)


def test_the_interval_ends_are_accepted(tmp_path: Path) -> None:
    rows = [["u", "0", "1", "0", "0", "0"], ["u", "1", "1e-9", "1", "1", "1"]]
    found = logs.read_logs(_write(tmp_path / "logs.csv", HEADER, rows))
    assert found.sums[0, 2] == 0 / 1 + 1 / 1e-9 and found.max_weight == 1 / 1e-9


GOOD = ["u", "1", "0.5", "1", "0.5", "0.5"]
SEGMENT = [*HEADER, "segment"]
KNOWN = [*HEADER, "propensity_target"]
COST = [*HEADER, "cost"]
FILL = "; fill it in or leave the round out"
# Many logs leave the reward empty where there was none
FILL_REWARD = (
    "; write 0 where there was none, and leave a round out only when its reward was lost for a "
    "reason that has nothing to do with the template or the reward"
)
SQUARE = "expected a weight target_prob / propensity whose square is a finite number"


@pytest.mark.parametrize(
    ("header", "row", "message"),
    [
        (HEADER[:-1], GOOD[:-1], r"missing \['q_target'\]"),
        (HEADER, GOOD[:-1], "line 3: expected 6 fields, found 5"),
        (
            HEADER,
            ["", *GOOD[1:]],
            f"^line 3, cluster: expected an id, found an empty field{FILL}$",
        ),
        (SEGMENT, [*GOOD, ""], f"^line 3, segment: expected a label, found an empty field{FILL}$"),
        (SEGMENT, GOOD, "^line 3: expected 7 fields, found 6$"),
        (HEADER, ["u", "yes", *GOOD[2:]], "line 3, reward: expected a number, found 'yes'"),
        (
            HEADER,
            ["u", "", *GOOD[2:]],
            f"^line 3, reward: expected a number, found an empty field{FILL_REWARD}$",
        ),
        (
            HEADER,
            ["u", "nan", *GOOD[2:]],
            f"^line 3, reward: expected a finite number, found 'nan'{FILL_REWARD}$",
        ),
        (
            HEADER,
            [*GOOD[:4], "nan", GOOD[5]],
            f"^line 3, q_logged: expected a finite number, found 'nan'{FILL}$",
        ),
        (HEADER, [*GOOD[:5], "inf"], "line 3, q_target: expected a finite number"),
        (HEADER, ["u", "1", "0", *GOOD[3:]], r"line 3, propensity: expected \(0, 1\], found 0.0"),
        (HEADER, ["u", "1", "1.5", *GOOD[3:]], r"propensity: expected \(0, 1\], found 1.5"),
        (HEADER, [*GOOD[:3], "-0.1", *GOOD[4:]], r"target_prob: expected \[0, 1\], found -0.1"),
        (HEADER, [*GOOD[:3], "1.2", *GOOD[4:]], r"target_prob: expected \[0, 1\], found 1.2"),
        (HEADER, ["u", "1", "1e-200", *GOOD[3:]], f"^line 3, propensity: {SQUARE}, found 1e-200$"),
        (HEADER, ["u", "1", "1e-320", *GOOD[3:]], f"^line 3, propensity: {SQUARE}, found 1e-320$"),
        (KNOWN, [*GOOD, "1.5"], r"^line 3, propensity_target: expected \[0, 1\], found 1.5$"),
        (KNOWN, [*GOOD, ""], f"^line 3, propensity_target: .* an empty field{FILL}$"),
        (
            KNOWN,
            [*GOOD, "0.50005"],
            "^line 3, propensity_target: expected the propensity 0.5, since the target's action "
            "was logged, found 0.50005$",
        ),
        (KNOWN, [*GOOD, "0"], "^line 3, propensity_target: expected the propensity 0.5, .* 0.0$"),
        (
            KNOWN,
            ["u", "1", "0.3", "0.6", *GOOD[4:], "0.5"],
            "^line 3, target_prob: expected 0 or 1, since propensity_target is for a target that "
            "always picks one action, found 0.6$",
        ),
        (COST, [*GOOD, ""], "^line 3, cost: .* empty field; write 0 where the push cost nothing$"),
        (
            COST,
            [*GOOD, "-0.02"],
            "^line 3, cost: expected 0 or more, found -0.02; write what the push cost, and the "
            "command takes it off the reward$",
        ),
    ],
)
def test_read_logs_refuses_a_bad_file(
    tmp_path: Path, header: list[str], row: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        # The propensity of the target's action may differ in the seventh digit
        last = {"segment": ["new"], "propensity_target": ["0.5000001"], "cost": ["0"]}
        good = [*GOOD, *last.get(header[-1], [])]
        logs.read_logs(_write(tmp_path / "logs.csv", header, [good, row]))


def test_read_logs_refuses_a_column_named_twice(tmp_path: Path) -> None:
    # Before, the first of the two was read and the second ignored; other columns may repeat
    header = [*HEADER, "reward", "note", "note"]
    path = _write(tmp_path / "logs.csv", header, [[*GOOD, "0", "x", "y"]])
    with pytest.raises(
        ValueError, match=r"expected each column once; found \['reward'\] twice or more"
    ):
        logs.read_logs(path)
    path = _write(tmp_path / "logs.csv", [*SEGMENT, "segment"], [[*GOOD, "new", "vip"]])
    with pytest.raises(ValueError, match=r"found \['segment'\] twice or more"):
        logs.read_logs(path)


def test_read_logs_shows_the_header_it_read(tmp_path: Path) -> None:
    path = tmp_path / "logs.csv"
    path.write_text(";".join(HEADER) + "\n" + ";".join(GOOD) + "\n", "utf-8")
    with pytest.raises(ValueError, match="in the header \\['cluster;reward;propensity;"):
        logs.read_logs(path)


def test_a_file_with_other_column_names_is_told_what_to_do(tmp_path: Path) -> None:
    header = ["user_id", "opened", "prob", "target_prob"]
    with pytest.raises(ValueError, match=r"missing \['cluster', 'reward', 'propensity'\]") as e:
        logs.read_logs(_write(tmp_path / "logs.csv", header, [GOOD[:4]]))
    assert str(e.value).endswith(
        ". Rename your columns to these or add them; for a verdict add current_prob too, a copy of "
        f"propensity if the policy you run wrote the log: {logs.USAGE}"
    )


def test_read_logs_names_the_line_that_is_not_utf_8(tmp_path: Path) -> None:
    # Latin-1, as a spreadsheet can save it: the cluster id of the third round has an é
    rows = [GOOD, GOOD, ["José", *GOOD[1:]], GOOD]
    path = tmp_path / "logs.csv"
    path.write_bytes("\n".join(",".join(r) for r in [HEADER, *rows]).encode("latin-1"))
    with pytest.raises(ValueError, match=r"^line 4: expected UTF-8, found the byte 0xe9; save"):
        logs.read_logs(path)


def test_read_logs_checks_the_current_columns(tmp_path: Path) -> None:
    step = "If the policy you run wrote the log, copy propensity to current_prob and q_logged to q_"
    with pytest.raises(ValueError, match=rf"missing \['q_current'\]. {step}current$"):
        logs.read_logs(_write(tmp_path / "one.csv", [*HEADER, "current_prob"], [[*GOOD, "1"]]))
    with pytest.raises(ValueError, match=rf"missing \['current_prob'\]. {step}current$"):
        logs.read_logs(_write(tmp_path / "one.csv", [*HEADER, "q_current"], [[*GOOD, "1"]]))
    # q_current without the outcome model's other two columns
    header, row = [*logs.COLUMNS, *logs.CURRENT], [*GOOD[:4], "1", "0.5"]
    with pytest.raises(ValueError, match=r"together; missing \['q_logged', 'q_target'\]$"):
        logs.read_logs(_write(tmp_path / "two.csv", header, [row]))
    header = [*HEADER, *logs.CURRENT]
    for row, message in (
        ([*GOOD, "1.5", "0.5"], r"line 3, current_prob: expected \[0, 1\], found 1.5"),
        ([*GOOD, "1", "nan"], "line 3, q_current: expected a finite number"),
        (
            ["u", "1", "1e-200", "0", *GOOD[4:], "1", "0.5"],
            "line 3, propensity: expected a weight current_prob / propensity whose square is ",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            logs.read_logs(_write(tmp_path / "logs.csv", header, [[*GOOD, "1", "0.5"], row]))


def test_read_logs_refuses_a_file_without_rounds(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="expected at least one round, found none"):
        logs.read_logs(_write(tmp_path / "logs.csv", HEADER, []))
    with pytest.raises(ValueError, match="missing"):
        logs.read_logs(_write(tmp_path / "empty.csv", [], []))


def test_the_command_reports_an_error_without_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path / "logs.csv", HEADER, [["u", "1", "0", "1", "0.5", "0.5"]])
    assert logs.main([str(path)]) == 1
    out, err = capsys.readouterr()
    assert out == "" and err.startswith("push-lab-ope: line 2, propensity")
    assert logs.main([str(tmp_path / "absent.csv")]) == 1
    out, err = capsys.readouterr()
    assert out == "" and "absent.csv" in err
    # Every target_prob 0
    rows = [[f"u{i:02d}", "1", "0.5", "0", "0", "0"] for i in range(20)]
    assert logs.main([str(_write(tmp_path / "none.csv", HEADER, rows))]) == 1
    out, err = capsys.readouterr()
    assert out == "" and err == (
        "push-lab-ope: the target policy never chooses a logged action: expected a weight above "
        "0, found 0 in all 20 rounds\n"
    )


@pytest.mark.filterwarnings("error")
def test_the_command_refuses_a_weight_whose_square_is_not_finite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A propensity of 1e-200 in the 31st round of 60 stopped the command with a traceback from
    # the effective size, and one of 1e-320, whose weight is infinite, with an error that named
    # neither the line nor the column, after a RuntimeWarning
    for propensity in ("1e-200", "1e-320"):
        rows = [[f"u{i:02d}", *GOOD[1:]] for i in range(60)]
        rows[30][2] = propensity
        assert logs.main([str(_write(tmp_path / "logs.csv", HEADER, rows))]) == 1
        out, err = capsys.readouterr()
        assert out == ""
        assert err == f"push-lab-ope: line 32, propensity: {SQUARE}, found {propensity}\n"


LARGE = "expected a number of at most 4.49e+307 in absolute value"


def _example(path: Path, **columns: str) -> Path:
    """The example logs with ``columns`` set to these values on lines 32 and 33, two rounds of
    one user."""
    text = resources.files("push_lab_ope").joinpath(*logs.EXAMPLE).read_text("utf-8")
    lines = text.splitlines()
    header = lines[0].split(",")
    for i in (31, 32):
        fields = lines[i].split(",")
        for name, value in columns.items():
            fields[header.index(name)] = value
        lines[i] = ",".join(fields)
    path.write_text("\n".join(lines) + "\n", "utf-8")
    return path


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    ("columns", "key"),
    [
        ({"target_prob": "1.0"}, "effective_size"),
        ({"target_prob": "0.0", "current_prob": "1.0"}, "current_effective_size"),
    ],
)
def test_the_command_gives_the_effective_size_of_weights_whose_squares_add_up_beyond_floats(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], columns: dict[str, str], key: str
) -> None:
    # Two propensities of 1e-154 give weights of 1e154, whose squares are finite but add up to
    # more than the largest float: the command stopped with an OverflowError traceback
    assert logs.main([str(_example(tmp_path / "logs.csv", propensity="1e-154", **columns))]) == 0
    assert json.loads(capsys.readouterr().out)[key] == pytest.approx(2.0)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    ("columns", "message"),
    [
        ({"reward": "1e308"}, f"line 32, reward: {LARGE}, found '1e308'"),
        ({"q_target": "1e308"}, f"line 32, q_target: {LARGE}, found '1e308'"),
        (
            {"q_target": "3e307"},
            "q_target: expected sums per cluster of at most 2.25e+305 in absolute value, so that "
            "the estimates are finite numbers; found 6e+307",
        ),
    ],
)
def test_the_command_refuses_values_too_large_for_finite_estimates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], columns: dict[str, str], message: str
) -> None:
    # A reward of 1e308 in two rounds gave Infinity and NaN in the output, which is not JSON,
    # and a warning that put them down to resamples whose weights sum to 0; a q_target of 1e308
    # gave a DM of Infinity
    assert logs.main([str(_example(tmp_path / "logs.csv", **columns))]) == 1
    out, err = capsys.readouterr()
    assert out == "" and err == f"push-lab-ope: {message}\n"


def test_a_current_prob_of_1_in_every_row_is_unreadable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The example without its model and with current_prob written as 1 in every row, which gives
    # the current policy an IPS of three times the visit rate: target_worse before D103
    source = resources.files("push_lab_ope").joinpath(*logs.EXAMPLE)
    rows = list(csv.DictReader(source.read_text("utf-8").splitlines()))
    path = tmp_path / "logs.csv"
    _write(
        path, [*logs.COLUMNS, "current_prob"], [[r[c] for c in logs.COLUMNS] + ["1"] for r in rows]
    )
    assert logs.main([str(path)]) == 0
    out, err = capsys.readouterr()
    found = json.loads(out)
    assert found["verdict"] == "unreadable" and found["inconclusive"] is False
    assert found["estimates"]["IPS"]["difference"]["ci_high"] < 0
    assert err == f"push-lab-ope: warning: {found['warning']}\n"
    assert found["warning"] == (
        "the intervals of IPS and SNIPS for the current policy do not all overlap: its mean "
        "weight is 3, and it is about 1 when propensity and current_prob are right and the logging "
        "policy could pick every action of the current policy; the mean weight of the current "
        "policy should be about 1 and is 3 on the whole log (1,000 pushes, 200 users). Look up the "
        "probability the sender used there for propensity, and check current_prob"
    )


def test_the_command_gives_snips_without_an_interval_where_resamples_lack_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # One weighted round of 20: a resample without it leaves SNIPS without a value
    rows = [[f"u{i:02d}", "1", "0.5", "1" if i == 0 else "0", "0", "0"] for i in range(20)]
    assert logs.main([str(_write(tmp_path / "one.csv", HEADER, rows))]) == 0
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["estimates"]["SNIPS"] == {"value": 1.0, "ci_low": None, "ci_high": None}
    assert '"ci_low": null' in out and "SNIPS has no value in " in result["warning"]
    assert err == f"push-lab-ope: warning: {result['warning']}\n"


@pytest.mark.skipif(not Path("/dev/fd").is_dir(), reason="pipes are named in /dev/fd")
def test_the_command_reads_a_file_through_a_pipe_as_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A pipe gives its rows to one read only, as in `cat logs.csv | push-lab-ope /dev/stdin`, so
    # the line of a bad row has to be found in that read
    rows, _ = _rounds()
    good = _write(tmp_path / "good.csv", HEADER, rows)
    rows[2].pop()
    bad = _write(tmp_path / "bad.csv", HEADER, rows)
    for path in (good, bad):
        expected = logs.main([str(path)]), capsys.readouterr()
        read, write = os.pipe()
        try:
            os.write(write, path.read_bytes())
            os.close(write)
            assert (logs.main([f"/dev/fd/{read}"]), capsys.readouterr()) == expected
        finally:
            os.close(read)
    assert expected == (1, ("", "push-lab-ope: line 4: expected 6 fields, found 5\n"))


def test_the_command_reports_an_oversized_field(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path / "logs.csv", HEADER, [["u" * 200_000, *GOOD[1:]]])
    assert logs.main([str(path)]) == 1
    out, err = capsys.readouterr()
    assert out == "" and err.startswith("push-lab-ope: field larger than field limit")


def test_the_command_needs_100_resamples(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # One resample gave intervals of a single value that left out the point estimate
    rows, _ = _rounds()
    path = _write(tmp_path / "logs.csv", HEADER, rows)
    with pytest.raises(SystemExit) as stop:
        logs.main([str(path), "--samples", "99"])
    assert stop.value.code == 2
    assert "--samples: expected at least 100, found 99" in capsys.readouterr().err
    assert logs.main([str(path), "--samples", "100"]) == 0


def test_the_command_needs_a_seed_of_0_or_more(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A seed of -1 stopped it with "expected non-negative integer", which named no option
    path = _write(tmp_path / "logs.csv", HEADER, _rounds()[0])
    with pytest.raises(SystemExit) as stop:
        logs.main([str(path), "--seed", "-1"])
    assert stop.value.code == 2
    assert "--seed: expected 0 or more, found -1" in capsys.readouterr().err
    assert logs.main([str(path), "--seed", "0"]) == 0


def test_the_package_installs_the_command() -> None:
    (script,) = entry_points(group="console_scripts", name="push-lab-ope")
    assert script.value == "push_lab_ope.logs:main"


def test_the_shipped_example_matches_its_generator() -> None:
    lines, _ = example_logs.rounds()
    shipped = resources.files("push_lab_ope").joinpath(*logs.EXAMPLE).read_bytes()
    assert shipped == ("\n".join(lines) + "\n").encode("utf-8")
    assert len(lines) == 1 + example_logs.USERS * example_logs.ROUNDS


def test_the_example_prints_evaluate_on_the_generated_rounds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, logged = example_logs.rounds()
    assert logs.main(["--example"]) == 0
    out, err = capsys.readouterr()
    assert out == json.dumps(est.evaluate(logged), indent=1) + "\n"
    assert err == ""


def test_the_example_output_matches_the_committed_file(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert logs.main(["--example"]) == 0
    found = json.loads(capsys.readouterr().out)
    expected = json.loads(example_logs.EXPECTED.read_text("utf-8"))
    assert compare_example.close(found, expected)
    # Every estimator's interval covers the true value of the target policy, and the example
    # compares it with the current policy: each estimator gives the difference, and the output
    # starts with the verdict
    for e in expected["estimates"].values():
        assert e["ci_low"] <= example_logs.TRUE_VALUE <= e["ci_high"]
        assert set(e["difference"]) == {"value", "ci_low", "ci_high"}
    assert next(iter(found)) == "verdict"


def test_the_comparison_allows_1e_12(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    close = compare_example.close
    assert close({"a": {"b": 0.3 + 1e-13, "c": True, "n": 5}}, {"a": {"b": 0.3, "c": True, "n": 5}})
    assert not close({"a": 0.3 + 1e-11}, {"a": 0.3})
    assert not close({"a": 1, "b": 2}, {"a": 1})
    assert not close({"c": 1}, {"c": True})
    assert not close({"c": True}, {"c": 1.0})
    expected = str(example_logs.EXPECTED)
    assert compare_example.main([expected, expected]) == 0
    changed = tmp_path / "output.json"
    changed.write_text(example_logs.EXPECTED.read_text("utf-8").replace("0.288", "0.2881"))
    assert compare_example.main([str(changed), expected]) == 1
    assert "differs" in capsys.readouterr().out


def test_the_command_takes_logs_or_the_example(tmp_path: Path) -> None:
    for argv in ([], [str(tmp_path / "logs.csv"), "--example"]):
        with pytest.raises(SystemExit) as stop:
            logs.main(argv)
        assert stop.value.code == 2


def test_the_help_names_every_column_and_the_usage(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        logs.main(["--help"])
    assert stop.value.code == 0
    out = " ".join(capsys.readouterr().out.split())
    optional = (*logs.MODEL, *logs.CURRENT, logs.SEGMENT, logs.KNOWN, f"With {logs.COST}")
    assert all(c in out for c in (*logs.COLUMNS, *optional))
    assert all(v in out for v in ("target_better", "target_worse", "cannot_tell", "unreadable"))
    assert "https://github.com/sHyanorn/push-lab/blob/main/USAGE.md" in out


def test_the_version_is_that_of_the_package(capsys: pytest.CaptureFixture[str]) -> None:
    assert push_lab_ope.__version__ == version("push-lab-ope")
    with pytest.raises(SystemExit) as stop:
        logs.main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out == f"push-lab-ope {push_lab_ope.__version__}\n"
