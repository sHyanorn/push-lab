import json
import os
import tracemalloc
from dataclasses import fields, replace
from importlib import resources
from importlib.metadata import entry_points, version
from pathlib import Path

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
    logged = est.Logged(reward, target / propensity, q_logged, q_target, user)
    if current:
        current_prob, q_current = rng.uniform(0.0, 1.0, n), rng.uniform(0.1, 0.5, n)
        columns += [current_prob, q_current]
        logged = replace(logged, current_weight=current_prob / propensity, q_current=q_current)
    rows = [
        [f"user-{u:04d}", *map(repr, values)]
        for u, *values in zip(user.tolist(), *(a.tolist() for a in columns), strict=True)
    ]
    return rows, logged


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
        else:
            np.testing.assert_array_equal(a, b)


def _one(path: Path) -> est.Clusters:
    """``read_logs`` of a file with one target."""
    found = logs.read_logs(path)
    assert isinstance(found, est.Clusters)
    return found


def test_read_logs_sums_the_rounds_per_cluster(tmp_path: Path) -> None:
    rows, expected = _rounds()
    _assert_same(_one(_write(tmp_path / "logs.csv", HEADER, rows)), expected)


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
        found = _one(path)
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
    current = clusters.current
    found = replace(
        found,
        weight_sum=clusters.weight_sum,
        square_sum=clusters.square_sum,
        current=replace(
            found.current, weight_sum=current.weight_sum, square_sum=current.square_sum
        ),
    )
    _assert_same(found, clusters)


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
    _assert_same(_one(path), expected)


def test_reading_by_chunk_gives_the_sums_of_reading_row_by_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Chunks of 7 rounds, with a blank line after every fifth, which does not count as a round
    monkeypatch.setattr(logs, "ROWS", 7)
    rows, _ = _rounds(current=True)
    lines = [",".join(row) for row in rows]
    lines = [line + "\n" * (i % 5 == 4) for i, line in enumerate(lines)]
    path = _write(tmp_path / "logs.csv", [*HEADER, *logs.CURRENT], [[line] for line in lines])
    found = _one(path)
    monkeypatch.setattr(logs, "_chunks", logs._rounds)
    _assert_same(found, _one(path))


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
    assert isinstance(expected, est.Clusters)
    monkeypatch.setattr(logs, "_rounds", None)
    _assert_same(_one(path), expected)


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
    _assert_same(_one(path), expected)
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
    _assert_same(_one(path), without)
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
    _assert_same(_one(_write(tmp_path / "logs.csv", header, shuffled)), expected)


def test_a_byte_order_mark_is_read(tmp_path: Path) -> None:
    rows, expected = _rounds()
    path = _write(tmp_path / "logs.csv", HEADER, rows)
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    _assert_same(_one(path), expected)


def test_clusters_are_in_the_sorted_order_of_their_ids(tmp_path: Path) -> None:
    rows = [[c, "1", "0.5", "1", "0.5", "0.5"] for c in ("b", "a 1", "b", "10", "9")]
    found = _one(_write(tmp_path / "logs.csv", HEADER, rows))
    # Sorted as text: "10" < "9" < "a 1" < "b"
    np.testing.assert_array_equal(found.sums[:, 0], [1, 1, 1, 2])


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    rows, expected = _rounds()
    path = _write(tmp_path / "logs.csv", HEADER, rows)
    # A blank line after the fourth round and one at the end of the file
    text = path.read_text("utf-8").split("\n")
    path.write_text("\n".join([*text[:5], "", *text[5:]]) + "\n", "utf-8", newline="\n")
    _assert_same(_one(path), expected)


def test_the_interval_ends_are_accepted(tmp_path: Path) -> None:
    rows = [["u", "0", "1", "0", "0", "0"], ["u", "1", "1e-9", "1", "1", "1"]]
    found = _one(_write(tmp_path / "logs.csv", HEADER, rows))
    assert found.sums[0, 2] == 0 / 1 + 1 / 1e-9 and found.max_weight == 1 / 1e-9


GOOD = ["u", "1", "0.5", "1", "0.5", "0.5"]
SQUARE = "expected a weight target_prob / propensity whose square is a finite number"


@pytest.mark.parametrize(
    ("header", "row", "message"),
    [
        (HEADER[:-1], GOOD[:-1], r"missing \['q_target'\]"),
        (HEADER, GOOD[:-1], "line 3: expected 6 fields, found 5"),
        (HEADER, ["", *GOOD[1:]], "line 3, cluster: expected an id"),
        (HEADER, ["u", "yes", *GOOD[2:]], "line 3, reward: expected a number, found 'yes'"),
        (HEADER, ["u", "", *GOOD[2:]], "line 3, reward: expected a number, found ''"),
        (HEADER, [*GOOD[:4], "nan", GOOD[5]], "line 3, q_logged: expected a finite number"),
        (HEADER, [*GOOD[:5], "inf"], "line 3, q_target: expected a finite number"),
        (HEADER, ["u", "1", "0", *GOOD[3:]], r"line 3, propensity: expected \(0, 1\], found 0.0"),
        (HEADER, ["u", "1", "1.5", *GOOD[3:]], r"propensity: expected \(0, 1\], found 1.5"),
        (HEADER, [*GOOD[:3], "-0.1", *GOOD[4:]], r"target_prob: expected \[0, 1\], found -0.1"),
        (HEADER, [*GOOD[:3], "1.2", *GOOD[4:]], r"target_prob: expected \[0, 1\], found 1.2"),
        (HEADER, ["u", "1", "1e-200", *GOOD[3:]], f"^line 3, propensity: {SQUARE}, found 1e-200$"),
        (HEADER, ["u", "1", "1e-320", *GOOD[3:]], f"^line 3, propensity: {SQUARE}, found 1e-320$"),
    ],
)
def test_read_logs_refuses_a_bad_file(
    tmp_path: Path, header: list[str], row: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        logs.read_logs(_write(tmp_path / "logs.csv", header, [GOOD, row]))


def test_read_logs_refuses_a_column_named_twice(tmp_path: Path) -> None:
    # Before, the first of the two was read and the second ignored; other columns may repeat
    header = [*HEADER, "reward", "note", "note"]
    path = _write(tmp_path / "logs.csv", header, [[*GOOD, "0", "x", "y"]])
    with pytest.raises(
        ValueError, match=r"expected each column once; found \['reward'\] twice or more"
    ):
        logs.read_logs(path)


def test_read_logs_shows_the_header_it_read(tmp_path: Path) -> None:
    path = tmp_path / "logs.csv"
    path.write_text(";".join(HEADER) + "\n" + ";".join(GOOD) + "\n", "utf-8")
    with pytest.raises(ValueError, match="in the header \\['cluster;reward;propensity;"):
        logs.read_logs(path)


def test_read_logs_names_the_line_that_is_not_utf_8(tmp_path: Path) -> None:
    # Latin-1, as a spreadsheet can save it: the cluster id of the third round has an é
    rows = [GOOD, GOOD, ["José", *GOOD[1:]], GOOD]
    path = tmp_path / "logs.csv"
    path.write_bytes("\n".join(",".join(r) for r in [HEADER, *rows]).encode("latin-1"))
    with pytest.raises(ValueError, match=r"^line 4: expected UTF-8, found the byte 0xe9; save"):
        logs.read_logs(path)


def test_read_logs_checks_the_current_columns(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"missing \['q_current'\]"):
        logs.read_logs(_write(tmp_path / "one.csv", [*HEADER, "current_prob"], [[*GOOD, "1"]]))
    with pytest.raises(ValueError, match=r"missing \['current_prob'\]"):
        logs.read_logs(_write(tmp_path / "one.csv", [*HEADER, "q_current"], [[*GOOD, "1"]]))
    # q_current without the outcome model's other two columns
    header, row = [*logs.COLUMNS, *logs.CURRENT], [*GOOD[:4], "1", "0.5"]
    with pytest.raises(ValueError, match=r"together; missing \['q_logged', 'q_target'\]"):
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
    assert all(c in out for c in (*logs.COLUMNS, *logs.MODEL, *logs.CURRENT))
    assert "https://github.com/sHyanorn/push-lab/blob/main/USAGE.md" in out


def test_the_version_is_that_of_the_package(capsys: pytest.CaptureFixture[str]) -> None:
    assert push_lab_ope.__version__ == version("push-lab-ope")
    with pytest.raises(SystemExit) as stop:
        logs.main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out == f"push-lab-ope {push_lab_ope.__version__}\n"


def _targets(names: str, n: int = 600, users: int = 60) -> tuple[list[str], list[list[str]]]:
    """A header and rows of ``n`` rounds of ``users`` users with a target_prob_<name> and a
    q_target_<name> for each letter of ``names`` and a current policy."""
    rng = np.random.default_rng(1)
    user = rng.integers(0, users, n)
    columns = [(rng.random(n) < 0.3).astype(np.float64), rng.uniform(0.05, 1.0, n)]
    columns += [rng.uniform(0.0, 1.0, n) for _ in names]
    columns += [rng.uniform(0.1, 0.5, n) for _ in range(len(names) + 1)]
    columns += [rng.uniform(0.0, 1.0, n), rng.uniform(0.1, 0.5, n)]
    header = [*logs.COLUMNS[:3], *(f"target_prob_{name}" for name in names), "q_logged"]
    header += [*(f"q_target_{name}" for name in names), *logs.CURRENT]
    rows = [
        [f"user-{u:04d}", *map(repr, values)]
        for u, *values in zip(user.tolist(), *(a.tolist() for a in columns), strict=True)
    ]
    return header, rows


def _expected(header: list[str], rows: list[list[str]]) -> dict[str, est.Logged]:
    """The ``Logged`` of each target of ``_targets`` from the same numbers."""
    col = {c: np.array([float(r[i]) for r in rows]) for i, c in enumerate(header) if i}
    user = np.array([int(r[0].removeprefix("user-")) for r in rows])
    propensity = col["propensity"]
    names = [c.removeprefix("target_prob_") for c in header if c.startswith("target_prob_")]
    return {
        name: est.Logged(
            col["reward"],
            col[f"target_prob_{name}"] / propensity,
            col["q_logged"],
            col[f"q_target_{name}"],
            user,
            current_weight=col["current_prob"] / propensity,
            q_current=col["q_current"],
        )
        for name in names
    }


def test_the_command_compares_several_targets(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    header, rows = _targets("ABC")
    expected = _expected(header, rows)
    path = _write(tmp_path / "logs.csv", header, rows)
    found = logs.read_logs(path)
    assert isinstance(found, dict) and list(found) == ["A", "B", "C"]
    for name, logged in expected.items():
        _assert_same(found[name], logged)
    assert logs.main([str(path), "--samples", "200", "--seed", "3"]) == 0
    out = capsys.readouterr().out
    assert out == json.dumps(est.evaluate(expected, 200, 3), indent=1) + "\n"
    assert list(json.loads(out)["targets"]) == ["A", "B", "C"]
    # Read row by row, the sums are the same
    by_row = logs._sums(path, logs._rounds)
    assert isinstance(by_row, dict)
    for name, clusters in by_row.items():
        _assert_same(clusters, found[name])


def test_one_named_target_gives_the_output_of_target_prob(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = resources.files("push_lab_ope").joinpath(*logs.EXAMPLE).read_text("utf-8")
    header, rest = text.split("\n", 1)
    header = header.replace("target_prob", "target_prob_A").replace("q_target", "q_target_A")
    path = tmp_path / "logs.csv"
    path.write_text(f"{header}\n{rest}", "utf-8")
    assert logs.main([str(path)]) == 0
    named = capsys.readouterr()
    assert logs.main(["--example"]) == 0
    assert named == capsys.readouterr()


@pytest.mark.parametrize(
    ("names", "change", "message"),
    [
        ("AB", ["target_prob"], r"expected target_prob or target_prob_<name> columns, not both; "),
        ("AB", ["q_target_B"], r"missing \['q_target_B'\]"),
        ("AB", ["current_prob", "q_current"], "expected current_prob to compare the 2 targets "),
        ("ABCDEFGHIJK", [], r"expected at most 10 target_prob_<name> columns, found 11$"),
        ("A-", [], r"a name of letters, digits and underscores; found \['target_prob_-'\]$"),
        ("AA", [], r"expected each column once; found \['target_prob_A', 'q_target_A'\] twice"),
    ],
)
def test_several_targets_are_checked(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    names: str,
    change: list[str],
    message: str,
) -> None:
    # Each column of change is added if absent and removed if present
    header, rows = _targets(names, n=20)
    for column in change:
        if column in header:
            i = header.index(column)
            header, rows = header[:i] + header[i + 1 :], [r[:i] + r[i + 1 :] for r in rows]
        else:
            header, rows = [*header, column], [[*r, "0.5"] for r in rows]
    path = _write(tmp_path / "logs.csv", header, rows)
    with pytest.raises(ValueError, match=message):
        logs.read_logs(path)
    assert logs.main([str(path)]) == 1
    out, err = capsys.readouterr()
    assert out == "" and err.startswith("push-lab-ope: ")


def test_the_help_names_the_columns_of_several_targets(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        logs.main(["--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "target_prob_<name>" in out and "q_target_<name>" in out
    assert "letters, digits and underscores" in out and "10" in out


def test_each_target_prob_is_checked(tmp_path: Path) -> None:
    header, rows = _targets("AB", n=20)
    i = header.index("target_prob_B")
    for value, message in (
        ("1.5", r"^line 4, target_prob_B: expected \[0, 1\], found 1.5$"),
        ("-0.5", r"^line 4, target_prob_B: expected \[0, 1\], found -0.5$"),
    ):
        bad = [r if line != 2 else [*r[:i], value, *r[i + 1 :]] for line, r in enumerate(rows)]
        with pytest.raises(ValueError, match=message):
            logs.read_logs(_write(tmp_path / "logs.csv", header, bad))
