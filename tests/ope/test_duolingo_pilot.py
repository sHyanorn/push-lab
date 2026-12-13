import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from push_lab.data import download, fixtures, prepare
from push_lab.data import duolingo as conversion
from push_lab.data.sources import DUOLINGO_TRAIN_ONLY, Source
from push_lab.ope import duolingo as dl
from push_lab.ope import duolingo_pilot as pilot
from push_lab.sim.world import stream

K = dl.K
A, B, C, D, E = range(5)


def _archive(raw: Path, rows: int, days: tuple[float, float], seed: int = 0) -> pa.Table:
    """A training archive of synthetic rows from ``days``, written as train-part-1."""
    table = fixtures.duolingo_table(np.random.default_rng(seed), rows, days)
    fixtures.duolingo_archive(raw / "train-part-1.tar.gz", [table], row_group=rows // 2)
    return table


def _train_only(raw: Path, processed: Path, rows: int) -> None:
    conversion.convert(raw, processed, {"train": rows}, {"train": ("train-part-1",)})


def _jobs(processed: Path) -> list[pilot.Job]:
    report = json.loads((processed / conversion.REPORT).read_text("utf-8"))
    languages = sorted(report["train"]["languages"])
    path = conversion.files(processed, "train")[0]
    return [(0, path, g, languages) for g in range(2)]


def test_the_fit_uses_days_0_to_9_only(tmp_path: Path) -> None:
    """Days 0 to 9 favour A in the morning and B in the evening; days 10 to 14 favour the
    opposite, strongly enough that a fit on all days would follow them."""
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    table = fixtures.duolingo_table(np.random.default_rng(1), 120_000, (0.0, 15.0))
    when = table["datetime"].to_numpy()
    letter = np.array(table["selected_template"].to_pylist())
    morning = when - np.floor(when) < 0.5
    favoured = np.where(morning, "A", "B")
    late = when >= pilot.FIT_DAYS
    p = np.where(late, np.where(letter == np.where(morning, "B", "A"), 0.95, 0.05), 0.05)
    p = np.where(~late & (letter == favoured), 0.3, p)
    done = np.random.default_rng(2).random(len(p)) < p
    table = table.set_column(5, "session_end_completed", pa.array(done))
    fixtures.duolingo_archive(raw / "train-part-1.tar.gz", [table], row_group=60_000)
    _train_only(raw, processed, 120_000)
    jobs = _jobs(processed)
    parts = [c for job in jobs for c in pilot.fit_job(job)["choices"]]
    logit, fit = pilot.fit_logit(parts, len(jobs[0][3]))
    assert fit["max_gradient"] < pilot.MAX_GRADIENT
    r = _two_rounds(time=np.array([0.25, 0.75]))
    p1, _ = pilot.p1_choice(logit.utility(r), r.eligible, np.array([C, C]))
    np.testing.assert_array_equal(p1, [A, B])


def _two_rounds(time: np.ndarray) -> dl.Rounds:
    n = len(time)
    eligible = np.zeros((n, K), dtype=bool)
    eligible[:, [A, B]] = True
    return dl.Rounds(
        day=np.full(n, 12),
        time=time,
        language=np.zeros(n, dtype=np.int64),
        eligible=eligible,
        size=eligible.sum(axis=1),
        selected=np.zeros(n, dtype=np.int64),
        reward=np.zeros(n),
        recency=np.full((n, K), np.inf),
        j=np.zeros(n, dtype=np.int64),
        since=np.full(n, np.inf),
        length=np.zeros(n, dtype=np.int64),
    )


def test_the_train_only_download_requests_four_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def record(source: Source, dest_dir: Path) -> Path:
        seen.append(source.url)
        return dest_dir / source.filename

    monkeypatch.setattr(download, "fetch", record)
    download.main(["--only", "duolingo", "--train-only", "--root", str(tmp_path)])
    names = sorted(s.filename for s in DUOLINGO_TRAIN_ONLY)
    assert len(seen) == len(set(seen)) == 4
    assert names == ["readme.md", *(f"train-part-{i}.tar.gz" for i in (1, 2, 3))]
    with pytest.raises(SystemExit):
        download.main(["--only", "obd", "--train-only", "--root", str(tmp_path)])


def test_the_train_only_conversion_never_opens_a_test_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The test archive on disk is not a tar.gz, so opening it would fail."""
    raw = tmp_path / "data" / "raw" / "duolingo"
    _archive(raw, 2_000, (0.0, 15.0))
    (raw / "test-part-1.tar.gz").write_bytes(b"not an archive")
    monkeypatch.setattr(conversion, "ROWS", {"train": 2_000, "test": 1})
    monkeypatch.setattr(
        conversion, "ARCHIVES", {"train": ("train-part-1",), "test": ("test-part-1",)}
    )
    monkeypatch.setattr(prepare, "code_commit", lambda root: "c")
    prepare.main(["--only", "duolingo", "--train-only", "--root", str(tmp_path)])
    processed = tmp_path / "data" / "processed" / "duolingo"
    report = json.loads((processed / conversion.REPORT).read_text("utf-8"))
    assert set(report) == {"train"} and report["train"]["commit"] == "c"
    assert not (processed / "test").exists()


def test_the_pilot_refuses_a_test_split(tmp_path: Path) -> None:
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    rows = fixtures.duolingo_raw(raw, 1_000)
    conversion.convert(raw, processed, rows, {s: (f"{s}-part-1",) for s in rows})
    with pytest.raises(ValueError, match="training split only"):
        pilot.run(processed, 1)


def test_the_pilot_refuses_a_time_of_15_days_or_later(tmp_path: Path) -> None:
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    _archive(raw, 2_000, (0.0, 15.5))
    _train_only(raw, processed, 2_000)
    with pytest.raises(ValueError, match="test rows start at 15"):
        pilot.run(processed, 1)
    # A report that hides the late rows: the rows themselves stop the run
    path = processed / conversion.REPORT
    report = json.loads(path.read_text("utf-8"))
    report["train"]["datetime_max"] = 14.9
    path.write_text(json.dumps(report), "utf-8")
    with pytest.raises(ValueError, match="test rows"):
        pilot.fit_job(_jobs(processed)[0])


def _hand_rounds() -> dl.Rounds:
    """Six rounds (rewards in brackets): A and B eligible, A chosen (1), A chosen (0), B chosen
    (1), B chosen (1); A alone chosen (0); A, B and C, C chosen (0)."""
    eligible = np.zeros((6, K), dtype=bool)
    eligible[:4, :2] = True
    eligible[4, 0] = True
    eligible[5, :3] = True
    n = 6
    return dl.Rounds(
        day=np.r_[10, 10, 11, 11, 12, 12],
        time=np.zeros(n),
        language=np.zeros(n, dtype=np.int64),
        eligible=eligible,
        size=eligible.sum(axis=1),
        selected=np.array([A, A, B, B, A, C]),
        reward=np.array([1.0, 0.0, 1.0, 1.0, 0.0, 0.0]),
        recency=np.full((n, K), np.inf),
        j=np.zeros(n, dtype=np.int64),
        since=np.full(n, np.inf),
        length=np.zeros(n, dtype=np.int64),
    )


def test_paired_ips_matches_a_hand_computed_case() -> None:
    """P1 picks A, B, B, A, A, C and PB B, A, A, B, A, A. P1 matches the logged template in rows
    0, 2, 4 and 5 with weights 2, 2, 1 and 3, PB in rows 1, 3 and 4 with weights 2, 2 and 1."""
    r = _hand_rounds()
    p1, pb = np.array([A, B, B, A, A, C]), np.array([B, A, A, B, A, A])
    m = dl.DayMoments(6)
    m.add(r.day, pilot.terms(r, p1, pb), r.j)
    out = pilot.compare(m, pilot.Counts(6, 5, 0))
    assert out["IPS"]["U"]["value"] == 3 / 6
    assert out["IPS"]["P1"]["value"] == pytest.approx(4 / 6)
    assert out["IPS"]["PB"]["value"] == pytest.approx(2 / 6)
    assert out["P1 - PB"]["value"] == pytest.approx(2 / 6)
    assert out["SNIPS"]["P1"]["value"] == pytest.approx(4 / 8)
    assert out["SNIPS"]["PB"]["value"] == pytest.approx(2 / 5)
    assert out["differ_share"] == 5 / 6 and out["P1 - PB"]["days"] == 3


def test_paired_ips_weights_each_round_by_its_eligible_set() -> None:
    """Five rounds with eligible sets of 4, 2, 2, 3 and 2 templates (rewards in brackets): A
    chosen (1), B chosen (1), A chosen (0), D chosen (0), B chosen (0). P1 picks A and PB picks
    B in every round, so P1 matches rows 0 and 2 with weights 4 and 2, PB rows 1 and 4 with
    weights 2 and 2. In the hand-computed case above every rewarded round has two eligible
    templates, so a fixed logging probability of 1/2 shows only in its SNIPS values; here it
    would give an IPS of 2/5 for P1 and a difference of 0."""
    n = 5
    eligible = np.zeros((n, K), dtype=bool)
    eligible[0, [A, B, D, E]] = True
    eligible[[1, 2, 4], :2] = True
    eligible[3, [A, B, D]] = True
    r = dl.Rounds(
        day=np.r_[10, 10, 11, 11, 11],
        time=np.zeros(n),
        language=np.zeros(n, dtype=np.int64),
        eligible=eligible,
        size=eligible.sum(axis=1),
        selected=np.array([A, B, A, D, B]),
        reward=np.array([1.0, 1.0, 0.0, 0.0, 0.0]),
        recency=np.full((n, K), np.inf),
        j=np.zeros(n, dtype=np.int64),
        since=np.full(n, np.inf),
        length=np.zeros(n, dtype=np.int64),
    )
    p1, pb = np.full(n, A), np.full(n, B)
    m = dl.DayMoments(6)
    m.add(r.day, pilot.terms(r, p1, pb), r.j)
    out = pilot.compare(m, pilot.Counts(n, n, 0))
    assert out["IPS"]["U"]["value"] == pytest.approx(2 / 5)
    assert out["IPS"]["P1"]["value"] == pytest.approx(4 / 5)
    assert out["IPS"]["PB"]["value"] == pytest.approx(2 / 5)
    assert out["P1 - PB"]["value"] == pytest.approx(2 / 5)
    assert out["SNIPS"]["P1"]["value"] == pytest.approx(4 / 6)
    assert out["SNIPS"]["PB"]["value"] == pytest.approx(2 / 4)


def test_ties_go_to_pbs_choice() -> None:
    r = _hand_rounds()
    flat = pilot.Logit(np.zeros((1, K)), np.zeros((K, pilot.CONTEXT)))
    q = flat.utility(r)
    pb = np.array([B, B, A, B, A, C])
    p1, tie = pilot.p1_choice(q, r.eligible, pb)
    np.testing.assert_array_equal(p1, pb)
    np.testing.assert_array_equal(tie, r.size > 1)
    # A tie at the top that leaves PB's choice out goes to the earliest tied letter
    q = np.zeros((1, K))
    q[0, [B, C]] = 0.2
    p1, tie = pilot.p1_choice(q, np.ones((1, K), dtype=bool), np.array([A]))
    assert p1[0] == B and tie[0]


def test_p1_learns_a_planted_interaction() -> None:
    """In a planted world of 200,000 rounds, P1 beats PB in true value."""
    world = pilot.World.draw(7, amplitude=0.1)
    rng = stream(99, 0)
    r = pilot.synthetic_rounds(world, rng, 200_000, (0, pilot.FIT_DAYS))
    cols = np.broadcast_to(np.arange(K), r.eligible.shape)
    ui = dl.raw_scores(
        dl.arm_sums(r, r.language[:, None] * K + cols, len(pilot.LANGUAGE_SHARE) * K)
    )
    logit, fit = pilot.fit_logit([pilot.Choices.of(r)], len(pilot.LANGUAGE_SHARE))
    assert fit["max_gradient"] < pilot.MAX_GRADIENT
    s = pilot.synthetic_rounds(world, rng, 100_000, (pilot.FIT_DAYS, 15))
    pb = pilot.pb_choice(s, ui)
    p1, _ = pilot.p1_choice(logit.utility(s), s.eligible, pb)
    p, rows = world.completion(s), np.arange(len(s))
    gain = float(np.mean(p[rows, p1] - p[rows, pb]))
    oracle = float(np.mean(p[rows, pilot.best(s, world.utility(s))] - p[rows, pb]))
    assert gain > 0.3 * oracle > 0


@pytest.mark.parametrize(
    ("value", "low", "expected"),
    [(0.0005, 0.00001, True), (0.00049, 0.00001, False), (0.0006, 0.0, False)],
)
def test_threshold_edges(value: float, low: float, expected: bool) -> None:
    assert pilot.passes({"value": value, "conservative": {"ci_low": low}}) is expected


def test_the_fit_pass_does_not_depend_on_the_batch_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    _archive(raw, 6_000, (0.0, 15.0))
    _train_only(raw, processed, 6_000)
    job = _jobs(processed)[0]
    whole = pilot.fit_job(job)
    monkeypatch.setattr(pilot, "BATCH", 700)
    sliced = pilot.fit_job(job)
    for field in pilot.Choices.__dataclass_fields__:
        np.testing.assert_array_equal(
            getattr(pilot.Choices.concat(sliced["choices"]), field),
            getattr(pilot.Choices.concat(whole["choices"]), field),
        )
    np.testing.assert_allclose(sliced["ui"], whole["ui"])
    assert sliced["rows"] == whole["rows"] > 0


def test_the_pilot_runs_on_a_converted_synthetic_archive(tmp_path: Path) -> None:
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    _archive(raw, 8_000, (0.0, 15.0))
    _train_only(raw, processed, 8_000)
    out = pilot.run(processed, 2)
    json.dumps(out)
    assert out["logit"]["max_gradient"] < pilot.MAX_GRADIENT
    c = out["comparison"]
    assert out["interpreted"] and c["rows"] + out["fit_rows"] == 8_000
    assert c["P1 - PB"]["days"] == 5 and 0 <= c["tie_share"] <= 1
    assert 0 < out["logit"]["rounds"] < out["fit_rows"]


def test_the_known_answer_check_runs_at_a_small_size(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in (
        ("FIT_ROWS", 60_000),
        ("TRUTH_ROWS", 20_000),
        ("EVALUATION_ROWS", 30_000),
        ("CHUNK", 10_000),
        ("CALIBRATION_ROWS", 50_000),
    ):
        monkeypatch.setattr(pilot, name, value)
    out = pilot.known_answer(("cl", 1, True, True))
    json.dumps(out)
    assert out["calibrated_gap"] == pytest.approx(pilot.PLANTED_GAIN, abs=2e-5)
    assert out["ips"]["rows"] == 30_000 and isinstance(out["ips"]["covers"], bool)
    assert 0 < out["logit"]["rounds"] < 60_000
    q = pilot.known_answer(("q", 4, False, False))
    assert q["amplitude"] == 0 and q["outcome_model_rows"] < 60_000


def test_the_logit_refuses_a_block_not_sorted_by_language() -> None:
    """Its gradient in c sums each language's rows as one run."""
    r = pilot.synthetic_rounds(pilot.World.draw(3), stream(98, 0), 20_000, (0, pilot.FIT_DAYS))
    c = pilot.Choices.of(r)
    assert (np.diff(c.language) >= 0).all()
    shuffled = pilot.Choices(*(getattr(c, f)[::-1] for f in pilot.Choices.__dataclass_fields__))
    with pytest.raises(ValueError, match="sorted by language"):
        pilot.fit_logit([shuffled], len(pilot.LANGUAGE_SHARE))


def test_the_pilot_stops_on_a_fit_short_of_its_optimum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    _archive(raw, 4_000, (0.0, 15.0))
    _train_only(raw, processed, 4_000)
    monkeypatch.setattr(pilot, "MAX_GRADIENT", 0.0)
    with pytest.raises(ValueError, match="did not reach its optimum"):
        pilot.run(processed, 1)
