import copy
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from push_lab.data import fixtures, kuairand, paths, splits
from push_lab.rank import evaluate, fine, metrics, variants
from push_lab.rank.features import FeatureBuilder
from push_lab.recall import two_tower
from tests.rank.test_evaluate import _even, _set_clicks

PARAMS = {"min_data_in_leaf": 5, "num_threads": 1}
SETTINGS = evaluate.Settings(
    tower=two_tower.Config(epochs=1, batch=256, threads=1),
    fine_params=PARAMS,
    bootstrap_samples=50,
)
SIX_RATES = {
    "user_click_rate",
    "user_long_rate",
    "item_click_rate",
    "item_long_rate",
    "user_author_click_rate",
    "user_tag_click_rate",
}


def _log() -> pd.DataFrame:
    log = fixtures.processed_tables(n=4_000)["kuairand", "log_standard_early"]
    rng = np.random.default_rng(0)
    dates = rng.choice([20220410, 20220412, 20220414, 20220416, 20220419, 20220420], len(log))
    return log.assign(date=dates)


def _tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    tables = fixtures.processed_tables(n=4_000)
    return tables["kuairand", "users"], two_tower.item_side_features(
        tables["kuairand", "videos_basic"]
    )


def _tower(window: pd.DataFrame) -> two_tower.TwoTower:
    users, items = _tables()
    config = two_tower.Config(epochs=1, batch=128, threads=1)
    tower = two_tower.TwoTower(users, items, window, config)
    tower.fit()
    return tower


def _affine(
    tower: two_tower.TwoTower, scale: float, shift: float, monkeypatch: pytest.MonkeyPatch
) -> two_tower.TwoTower:
    """A tower whose score is scale * s + shift, with s the score of ``tower``'s vectors rounded to
    multiples of 1/64, so that every score is exact in float32."""
    root = np.float32(np.sqrt(scale))

    def rounded(v: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        return (root * np.round(v * 64) / 64).astype(np.float32)

    def user_vectors(ids: npt.NDArray[np.int64]) -> npt.NDArray[np.float32]:
        last = np.full((len(ids), 1), shift, dtype=np.float32)
        return np.hstack([rounded(tower.user_vectors(ids)), last])

    def item_vectors(ids: npt.NDArray[np.int64]) -> npt.NDArray[np.float32]:
        last = np.ones((len(ids), 1), dtype=np.float32)
        return np.hstack([rounded(tower.item_vectors(ids)), last])

    out = copy.copy(tower)
    monkeypatch.setattr(out, "user_vectors", user_vectors)
    monkeypatch.setattr(out, "item_vectors", item_vectors)
    return out


def test_normalization_removes_a_shift_and_scale_of_either_tower(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log = _log()
    window = splits.window(log, splits.CUTOFF_TRAIN)
    tower = _tower(window)
    users, items = _tables()

    def builder(scale: float, shift: float) -> FeatureBuilder:
        stub = _affine(tower, scale, shift, monkeypatch)
        return FeatureBuilder(window, splits.CUTOFF_TRAIN, users, items, stub)

    train = splits.between(log, 20220416, 20220419)
    valid = splits.between(log, 20220420, 20220420)
    rows = splits.between(log, 20220410, 20220420)
    v1 = variants.VARIANTS["V1"]
    plain = variants.fit_variant(v1, builder(1, 0), builder(1, 0), train, valid, PARAMS)
    shifted = variants.fit_variant(v1, builder(4, 0.5), builder(0.25, -1.25), train, valid, PARAMS)

    x_plain, x_shifted = plain.c2.build_rows(rows), shifted.c2.build_rows(rows)
    pd.testing.assert_frame_equal(x_shifted, x_plain, check_exact=False, rtol=1e-9)
    # The trees split on the tower score, so a shift that reached them would move predictions
    for booster in plain.ranker.boosters.values():
        gain = dict(zip(booster.feature_name(), booster.feature_importance("gain"), strict=True))
        assert gain["tower_score"] > 0
    shifted_pred, plain_pred = shifted.ranker.predict(x_shifted), plain.ranker.predict(x_plain)
    for target in fine.TARGETS:
        np.testing.assert_array_equal(shifted_pred[target], plain_pred[target])


def test_v2_drops_exactly_the_six_rates() -> None:
    log = _log()
    window = splits.window(log, splits.CUTOFF_TRAIN)
    users, items = _tables()
    raw = FeatureBuilder(window, splits.CUTOFF_TRAIN, users, items, _tower(window))
    train = splits.between(log, 20220416, 20220419)
    valid = splits.between(log, 20220420, 20220420)
    v1, v2 = (
        variants.fit_variant(variants.VARIANTS[name], raw, raw, train, valid, PARAMS).ranker
        for name in ("V1", "V2")
    )
    for target in fine.TARGETS:
        kept_v1 = set(v1.boosters[target].feature_name())
        kept_v2 = set(v2.boosters[target].feature_name())
        assert kept_v1 == set(raw.build_rows(valid).columns)
        assert kept_v2 == kept_v1 - SIX_RATES


def test_v0_and_t_follow_the_path_of_c2(tmp_path: Path) -> None:
    fixtures.write_processed(tmp_path, n=4_000)
    data = evaluate.load_inputs(tmp_path, SETTINGS.bootstrap_samples)
    retrieval = evaluate.retrieve(data, SETTINGS.tower, {})
    model = evaluate.fit_fine_ranker(data, SETTINGS, {})
    c2 = evaluate.score_evaluation_rows(data, retrieval.builder, model.ranker).ranking
    scored = variants.score(data, SETTINGS, {})
    for metric in ("gauc_click", "gauc_long_view", "ndcg5_click"):
        assert np.isfinite(c2["fused"][metric]).sum() > 0
        np.testing.assert_array_equal(scored.per_user["V0"][metric], c2["fused"][metric])
        np.testing.assert_array_equal(scored.per_user["T"][metric], c2["two_tower"][metric])


def test_variants_read_aligned_labels_of_the_evaluation_half(tmp_path: Path) -> None:
    # As in test_evaluate: even items are clicked in the standard logs and by evaluation-half
    # users in the random log, odd items by simulator-half users. With 20,000 rows every even
    # item has clicks before c1, so the popularity rank, V2's strongest feature left, separates
    # the items in the same way at both cutoffs
    fixtures.write_processed(tmp_path, n=20_000)
    processed = paths.processed_dir(tmp_path, "kuairand")
    _set_clicks(tmp_path, "log_standard_early", _even)
    evaluation, _ = splits.user_halves(kuairand.load(processed, "log_random"))
    _set_clicks(tmp_path, "log_random", lambda log: _even(log) == log["user_id"].isin(evaluation))
    result = variants.run(tmp_path, SETTINGS)
    gauc = {name: v["gauc_click"]["value"] for name, v in result["ranking"].items()}
    assert set(gauc) == {"T", "V0", "V1", "V2"}
    assert all(gauc[name] > 0.95 for name in variants.VARIANTS)
    # T stays far below, so each comparison is V minus T, positive and rejected
    for cid, name in (("C2-V1", "V1"), ("C2-V2", "V2")):
        entry = result["primary"][cid]
        assert entry["value"] == pytest.approx(gauc[name] - gauc["T"], abs=2e-6)
        assert entry["label"] == "better"
    assert set(result["primary"]) == {"C2-V1", "C2-V2"}


def _comparison(difference: float, p_value: float) -> metrics.Comparison:
    estimate = metrics.Estimate(difference, difference - 0.01, difference + 0.01, 100)
    return metrics.Comparison(estimate, p_value)


@pytest.mark.parametrize(
    ("given", "labels"),
    [
        ({"C2-V1": (-0.05, 0.0), "C2-V2": (0.02, 0.04)}, ("worse", "better")),
        # Each p-value is below 0.05, neither is below 0.05 / 2
        (
            {"C2-V1": (-0.05, 0.03), "C2-V2": (0.02, 0.04)},
            ("no detectable difference", "no detectable difference"),
        ),
        ({"C2-V1": (0.01, 0.02), "C2-V2": (-0.02, 0.06)}, ("better", "no detectable difference")),
        ({"C2-V1": (0.0, 0.0), "C2-V2": (0.03, 0.5)}, ("no detectable difference",) * 2),
    ],
)
def test_labels_follow_holm_and_the_sign(
    given: dict[str, tuple[float, float]], labels: tuple[str, str]
) -> None:
    out = variants.primary({cid: _comparison(*v) for cid, v in given.items()}, 1000)
    assert (out["C2-V1"]["label"], out["C2-V2"]["label"]) == labels


def test_check_stops_on_a_changed_auc() -> None:
    raw = np.array([0.5, np.nan, 0.75])
    variants.check(raw, raw.copy())
    with pytest.raises(RuntimeError, match="expected no evaluation user, found 1 of 3"):
        variants.check(raw, np.array([0.5, np.nan, 0.25]))
