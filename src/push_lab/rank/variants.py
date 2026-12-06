"""Fine-ranker variants after C2 (METHODS 17), on the random-exposure evaluation half.

Writes ``results/ranking_variants.json``. One tower per cutoff, fitted as ``rank.evaluate`` fits
them, serves the two-tower score T and the variants V0, V1 and V2.
"""

import argparse
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from push_lab import stats
from push_lab.data import paths, splits
from push_lab.rank import evaluate, fine, metrics
from push_lab.rank.features import FeatureBuilder, fit_cutoff
from push_lab.runtime import code_commit, rounded, write_json

# The six smoothed rates of METHODS 5
RATES = (
    "user_click_rate",
    "user_long_rate",
    "item_click_rate",
    "item_long_rate",
    "user_author_click_rate",
    "user_tag_click_rate",
)

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Variant:
    normalized: bool
    dropped: tuple[str, ...]


VARIANTS = {
    "V0": Variant(normalized=False, dropped=()),
    "V1": Variant(normalized=True, dropped=()),
    "V2": Variant(normalized=True, dropped=RATES),
}
# Registered comparisons against T, one Holm family
COMPARISONS = {"C2-V1": "V1", "C2-V2": "V2"}
# Reported with intervals, not read
DIFFERENCES = (("V0", "T"), ("V1", "V0"), ("V2", "V1"))


@dataclass(frozen=True)
class Fitted:
    """A variant's fine ranker and the builders of its features at c1 and c2."""

    ranker: fine.FineRanker
    c1: FeatureBuilder
    c2: FeatureBuilder


@dataclass(frozen=True)
class Scored:
    """Per-user metrics of T and every variant on the evaluation rows, with the fits."""

    per_user: dict[str, dict[str, FloatArray]]
    # V1's scores, whose features hold the normalized tower score at c2
    normalized: evaluate.RowScores
    fitted: dict[str, Fitted]
    train_rows: pd.DataFrame
    valid_rows: pd.DataFrame
    window_rows: dict[str, int]


def fit_variant(
    variant: Variant,
    c1: FeatureBuilder,
    c2: FeatureBuilder,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    params: dict[str, Any],
) -> Fitted:
    """The fine ranker of Section 5 on the variant's features; ``c1`` and ``c2`` hold the raw
    tower score."""
    if variant.normalized:
        c1, c2 = c1.normalized(), c2.normalized()
    ranker = fine.FineRanker.fit(c1, train, valid, params, drop=variant.dropped)
    return Fitted(ranker, c1, c2)


def score(data: evaluate.Inputs, s: evaluate.Settings, timings: dict[str, float]) -> Scored:
    """Fit the towers in the order of ``rank.evaluate`` (c2 first) and every variant on them,
    then score the evaluation rows as ``rank.evaluate`` scores C2."""
    window2, raw2 = fit_cutoff(
        data.standard, splits.CUTOFF_EVAL, data.users, data.items, s.tower, timings
    )
    window1, raw1 = fit_cutoff(
        data.standard, splits.CUTOFF_TRAIN, data.users, data.items, s.tower, timings
    )
    train_rows = splits.between(data.standard, *splits.LABELS_TRAIN)
    valid_rows = splits.between(data.standard, *splits.LABELS_VALID)

    fitted: dict[str, Fitted] = {}
    rows: dict[str, evaluate.RowScores] = {}
    for name, variant in VARIANTS.items():
        start = time.perf_counter()
        fitted[name] = fit_variant(variant, raw1, raw2, train_rows, valid_rows, s.fine_params)
        timings[f"fine_fit_s_{name}"] = rounded(time.perf_counter() - start)
        rows[name] = evaluate.score_evaluation_rows(data, fitted[name].c2, fitted[name].ranker)

    t = rows["V0"].ranking["two_tower"]
    for name, variant in VARIANTS.items():
        if variant.normalized:
            check(t["gauc_click"], rows[name].ranking["two_tower"]["gauc_click"])
    per_user = {"T": t} | {name: r.ranking["fused"] for name, r in rows.items()}
    window_rows = {"c1": len(window1), "c2": len(window2)}
    return Scored(per_user, rows["V1"], fitted, train_rows, valid_rows, window_rows)


def check(raw: FloatArray, normalized: FloatArray) -> None:
    """METHODS 17: the normalized score has T's per-user AUC for every evaluation user."""
    differ = ~((raw == normalized) | (np.isnan(raw) & np.isnan(normalized)))
    if differ.any():
        raise RuntimeError(
            "the normalized tower score changes the per-user AUC: expected no evaluation user, "
            f"found {int(differ.sum())} of {len(raw)}"
        )


def label(difference: float, rejected: bool) -> str:
    if rejected and difference > 0:
        return "better"
    if rejected and difference < 0:
        return "worse"
    return "no detectable difference"


def primary(
    comparisons: dict[str, metrics.Comparison], bootstrap_samples: int
) -> dict[str, dict[str, Any]]:
    """C2-V1 and C2-V2 with Holm's decisions across the two and their labels."""
    rejected = stats.holm({cid: c.p_value for cid, c in comparisons.items()})
    return {
        cid: {"comparison": f"{COMPARISONS[cid]} - T", "metric": "gauc_click"}
        | evaluate._est(c.difference)
        | {
            "p_value": rounded(c.p_value),
            "holm_rejected": rejected[cid],
            "label": label(c.difference.value, rejected[cid]),
            # With B resamples the smallest nonzero p-value is 2/B; 0 means below it
            "p_value_resolution": rounded(2 / bootstrap_samples),
        }
        for cid, c in comparisons.items()
    }


def gains(ranker: fine.FineRanker) -> dict[str, dict[str, float]]:
    """Each booster's top-10 features by gain."""
    return {
        target: dict(
            sorted(
                zip(
                    booster.feature_name(),
                    (round(float(g), 1) for g in booster.feature_importance("gain")),
                    strict=True,
                ),
                key=lambda kv: -kv[1],
            )[:10]
        )
        for target, booster in ranker.boosters.items()
    }


def moments(builder: FeatureBuilder) -> dict[str, float]:
    if builder.tower_moments is None:
        raise ValueError("expected a builder with the tower score normalized, found the raw score")
    mean, sd = builder.tower_moments
    return {"mean": rounded(mean), "sd": rounded(sd)}


def quantiles(scored: Scored) -> dict[str, dict[str, float]]:
    """Quantiles of the normalized tower score, as METHODS 1 reports those of the raw score."""
    v1, train, valid = scored.fitted["V1"], scored.train_rows, scored.valid_rows
    scores = {
        "c1_training_rows": v1.c1.build_rows(train)["tower_score"],
        "c2_evaluation_rows": scored.normalized.x_eval["tower_score"],
        "c1_validation_rows": v1.c1.build_rows(valid)["tower_score"],
        "c2_on_the_same_validation_rows": v1.c2.build_rows(valid)["tower_score"],
    }
    return {k: evaluate._quantiles(v) for k, v in scores.items()}


def run(root: Path, settings: evaluate.Settings | None = None) -> dict[str, Any]:
    s = settings or evaluate.Settings()
    timings: dict[str, float] = {}
    start = time.perf_counter()
    data = evaluate.load_inputs(root, s.bootstrap_samples)
    scored = score(data, s, timings)
    per_user, idx, v1 = scored.per_user, data.idx, scored.fitted["V1"]

    def compare(a: str, b: str) -> metrics.Comparison:
        return metrics.compare(per_user[a]["gauc_click"], per_user[b]["gauc_click"], idx)

    result = {
        "setup": {
            "evaluation_users": len(data.eval_users),
            "evaluation_impressions": len(data.rows),
            "window_rows": scored.window_rows,
            "fine_training_rows": len(scored.train_rows),
            "fine_validation_rows": len(scored.valid_rows),
            "rates_dropped_in_V2": list(RATES),
        },
        # score() stops the run before this point if the check fails
        "check": {"per_user_auc_of_T_equals_the_normalized_score": True},
        "ranking": evaluate.ranking_estimates(replace(scored.normalized, ranking=per_user), idx),
        "primary": primary(
            {cid: compare(v, "T") for cid, v in COMPARISONS.items()}, s.bootstrap_samples
        ),
        "differences_gauc_click": {
            f"{a} - {b}": evaluate._est(compare(a, b).difference) for a, b in DIFFERENCES
        },
        "tower_score_normalization": {"c1": moments(v1.c1), "c2": moments(v1.c2)},
        "normalized_tower_score_quantiles": quantiles(scored),
        "fine": {
            name: {"best_rounds": f.ranker.best_rounds, "feature_gain_top10": gains(f.ranker)}
            for name, f in scored.fitted.items()
        },
    }
    timings["total_s"] = rounded(time.perf_counter() - start)
    return result | {"timings_s": timings}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-ranker variants after C2 (METHODS 17).")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository root")
    args = parser.parse_args(argv)
    result = {"commit": code_commit(args.root)} | run(args.root)
    out = args.root / paths.RESULTS / "ranking_variants.json"
    write_json(out, result, indent=2)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
