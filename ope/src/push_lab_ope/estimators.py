"""Off-policy estimators DM, IPS, SNIPS and DR with a cluster bootstrap (METHODS 14.1), and the
difference from a current policy on the same resamples (D089)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

ESTIMATORS = ("DM", "IPS", "SNIPS", "DR")
SAMPLES = 1_000
CHUNK = 100
# Cap on resample counts held at once (rows x clusters)
CELLS = 20_000_000
# Below this many clusters, or clusters in which the target's and the current policy's weights
# differ, the intervals cover the truth less often than stated (D089)
FEW_CLUSTERS = 50


@dataclass(frozen=True)
class Logged:
    """One target policy evaluated on logged rounds.

    ``weight`` is pi(a_i | x_i) / b(a_i | x_i); ``q_logged`` is q(x_i, a_i) and ``q_target``
    is q(x_i, pi), both from a model that did not see round i; ``cluster`` groups rounds that
    are resampled together (users, or one per round). ``current_weight`` and ``q_current``,
    given together or not at all, are the weight and q(x_i, pi_0) of the current policy pi_0
    that the target is compared with."""

    reward: FloatArray
    weight: FloatArray
    q_logged: FloatArray
    q_target: FloatArray
    cluster: IntArray
    current_weight: FloatArray | None = None
    q_current: FloatArray | None = None

    def current(self) -> Logged | None:
        """The current policy on the same rounds, or None without one."""
        if self.current_weight is None or self.q_current is None:
            return None
        return Logged(self.reward, self.current_weight, self.q_logged, self.q_current, self.cluster)

    def sums(self) -> FloatArray:
        """Per cluster [count, sum w r, sum w, sum q_target, sum w (r - q_logged)]."""
        _, idx = np.unique(self.cluster, return_inverse=True)
        k = int(idx.max()) + 1
        columns = (
            np.ones_like(self.reward),
            self.weight * self.reward,
            self.weight,
            self.q_target,
            self.weight * (self.reward - self.q_logged),
        )
        return np.stack([np.bincount(idx, weights=c, minlength=k) for c in columns], axis=1)


def from_sums(totals: FloatArray) -> FloatArray:
    """Estimates in the order of ``ESTIMATORS`` from summed columns [..., 5]."""
    n, wr, w, qt, correction = (totals[..., i] for i in range(5))
    dm = qt / n
    with np.errstate(divide="ignore", invalid="ignore"):
        snips = np.where(w > 0, wr / w, np.nan)
    out: FloatArray = np.stack([dm, wr / n, snips, dm + correction / n], axis=-1)
    return out


def point(logged: Logged) -> dict[str, float]:
    values = from_sums(logged.sums().sum(axis=0))
    return dict(zip(ESTIMATORS, map(float, values), strict=True))


def effective_size(weight: FloatArray) -> float:
    """Kish's effective sample size (sum w)^2 / sum w^2."""
    return float(weight.sum() ** 2 / (weight**2).sum()) if (weight**2).sum() > 0 else 0.0


def bootstrap(logged: Logged, samples: int = SAMPLES, seed: int = 0) -> FloatArray:
    """Estimates [sample, estimator] over resamples of clusters with replacement; the outcome
    model is held fixed. Fewer than two clusters raise an error, since one cluster gives every
    resample the same rounds. The resamples depend only on the clusters, ``samples`` and
    ``seed``, so two policies on the same rounds get the same resamples."""
    sums = logged.sums()
    k = len(sums)
    if k < 2:
        raise ValueError(
            f"the intervals resample whole clusters: expected at least 2 clusters, found {k}"
        )
    rng = np.random.default_rng(seed)
    out = np.empty((samples, len(ESTIMATORS)))
    chunk = max(1, min(CHUNK, CELLS // k))
    for start in range(0, samples, chunk):
        rows = min(chunk, samples - start)
        idx = rng.integers(0, k, size=(rows, k))
        counts = np.stack([np.bincount(r, minlength=k) for r in idx]).astype(np.float64)
        out[start : start + rows] = from_sums(counts @ sums)
    return out


def evaluate(logged: Logged, samples: int = SAMPLES, seed: int = 0) -> dict[str, object]:
    """Every estimator with its 95% percentile interval, the number of clusters resampled, the
    effective sample size and the largest weight. With a current policy in ``logged``, each
    estimator also gives its value for that policy and the difference target minus current,
    with a 95% percentile interval over the same resamples."""
    current = logged.current()
    boot = bootstrap(logged, samples, seed)
    return summarize(logged, boot, None if current is None else bootstrap(current, samples, seed))


def summarize(
    logged: Logged, boot: FloatArray, current: FloatArray | None = None
) -> dict[str, object]:
    """``evaluate`` with the resamples already drawn: ``boot`` from ``bootstrap`` of ``logged``
    and, for a current policy, ``current`` from ``bootstrap`` of ``logged.current()`` with the
    same ``samples`` and ``seed``. Every resample must give every estimator a value; SNIPS has
    none where the resampled weights sum to 0. Fewer than ``FEW_CLUSTERS`` clusters, or with a
    current policy fewer than ``FEW_CLUSTERS`` clusters in which its weights differ from the
    target's in some round, add a one-line ``warning``."""
    est = point(logged)
    draws = boot if current is None else np.hstack([boot, current])
    undefined = int(np.isnan(draws).any(axis=1).sum())
    if undefined:
        raise ValueError(
            "a resample leaves an estimator without a value (SNIPS where the weights sum to 0): "
            f"expected 0 such resamples, found {undefined} of {len(boot)}"
        )
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    estimates: dict[str, dict[str, object]] = {
        name: {"value": est[name], "ci_low": float(lo), "ci_high": float(hi)}
        for name, lo, hi in zip(ESTIMATORS, low, high, strict=True)
    }
    warnings: list[str] = []
    clusters = len(np.unique(logged.cluster))
    if clusters < FEW_CLUSTERS:
        warnings.append(
            f"{clusters} clusters: intervals over fewer than {FEW_CLUSTERS} clusters "
            "can be too narrow"
        )
    policy = logged.current()
    if policy is not None and current is not None:
        differ = len(np.unique(logged.cluster[logged.weight != policy.weight]))
        if differ < FEW_CLUSTERS:
            warnings.append(
                f"{differ} clusters with different weights: difference intervals over fewer "
                f"than {FEW_CLUSTERS} such clusters can be too narrow"
            )
        values = point(policy)
        d_low, d_high = np.percentile(boot - current, [2.5, 97.5], axis=0)
        for name, lo, hi in zip(ESTIMATORS, d_low, d_high, strict=True):
            estimates[name]["current"] = values[name]
            estimates[name]["difference"] = {
                "value": est[name] - values[name],
                "ci_low": float(lo),
                "ci_high": float(hi),
            }
    out: dict[str, object] = {
        # SPEC Section 5: estimators whose intervals do not overlap make the estimate inconclusive
        "inconclusive": bool(low.max() > high.min()),
        "estimates": estimates,
        "effective_size": effective_size(logged.weight),
        "rounds": len(logged.weight),
        "clusters": clusters,
        "max_weight": float(logged.weight.max()),
    }
    if warnings:
        out["warning"] = "; ".join(warnings)
    return out
