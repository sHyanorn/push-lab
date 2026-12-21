"""Off-policy estimators DM, IPS, SNIPS and DR with a cluster bootstrap (METHODS 14.1), the
difference from a current policy on the same resamples (D089), and joint intervals of the
differences of several targets (D102)."""

from __future__ import annotations

import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

ESTIMATORS = ("DM", "IPS", "SNIPS", "DR")
SAMPLES = 1_000
# Fewest resamples ``evaluate`` takes: with fewer, the 2.5% and 97.5% percentiles rest on a few
# resamples each, and one resample gave an interval of a single value
MIN_SAMPLES = 100
CHUNK = 100
# Cap on resample counts held at once (rows x clusters)
CELLS = 20_000_000
# Below this many clusters, or clusters in which the target's and the current policy's weights
# differ, the intervals cover the truth less often than stated (D089)
FEW_CLUSTERS = 50
# Below this effective sample size a few rounds with large weights decide IPS, SNIPS and DR
FEW_EFFECTIVE = 50
# The columns of ``Logged.terms`` as errors name them, for the target and the current policy
TERMS = ("rounds", "reward", "weight", "q_target", "q_logged")
CURRENT_TERMS = ("rounds", "reward", "current_weight", "q_current", "q_logged", "rounds")
# Most targets ``evaluate`` compares at once, and the names it takes for them
TARGETS = 10
NAME = re.compile(r"[A-Za-z0-9_]+")


@dataclass(frozen=True)
class Logged:
    """One target policy evaluated on logged rounds.

    ``weight`` is pi(a_i | x_i) / b(a_i | x_i); ``q_logged`` is q(x_i, a_i) and ``q_target``
    is q(x_i, pi), both from a model that did not see round i, or both None without an outcome
    model, which leaves DM and DR without a value; ``cluster`` groups rounds that are resampled
    together (users, or one per round). ``current_weight`` is the weight of the current policy
    pi_0 that the target is compared with, and ``q_current``, given with it exactly when
    ``q_target`` is, q(x_i, pi_0). Every array given has one dimension and the length of
    ``reward``, every one but ``cluster`` holds finite numbers, and the weights are 0 or more;
    otherwise the constructor stops with an error that names the field. Arrays are read by
    position, so a pandas Series is read in its order whatever its index; a list stops it with a
    TypeError."""

    reward: FloatArray
    weight: FloatArray
    q_logged: FloatArray | None
    q_target: FloatArray | None
    cluster: IntArray
    current_weight: FloatArray | None = None
    q_current: FloatArray | None = None

    def __post_init__(self) -> None:
        if (self.q_logged is None) != (self.q_target is None):
            raise ValueError("q_logged, q_target: expected both or neither")
        if (self.q_current is not None) != (
            self.current_weight is not None and self.q_target is not None
        ):
            raise ValueError(
                "q_current: expected it exactly when current_weight and q_target are given"
            )
        for field in fields(self):
            name, values = field.name, getattr(self, field.name)
            if values is None:
                continue
            if not hasattr(values, "__array__"):
                raise TypeError(f"{name}: expected a NumPy array, found {type(values).__name__}")
            values = np.asarray(values)
            object.__setattr__(self, name, values)
            if np.ndim(values) != 1:
                raise ValueError(f"{name}: expected one dimension, found {np.ndim(values)}")
            if len(values) != len(self.reward):
                raise ValueError(
                    f"{name}: expected {len(self.reward)} values as in reward, found {len(values)}"
                )
            if name != "cluster":
                _refuse(name, values, ~np.isfinite(values), "finite numbers")
            if name.endswith("weight"):
                _refuse(name, values, values < 0, "0 or more")

    def current(self) -> Logged | None:
        """The current policy on the same rounds, or None without one."""
        if self.current_weight is None:
            return None
        return Logged(self.reward, self.current_weight, self.q_logged, self.q_current, self.cluster)

    def terms(self) -> FloatArray:
        """Per round the terms that ``clusters`` adds up: [1, w r, w, q_target,
        w (r - q_logged)], the last two NaN without an outcome model, and, with a current
        policy, the same five for it and 1 where the two policies' weights differ."""
        w, r = self.weight, self.reward
        # Products too large for a float are refused by ``Clusters.of``
        with np.errstate(over="ignore", invalid="ignore"):
            if self.q_logged is None or self.q_target is None:
                q = correction = np.full_like(r, np.nan)
            else:
                q, correction = self.q_target, w * (r - self.q_logged)
            out = [np.ones_like(r), w * r, w, q, correction]
        policy = self.current()
        if policy is not None:
            out += [*policy.terms().T, (w != policy.weight).astype(np.float64)]
        # A row to a term, so that each term lies in one block of memory
        return np.array(out).T

    def weights(self) -> FloatArray:
        """The sum of the weights, the sum of their squares in units of ``scale`` of the largest
        squared, and the largest, a row for the target and, with a current policy, one for it."""
        policy = self.current()
        rows = [self.weight] if policy is None else [self.weight, policy.weight]
        return np.array([[w.sum(), ((w / scale(w.max())) ** 2).sum(), w.max()] for w in rows])

    def clusters(self) -> Clusters:
        """The rounds summed per cluster."""
        _, idx = np.unique(self.cluster, return_inverse=True)
        k = int(idx.max()) + 1
        totals = [np.bincount(idx, weights=t, minlength=k) for t in self.terms().T]
        return Clusters.of(np.stack(totals, axis=1), self.weights())

    def sums(self) -> FloatArray:
        """Per cluster [count, sum w r, sum w, sum q_target, sum w (r - q_logged)]."""
        return self.clusters().sums


def _refuse(name: str, values: FloatArray, bad: npt.NDArray[np.bool_], expected: str) -> None:
    """Stop with the first of ``values`` where ``bad`` holds, if any."""
    if bad.any():
        i = int(np.argmax(bad))
        raise ValueError(f"{name}: expected {expected}, found {float(values[i])!r} at index {i}")


@dataclass(frozen=True)
class Clusters:
    """Rounds summed per cluster, in the order of the cluster ids: all that ``evaluate`` reads,
    so its size grows with the number of clusters, not of rounds. ``sums`` is ``Logged.sums``;
    ``weight_sum``, ``square_sum`` and ``max_weight`` are the sum of the weights, the sum of
    their squares in units of ``scale(max_weight)`` squared, which keeps it a finite number, and
    the largest; with a current policy, ``current`` is the ``Clusters`` of that policy and
    ``differ`` the number of clusters in which the two policies' weights differ in some round."""

    sums: FloatArray
    weight_sum: float
    square_sum: float
    max_weight: float
    current: Clusters | None = None
    differ: int = 0

    @classmethod
    def of(cls, totals: FloatArray, weights: FloatArray) -> Clusters:
        """From ``Logged.terms`` summed per cluster and ``Logged.weights``. A sum per cluster
        too large for the estimates to be finite numbers stops it with an error that names the
        column."""
        # A resample adds up at most len(totals) sums of a column; a quarter of the largest
        # float leaves room for the estimates, their differences and their intervals
        limit = sys.float_info.max / (4 * len(totals))
        names = TERMS if totals.shape[1] == 5 else TERMS + CURRENT_TERMS
        for name, column in zip(names, totals.T, strict=True):
            # Without an outcome model its columns are NaN in every cluster
            found = float(np.abs(column).max())
            if not found <= limit and not np.isnan(column).all():
                raise ValueError(
                    f"{name}: expected sums per cluster of at most {limit:.3g} in absolute value, "
                    f"so that the estimates are finite numbers; found {found:.3g}"
                )

        def policy(i: int) -> Clusters:
            total, squares, largest = map(float, weights[i])
            return cls(np.ascontiguousarray(totals[:, 5 * i : 5 * i + 5]), total, squares, largest)

        if totals.shape[1] == 5:
            return policy(0)
        return replace(policy(0), current=policy(1), differ=int((totals[:, 10] > 0).sum()))


def from_sums(totals: FloatArray) -> FloatArray:
    """Estimates in the order of ``ESTIMATORS`` and then the mean weight, from summed columns
    [..., 5]."""
    n, wr, w, qt, correction = (totals[..., i] for i in range(5))
    dm = qt / n
    with np.errstate(divide="ignore", invalid="ignore"):
        snips = np.where(w > 0, wr / w, np.nan)
    out: FloatArray = np.stack([dm, wr / n, snips, dm + correction / n, w / n], axis=-1)
    return out


def point(logged: Logged) -> dict[str, float]:
    """Each estimator's value; IPS and SNIPS alone without an outcome model."""
    return _point(logged.sums())


def _point(sums: FloatArray) -> dict[str, float]:
    values = dict(zip(ESTIMATORS, map(float, from_sums(sums.sum(axis=0))[:-1]), strict=True))
    return {name: values[name] for name in _given(sums)}


def _given(sums: FloatArray) -> tuple[str, ...]:
    """The estimators that ``sums`` give: IPS and SNIPS alone without an outcome model, whose
    terms are NaN in every cluster."""
    return ("IPS", "SNIPS") if np.isnan(sums[:, 3]).all() else ESTIMATORS


def effective_size(weight: FloatArray) -> float:
    """Kish's effective sample size (sum w)^2 / sum w^2, in units of ``scale`` of the largest
    weight as ``evaluate`` computes it, so that the squares neither overflow nor vanish."""
    unit = scale(weight.max(initial=0.0))
    squares = ((weight / unit) ** 2).sum()
    return float((weight.sum() / unit) ** 2 / squares) if squares > 0 else 0.0


def scale(largest: npt.ArrayLike) -> FloatArray:
    """The power of 2 next above ``largest``: weights divided by that of the largest weight are
    below 1, so their squares add up to a finite number, and the division is exact."""
    return np.ldexp(1.0, np.frexp(largest)[1])


def _effective_size(data: Clusters) -> float:
    """``effective_size`` from the sums of the weights and of their squares."""
    squares, unit = data.square_sum, float(scale(data.max_weight))
    return float((data.weight_sum / unit) ** 2 / squares) if squares > 0 else 0.0


def bootstrap(logged: Logged, samples: int = SAMPLES, seed: int = 0) -> FloatArray:
    """Estimates [sample, estimator] over resamples of clusters with replacement, with the mean
    weight in a last column; the outcome model is held fixed. Fewer than two clusters raise an
    error, since one cluster gives every resample the same rounds. The resamples depend only on
    the clusters, ``samples`` and ``seed``, so two policies on the same rounds get the same
    resamples. Without an outcome model DM and DR are NaN."""
    (boot,) = _resample([logged.sums()], samples, seed)
    return boot


def _resample(tables: list[FloatArray], samples: int, seed: int) -> list[FloatArray]:
    """``bootstrap`` of each of ``tables``, sums per cluster of the same clusters, on one draw
    of resample counts."""
    k = len(tables[0])
    if k < 2:
        raise ValueError(
            f"the intervals resample whole clusters: expected at least 2 clusters, found {k}"
        )
    if seed < 0:
        raise ValueError(f"seed: expected 0 or more, found {seed}")
    rng = np.random.default_rng(seed)
    out = [np.empty((samples, len(ESTIMATORS) + 1)) for _ in tables]
    chunk = max(1, min(CHUNK, CELLS // k))
    for start in range(0, samples, chunk):
        rows = min(chunk, samples - start)
        idx = rng.integers(0, k, size=(rows, k))
        counts = np.stack([np.bincount(r, minlength=k) for r in idx]).astype(np.float64)
        for estimates, sums in zip(out, tables, strict=True):
            estimates[start : start + rows] = from_sums(counts @ sums)
    return out


def evaluate(
    logged: Logged | Clusters | Mapping[str, Logged | Clusters],
    samples: int = SAMPLES,
    seed: int = 0,
) -> dict[str, object]:
    """Every estimator with its 95% percentile interval, IPS and SNIPS alone without an outcome
    model, the number of clusters resampled, the effective sample size, the largest weight and
    the mean weight with its 95% percentile interval, from the rounds or their sums per cluster.
    With a current policy in ``logged``, each estimator also gives its value for that policy
    and the difference target minus current, with a 95% percentile interval over the same
    resamples, and the output gives that policy's effective sample size, largest weight and mean
    weight and a ``verdict``: "unreadable" when the estimate is inconclusive or carries a
    warning, else "target_better" when the difference intervals of IPS and, with an outcome
    model, DR all lie above 0, "target_worse" when they all lie below 0, and "cannot_tell"
    otherwise. ``samples`` below ``MIN_SAMPLES`` or ``seed`` below 0 stops it with an error.

    A mapping of one name gives the output of its target. A mapping of 2 to ``TARGETS`` names,
    each of letters, digits and underscores, gives that output per target under ``targets``,
    with every difference also in a joint interval, ``joint_low`` and ``joint_high``, that holds
    for all targets at once with 95% probability (METHODS 14.1), and ``excludes_0`` when it lies
    on one side of 0; ``joint_factor`` gives per estimator the factor that widens the single
    intervals into the joint ones. Each target's verdict reads its joint intervals, and any
    warning makes every verdict "unreadable". Every target needs the clusters and the current
    policy of the first; the values its output shares with it, ``rounds``, ``clusters`` and
    the current policy's, appear once. Another number of names, another name, a target without
    a current policy or with other clusters or another current policy than the first stops it
    with an error that names it."""
    if samples < MIN_SAMPLES:
        raise ValueError(f"samples: expected at least {MIN_SAMPLES}, found {samples}")
    if isinstance(logged, Mapping):
        if not 1 <= len(logged) <= TARGETS:
            raise ValueError(f"targets: expected 1 to {TARGETS}, found {len(logged)}")
        for name in logged:
            if not NAME.fullmatch(name):
                raise ValueError(
                    f"target name {name!r}: expected letters, digits and underscores only"
                )
        targets = {
            name: data if isinstance(data, Clusters) else data.clusters()
            for name, data in logged.items()
        }
        if len(targets) > 1:
            return _several(targets, samples, seed)
        (logged,) = targets.values()
    data = logged if isinstance(logged, Clusters) else logged.clusters()
    if data.current is None:
        (boot,) = _resample([data.sums], samples, seed)
        return _summarize(data, boot, None)
    boot, current = _resample([data.sums, data.current.sums], samples, seed)
    return _summarize(data, boot, current)


def summarize(
    logged: Logged, boot: FloatArray, current: FloatArray | None = None
) -> dict[str, object]:
    """``evaluate`` with the resamples already drawn: ``boot`` from ``bootstrap`` of ``logged``
    and, for a current policy, ``current`` from ``bootstrap`` of ``logged.current()`` with the
    same ``samples`` and ``seed``. A policy whose weights are all 0 stops with an error. SNIPS
    has no value in a resample where the resampled weights of either policy sum to 0; if any
    resample has none, SNIPS keeps its value but its intervals are empty (``None``). Fewer than
    ``FEW_CLUSTERS`` clusters, an effective sample size below ``FEW_EFFECTIVE`` of the target or
    the current policy, with a current policy fewer than ``FEW_CLUSTERS`` clusters in which its
    weights differ from the target's in some round, or resamples without SNIPS add a one-line
    ``warning``. ``boot`` or ``current`` with another number of columns than ``bootstrap``
    gives, one per estimator and the mean weight, stops it with an error that names it."""
    for name, draws in (("boot", boot), ("current", current)):
        if draws is not None and draws.shape[1] != len(ESTIMATORS) + 1:
            raise ValueError(
                f"{name}: expected {len(ESTIMATORS) + 1} columns as bootstrap gives them, the "
                f"estimators and the mean weight, found {draws.shape[1]}"
            )
    return _summarize(logged.clusters(), boot, current)


def _summarize(
    data: Clusters, boot: FloatArray, current: FloatArray | None, undefined: int | None = None
) -> dict[str, object]:
    """``summarize`` of the sums per cluster; ``undefined``, if given, replaces the number of
    resamples in which SNIPS has no value."""
    rounds = int(data.sums[:, 0].sum())
    for policy, sums in (("target", data), ("current", data.current)):
        if sums is not None and sums.weight_sum == 0:
            raise ValueError(
                f"the {policy} policy never chooses a logged action: expected a weight above 0, "
                f"found 0 in all {rounds} rounds"
            )
    names = _given(data.sums)
    columns = [ESTIMATORS.index(name) for name in names]
    # Each resample's mean weight, in the last column, of the target and the current policy
    means = [draws[:, -1] for draws in (boot, current) if draws is not None]
    boot = boot[:, columns]
    current = None if current is None else current[:, columns]
    est = _point(data.sums)
    # Only SNIPS can lack a value, in a resample whose weights sum to 0; it then has no interval
    if undefined is None:
        draws = boot if current is None else np.hstack([boot, current])
        undefined = int(np.isnan(draws).any(axis=1).sum())
    shown = np.array([name != "SNIPS" or not undefined for name in names])
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    estimates: dict[str, dict[str, object]] = {
        name: {"value": est[name], **_interval(lo, hi, keep)}
        for name, lo, hi, keep in zip(names, low, high, shown, strict=True)
    }
    clusters, size = len(data.sums), _effective_size(data)
    out: dict[str, object] = {
        # SPEC Section 5: estimators whose intervals do not overlap make the estimate inconclusive
        "inconclusive": bool(low[shown].max() > high[shown].min()),
        "estimates": estimates,
        "effective_size": size,
        "rounds": rounds,
        "clusters": clusters,
        "max_weight": float(data.max_weight),
        "mean_weight": _mean_weight(data.sums, means[0]),
    }
    # The estimators that weight the rounds, as the warnings name them
    weighted = "IPS, SNIPS and DR" if "DR" in names else "IPS and SNIPS"
    warnings: list[str] = []
    verdict = None
    if clusters < FEW_CLUSTERS:
        warnings.append(
            f"{clusters} clusters: intervals over fewer than {FEW_CLUSTERS} clusters "
            "can be too narrow"
        )
    if size < FEW_EFFECTIVE:
        warnings.append(
            f"effective sample size {size:.4g}: below {FEW_EFFECTIVE}, a few rounds with large "
            f"weights decide {weighted}"
        )
    if data.current is not None and current is not None:
        current_size = _effective_size(data.current)
        out["current_effective_size"] = current_size
        out["current_max_weight"] = float(data.current.max_weight)
        out["current_mean_weight"] = _mean_weight(data.current.sums, means[1])
        if current_size < FEW_EFFECTIVE:
            warnings.append(
                f"effective sample size of the current policy {current_size:.4g}: below "
                f"{FEW_EFFECTIVE}, a few rounds with large weights decide its {weighted} and the "
                "differences"
            )
        if data.differ < FEW_CLUSTERS:
            warnings.append(
                f"{data.differ} clusters with different weights: difference intervals over "
                f"fewer than {FEW_CLUSTERS} such clusters can be too narrow"
            )
        values = _point(data.current.sums)
        d_low, d_high = np.percentile(boot - current, [2.5, 97.5], axis=0)
        for name, lo, hi, keep in zip(names, d_low, d_high, shown, strict=True):
            estimates[name]["current"] = values[name]
            estimates[name]["difference"] = {
                "value": est[name] - values[name],
                **_interval(lo, hi, keep),
            }
        # The primary estimators (METHODS 14.4): IPS and, with the outcome model, DR
        read = [names.index(name) for name in ("IPS", "DR") if name in names]
        if (d_low[read] > 0).all():
            verdict = "target_better"
        elif (d_high[read] < 0).all():
            verdict = "target_worse"
        else:
            verdict = "cannot_tell"
    if undefined:
        which = "" if current is None else " of the target or the current policy"
        warnings.append(
            f"SNIPS has no value in {undefined} of {len(boot)} resamples, in which the weights"
            f"{which} sum to 0, so its intervals are empty"
        )
    if warnings:
        out["warning"] = "; ".join(warnings)
    if verdict is not None:
        unreadable = out["inconclusive"] or warnings
        out = {"verdict": "unreadable" if unreadable else verdict, **out}
    return out


def _several(targets: dict[str, Clusters], samples: int, seed: int) -> dict[str, object]:
    """``evaluate`` of two or more targets on the same clusters and current policy."""
    first, data = next(iter(targets.items()))
    base = data.current
    for name, data in targets.items():
        if data.current is None:
            raise ValueError(f"{name}: expected a current policy to compare the targets with")
        if base is None or not np.array_equal(data.current.sums, base.sums, equal_nan=True):
            raise ValueError(f"{name}: expected the clusters and the current policy of {first}")
        if data.weight_sum == 0:
            raise ValueError(
                f"the target policy {name} never chooses a logged action: expected a weight "
                f"above 0, found 0 in all {int(data.sums[:, 0].sum())} rounds"
            )
    assert base is not None
    *boots, current = _resample(
        [data.sums for data in targets.values()] + [base.sums], samples, seed
    )
    names = _given(base.sums)
    # A resample in which SNIPS has no value for any policy leaves it without intervals
    undefined = int(np.isnan(np.hstack([*boots, current])).any(axis=1).sum())
    single: dict[str, Any] = {
        name: _summarize(data, boot, current, undefined)
        for (name, data), boot in zip(targets.items(), boots, strict=True)
    }
    # The ceil(0.95 B)-th smallest of the largest scaled distances over the targets
    rank = -(-95 * samples // 100) - 1
    factors: dict[str, float | None] = {}
    for estimator in names:
        column = ESTIMATORS.index(estimator)
        d = np.stack([boot[:, column] - current[:, column] for boot in boots], axis=1)
        low, middle, high = np.percentile(d, [2.5, 50, 97.5], axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(d > middle, (d - middle) / (high - middle), (middle - d) / (middle - low))
        s[d == middle] = 0
        factor = max(1.0, float(np.partition(s.max(axis=1), rank)[rank]))
        if estimator == "SNIPS" and undefined:
            factor = np.nan
        joint_low = low - (factor - 1) * (middle - low)
        joint_high = high + (factor - 1) * (high - middle)
        factors[estimator] = factor if np.isfinite(factor) else None
        for found, lo, hi in zip(single.values(), joint_low, joint_high, strict=True):
            ends = [float(end) if np.isfinite(end) else None for end in (lo, hi)]
            found["estimates"][estimator]["difference"] |= {
                "joint_low": ends[0],
                "joint_high": ends[1],
                "excludes_0": None if None in ends else bool(lo > 0 or hi < 0),
            }
    some = next(iter(single.values()))
    clusters = some["clusters"]
    weighted = "IPS, SNIPS and DR" if "DR" in names else "IPS and SNIPS"
    warnings: list[str] = []
    if clusters < FEW_CLUSTERS:
        warnings.append(
            f"{clusters} clusters: intervals over fewer than {FEW_CLUSTERS} clusters "
            "can be too narrow"
        )
    for name, found in single.items():
        if found["effective_size"] < FEW_EFFECTIVE:
            warnings.append(
                f"effective sample size of the target {name} {found['effective_size']:.4g}: below "
                f"{FEW_EFFECTIVE}, a few rounds with large weights decide its {weighted} and its "
                "differences"
            )
    if some["current_effective_size"] < FEW_EFFECTIVE:
        warnings.append(
            f"effective sample size of the current policy {some['current_effective_size']:.4g}: "
            f"below {FEW_EFFECTIVE}, a few rounds with large weights decide its {weighted} and "
            "the differences"
        )
    for name, data in targets.items():
        if data.differ < FEW_CLUSTERS:
            warnings.append(
                f"{data.differ} clusters with different weights for the target {name}: "
                f"difference intervals over fewer than {FEW_CLUSTERS} such clusters can be too "
                "narrow"
            )
    if undefined:
        warnings.append(
            f"SNIPS has no value in {undefined} of {samples} resamples, in which the weights of "
            "a target or the current policy sum to 0, so its intervals are empty"
        )
    # The primary estimators (METHODS 14.4): IPS and, with the outcome model, DR
    read = [name for name in ("IPS", "DR") if name in names]
    per_target: dict[str, object] = {}
    for name, found in single.items():
        joint = [found["estimates"][estimator]["difference"] for estimator in read]
        if all(d["joint_low"] is not None and d["joint_low"] > 0 for d in joint):
            verdict = "target_better"
        elif all(d["joint_high"] is not None and d["joint_high"] < 0 for d in joint):
            verdict = "target_worse"
        else:
            verdict = "cannot_tell"
        keys = ("inconclusive", "estimates", "effective_size", "max_weight", "mean_weight")
        per_target[name] = {
            "verdict": "unreadable" if found["inconclusive"] or warnings else verdict,
            **{key: found[key] for key in keys},
        }
    shared = (
        "rounds",
        "clusters",
        "current_effective_size",
        "current_max_weight",
        "current_mean_weight",
    )
    out: dict[str, object] = {
        "targets": per_target,
        "joint_factor": factors,
        **{key: some[key] for key in shared},
    }
    if warnings:
        out["warning"] = "; ".join(warnings)
    return out


def _mean_weight(sums: FloatArray, draws: FloatArray) -> dict[str, float]:
    """The mean weight of the rounds summed in ``sums`` with its 95% percentile interval over
    the mean weights ``draws`` of the resamples."""
    low, high = np.percentile(draws, [2.5, 97.5])
    value = float(from_sums(sums.sum(axis=0))[-1])
    return {"value": value, "ci_low": float(low), "ci_high": float(high)}


def _interval(low: float, high: float, keep: bool) -> dict[str, float | None]:
    """``ci_low`` and ``ci_high``, both None unless ``keep``."""
    if not keep:
        return {"ci_low": None, "ci_high": None}
    return {"ci_low": float(low), "ci_high": float(high)}
