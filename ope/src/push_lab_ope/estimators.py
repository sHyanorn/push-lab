"""Off-policy estimators DM, IPS, SNIPS and DR with a cluster bootstrap (METHODS 14.1), and the
difference from a current policy on the same resamples (D089)."""

from __future__ import annotations

import math
import sys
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
# Below this effective number of rounds in which the two policies differ and the reward is not the
# most common one, or below ``FEW_EFFECTIVE`` whatever the reward, the log gives no direction (D111,
# D112). Rewards that count as fewer equal ones than this give none against the policy that fewer
# rounds show (D114)
FEW_REWARDED = 20
# How much longer than the counts ask for ``reason`` says that a log has to be: at the length they
# ask for 41% of the logs still fall just short, and at this one 18% (D122)
SPARE = 1.25
# A mean weight further than this many standard errors and further than ``ROUNDING`` from 1, on the
# log or in a segment of ``FEW_CLUSTERS`` or more, carries a warning (D105)
ERRORS = 5
# Leaves out probabilities rounded in the file
ROUNDING = 0.001
# The most logs with right propensities, as a share, that may warn that the target's action reached
# too few clusters (D108)
RARELY = 0.001
# The fewest copies of rounds with a reward that carry a warning, the least share that they are of
# the rounds with a reward that one policy sends more often than the other, and how many standard
# errors they lie beyond chance (D123)
COPIES = 10
COPIED = 0.25
BEYOND = 4
# How far ``propensity_target`` may lie from the propensity of the same action, as a share of it
SAME = 1e-6
# The lowest probability whose inverse is used as it is, so that sums of inverses are finite
LEAST = 1e-200
# The columns of ``Logged.terms`` as errors name them, for the target and the current policy
TERMS = ("rounds", "reward", "weight", "q_target", "q_logged")
CURRENT_TERMS = ("rounds", "reward", "current_weight", "q_current", "q_logged", "rounds", "cost")


@dataclass(frozen=True)
class Logged:
    """One target policy evaluated on logged rounds.

    ``weight`` is pi(a_i | x_i) / b(a_i | x_i); ``q_logged`` is q(x_i, a_i) and ``q_target``
    is q(x_i, pi), both from a model that did not see round i, or both None without an outcome
    model, which leaves DM and DR without a value; ``cluster`` groups rounds that are resampled
    together (users, or one per round). ``current_weight`` is the weight of the current policy
    pi_0 that the target is compared with, and ``q_current``, given with it exactly when
    ``q_target`` is, q(x_i, pi_0). ``segment`` labels groups of rounds that the logging policy may
    treat differently, in which the mean weights are judged on their own, and ``propensity`` is
    b(a_i | x_i), whose lowest value sets the least error of a mean weight; without it that is one
    over the largest weight. ``propensity_target``, for a target that picks one action, is the
    probability with which the logging policy would have picked that action in the round, whatever
    it logged; the error of the target's mean weight then uses it in place of the lowest value.
    ``cost`` is what each round cost, known when it was sent: the estimates are then of the reward
    less the cost, and the rewards are counted by ``reward`` alone (D116).
    Every array given has one dimension and the length of ``reward``, every one but ``cluster`` and
    ``segment`` holds finite numbers, kept as float64, the weights and costs are 0 or more, the
    propensities in (0, 1] and ``propensity_target`` in [0, 1] and one over ``weight`` where that is
    above 0; otherwise the constructor stops with an error that names the field.
    Arrays are read by position, so a pandas Series is read in its order whatever its index; a list
    stops it with a TypeError."""

    reward: FloatArray
    weight: FloatArray
    q_logged: FloatArray | None
    q_target: FloatArray | None
    cluster: IntArray
    current_weight: FloatArray | None = None
    q_current: FloatArray | None = None
    segment: npt.NDArray[np.generic] | None = None
    propensity: FloatArray | None = None
    propensity_target: FloatArray | None = None
    cost: FloatArray | None = None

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
            if name not in ("cluster", "segment"):
                if values.dtype.kind not in "biuf":
                    raise TypeError(f"{name}: expected numbers, found the type {values.dtype}")
                # Integers and booleans hold no NaN, and float32 adds up with 7 digits
                values = values.astype(np.float64, copy=False)
            object.__setattr__(self, name, values)
            if np.ndim(values) != 1:
                raise ValueError(f"{name}: expected one dimension, found {np.ndim(values)}")
            if len(values) != len(self.reward):
                raise ValueError(
                    f"{name}: expected {len(self.reward)} values as in reward, found {len(values)}"
                )
            if name not in ("cluster", "segment"):
                _refuse(name, values, ~np.isfinite(values), "finite numbers")
            if name.endswith("weight") or name == "cost":
                _refuse(name, values, values < 0, "0 or more")
            if name == "propensity":
                _refuse(name, values, (values <= 0) | (values > 1), "(0, 1]")
            if name == "propensity_target":
                _refuse(name, values, (values < 0) | (values > 1), "[0, 1]")
                # Where the target's action was logged, both name the same probability
                off = (self.weight > 0) & (np.abs(self.weight * values - 1) > SAME)
                _refuse(name, values, off, "1 / weight, for a target that picks one action")

    def current(self) -> Logged | None:
        """The current policy on the same rounds, or None without one."""
        if self.current_weight is None:
            return None
        return Logged(self.gain(), self.current_weight, self.q_logged, self.q_current, self.cluster)

    def gain(self) -> FloatArray:
        """The reward of each round less its cost."""
        return self.reward if self.cost is None else self.reward - self.cost

    def terms(self) -> FloatArray:
        """Per round the terms that ``clusters`` adds up: [1, w r, w, q_target,
        w (r - q_logged)], the last two NaN without an outcome model, and, with a current
        policy, the same five for it, 1 where the two policies' weights differ and, with
        ``cost``, the cost times the distance of the two weights. r is the reward less the cost."""
        w, r = self.weight, self.gain()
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
            if self.cost is not None:
                out.append((w - policy.weight) * self.cost)
        # A row to a term, so that each term lies in one block of memory
        return np.array(out).T

    def known(self) -> FloatArray | None:
        """Per round what follows from ``propensity_target`` (METHODS 14.1): the variance of the
        target's weight, 1 where the logging policy could not pick the target's action, the distance
        of the weight from 1 in standard deviations, 0 without variance, its square and, last,
        ``propensity_target``."""
        p = self.propensity_target
        if p is None:
            return None
        variance = np.where(p > 0, 1 / np.maximum(p, LEAST) - 1, 0.0)
        deviation = np.sqrt(variance)
        # The weight is 1 / p where the target's action was logged and else 0
        below = np.divide(-1.0, deviation, out=np.zeros(len(p)), where=deviation > 0)
        distance = np.where(self.weight > 0, deviation, below)
        return np.array([variance, p == 0, distance, distance**2, p]).T

    def mean_terms(self) -> FloatArray:
        """Per round the terms that the mean weights of a segment need: 1, the weight and its
        square, with a current policy the same two for it and with ``propensity_target`` the first
        two and the last of ``known``."""
        out = [np.ones(len(self.weight))]
        for w in (self.weight, self.current_weight):
            if w is not None:
                # Squares of at most 1 / LEAST add up to finite numbers
                out += [w, np.minimum(w, 1 / math.sqrt(LEAST)) ** 2]
        known = self.known()
        if known is not None:
            out += [*known.T[[0, 1, -1]]]
        return np.array(out).T

    def usual(self) -> float:
        """The most common reward, the lowest of them if there are several."""
        values, counts = np.unique(self.reward, return_counts=True)
        return float(values[counts.argmax()])

    def weights(self, usual: float) -> FloatArray:
        """The sum of the weights, the sum of their squares in units of ``scale`` of the largest
        squared, and the largest, a row for the target and, with a current policy, one for it. Seven
        more rows then hold the same of how far the target's weight lies above the current policy's,
        how far below it, how far from it where the reward is not ``usual``, that times the distance
        of the reward from ``usual``, 1 where the reward is not ``usual``, its distance, and 1
        where such a reward is below 0."""
        rows = [self.weight]
        if self.current_weight is not None:
            apart = self.weight - self.current_weight
            rows += [self.current_weight, np.maximum(apart, 0), np.maximum(-apart, 0)]
            other = (self.reward != usual).astype(np.float64)
            # Distances too large for a float are refused by ``Clusters.of``
            with np.errstate(over="ignore", invalid="ignore"):
                away = np.abs(self.reward - usual)
                rows += [np.abs(apart) * other, np.abs(apart) * away, other, away]
            rows.append(other * (self.reward < 0))
        with np.errstate(over="ignore", invalid="ignore"):
            return np.array([[w.sum(), ((w / scale(w.max())) ** 2).sum(), w.max()] for w in rows])

    def copies(self) -> FloatArray:
        """What tells rewards that a join wrote several times (METHODS 14.1, D123), a row for the
        rounds that the target sends less often than the current policy, as often and more often,
        or without a current policy than the logging policy: the rounds with a reward, about how
        many of them are copies, by how many they lie more often than chance has it next to a round
        of the same cluster and segment that is alike in all but the reward, and the variance of
        that. All 0 for rewards of two values, as opens are."""
        out = np.zeros((3, 4))
        sizes, size = np.unique(self.reward, return_inverse=True)
        if len(sizes) < 3:
            return out
        order = np.argsort(self.cluster, kind="stable")
        near = np.diff(self.cluster[order]) == 0
        # The number of each round's kind, the rounds alike in all but the reward
        kind = np.zeros(len(order), dtype=np.int64)
        for field in fields(self):
            column = getattr(self, field.name)
            if column is None or field.name in ("cluster", "reward"):
                continue
            _, label = np.unique(column[order], return_inverse=True)
            if field.name == "segment":
                near &= np.diff(label) == 0
            _, kind = np.unique(kind * len(order) + label, return_inverse=True)
        size = size[order]
        alike = near & (np.diff(kind) == 0)
        same = alike & (np.diff(size) == 0)
        # The most common reward of each kind, or that of the log where a kind has none twice, with
        # copies counted once: costs in the reward give each template one of its own
        once = np.append(True, ~same)
        pairs, count = np.unique((kind * len(sizes) + size)[once], return_counts=True)
        best = np.lexsort((pairs, -count))
        kinds, first = np.unique(pairs[best] // len(sizes), return_index=True)
        usual = np.where(
            count[best][first] > 1,
            pairs[best][first] % len(sizes),
            np.bincount(size[once]).argmax(),
        )
        paid = size != usual[kind]

        def neighbors(pair: npt.NDArray[np.bool_], rounds: npt.NDArray[np.bool_]) -> FloatArray:
            """Per kind the neighbors of its ``rounds`` in the pairs that ``pair`` marks."""
            of = np.append(False, pair).astype(np.float64) + np.append(pair, False)
            return np.bincount(kind[rounds], of[rounds], len(kinds))

        # The share of the neighbors of the rounds without a reward that are alike. The logging
        # policy draws each action anew, so it holds for the rounds with a reward too
        all_, found = neighbors(near, ~paid), neighbors(alike, ~paid)
        share = np.divide(found, all_, out=np.zeros(len(kinds)), where=all_ > 0)
        chance = neighbors(near, paid) * share
        beyond = (neighbors(alike, paid) - chance) / 2
        copied = np.divide(beyond, 1 - share, out=np.zeros(len(kinds)), where=share < 1)
        exact = np.bincount(kind[1:][same & paid[1:]], minlength=len(kinds))
        copied = np.clip(copied, 0, exact)
        rounds = np.bincount(kind[paid], minlength=len(kinds))
        base = 1.0 if self.current_weight is None else self.current_weight
        side = np.zeros(len(kinds), dtype=np.int64)
        side[kind] = np.sign(self.weight - base)[order] + 1
        np.add.at(out, side, np.array([rounds, copied, beyond, chance * (1 - share) / 2]).T)
        return out

    def lowest(self) -> float:
        """The lowest propensity or, without propensities, one over the largest weight of either
        policy, which is no lower."""
        if self.propensity is not None:
            return float(self.propensity.min())
        policies = [w for w in (self.weight, self.current_weight) if w is not None]
        return 1 / max(1.0, float(np.max(policies)))

    def clusters(self) -> Clusters:
        """The rounds summed per cluster."""
        _, idx = np.unique(self.cluster, return_inverse=True)
        k = int(idx.max()) + 1
        known = self.known()
        least = known is not None
        segments = None
        if self.segment is not None:
            labels, of = np.unique(self.segment.astype(str), return_inverse=True)
            pairs, pair = np.unique(of * k + idx, return_inverse=True)
            parts = add(None, len(pairs), pair, self.mean_terms(), least)
            segments = split(labels.tolist(), pairs // k, parts.T)
        known = None if known is None else add(None, k, idx, known, least).T
        totals = add(None, k, idx, self.terms(), False).T
        usual = self.usual()
        paid = None if self.cost is None else float(self.cost.sum())
        return Clusters.of(
            totals,
            self.weights(usual),
            usual,
            self.lowest(),
            segments,
            known,
            paid,
            self.copies(),
        )

    def sums(self) -> FloatArray:
        """Per cluster [count, sum w r, sum w, sum q_target, sum w (r - q_logged)]."""
        return self.clusters().sums


def add(
    totals: FloatArray | None, k: int, cluster: IntArray, terms: FloatArray, least: bool
) -> FloatArray:
    """``totals`` of ``k`` clusters, a row to a term, with the ``terms`` of rounds in
    ``cluster`` added. Each cluster's total comes first in its new sum, so the totals equal the
    sums over all rounds in one pass to the last bit. With ``least`` the last term, a probability,
    keeps its smallest value in place of the sum."""
    grown = np.zeros((terms.shape[1], k))
    if least:
        grown[-1] = 1
    if totals is not None:
        grown[:, : totals.shape[1]] = totals
    # The clusters present and the place of each round's among them, as np.unique gives them
    seen = np.bincount(cluster, minlength=k) > 0
    present = np.flatnonzero(seen)
    keys = np.concatenate([np.arange(len(present)), (np.cumsum(seen) - 1)[cluster]])
    for j in range(len(grown) - least):
        weights = np.concatenate([grown[j, present], terms[:, j]])
        grown[j, present] = np.bincount(keys, weights=weights)
    if least:
        np.minimum.at(grown[-1], cluster, terms[:, -1])
    return grown


def split(labels: list[str], segment: IntArray, sums: FloatArray) -> dict[str, FloatArray]:
    """The rows of ``sums``, one for each cluster in a segment, by segment; ``segment`` is in
    ascending order and counts the ``labels``."""
    ends = np.cumsum(np.bincount(segment, minlength=len(labels)))
    return dict(zip(labels, np.split(sums, ends[:-1]), strict=True))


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
    ``differ`` the number of clusters in which the two policies' weights differ in some round.
    ``lowest`` is ``Logged.lowest`` and ``segments`` gives for each segment, in the order of the
    labels, a row to a cluster with the sums of ``Logged.mean_terms`` over its rounds there.
    ``known`` is ``Logged.known`` summed per cluster. ``propensity_target``, the last column of
    both, is the smallest of the cluster's rounds. ``apart`` holds the rows of ``Logged.weights`` on
    the distance of the two policies' weights and on the rewards, ``usual`` the most common reward
    and, for a log with costs, ``cost`` the last of ``Logged.terms`` and ``paid`` the sum of all
    costs. ``copies`` is ``Logged.copies``."""

    sums: FloatArray
    weight_sum: float
    square_sum: float
    max_weight: float
    current: Clusters | None = None
    differ: int = 0
    lowest: float = 1.0
    segments: dict[str, FloatArray] | None = None
    known: FloatArray | None = None
    apart: FloatArray | None = None
    usual: float = 0.0
    cost: FloatArray | None = None
    paid: float | None = None
    copies: FloatArray | None = None

    @classmethod
    def of(
        cls,
        totals: FloatArray,
        weights: FloatArray,
        usual: float,
        lowest: float,
        segments: dict[str, FloatArray] | None,
        known: FloatArray | None,
        paid: float | None,
        copies: FloatArray,
    ) -> Clusters:
        """From ``Logged.terms`` summed per cluster, ``Logged.weights`` for the reward ``usual``,
        ``Logged.lowest``, the sums per segment, ``Logged.known`` summed per cluster, the sum of
        the costs and ``Logged.copies``. A sum per cluster too large for the estimates to be finite
        numbers stops it with an error that names the column."""
        # A resample adds up at most len(totals) sums of a column; a quarter of the largest
        # float leaves room for the estimates, their differences and their intervals
        limit = sys.float_info.max / (4 * len(totals))
        names = (TERMS + CURRENT_TERMS)[: totals.shape[1]]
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

        if not np.isfinite(weights).all():
            raise ValueError(
                "reward: expected distances from the most common reward that add up to a finite "
                "number, times the weights too"
            )
        target = replace(
            policy(0),
            lowest=lowest,
            segments=segments,
            known=known,
            usual=usual,
            paid=paid,
            copies=copies,
        )
        if totals.shape[1] == 5:
            return target
        differ = int((totals[:, 10] > 0).sum())
        cost = totals[:, 11] if totals.shape[1] > 11 else None
        return replace(target, current=policy(1), differ=differ, apart=weights[2:], cost=cost)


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


def _effective_size(total: float, squares: float, largest: float) -> float:
    """``effective_size`` from a row of ``Logged.weights``."""
    return float((total / scale(largest)) ** 2 / squares) if squares > 0 else 0.0


def _apart(data: Clusters, current: Clusters) -> tuple[float, float]:
    """The effective number of rounds in which the two policies differ, and that of those whose
    reward is not the most common one (METHODS 14.1). With right propensities the target's weight
    lies above the current policy's by as much in all as below it. Where an action of one policy was
    hardly ever or never logged, one of the two sums lacks a part, so the lower one counts."""
    if data.apart is None:
        raise ValueError("apart: found None; build the Clusters again from the rounds")
    above, below, other = data.apart[:3]
    unit = float(scale(max(above[2], below[2])))
    squares = sum(float(x[1] * (scale(x[2]) / unit) ** 2) for x in (above, below))
    # At least what the rounds of a cluster give together, since they can depend on each other
    clusters = (data.sums[:, 2] - current.sums[:, 2]) / unit
    squares = max(squares, float((clusters**2).sum()))
    if squares == 0:
        return 0.0, 0.0
    total = float(above[0] + below[0])
    size = 2 * float(min(above[0], below[0])) / unit * (total / unit) / squares
    return size, size * float(other[0]) / total


def _equal_rewards(data: Clusters, current: Clusters) -> float:
    """How many equal rewards those of the rounds in which the two policies differ count as (METHODS
    14.1), infinity for rewards of a single size, as 0 and 1, which D112 counts. The largest rewards
    are those that a log is most likely still to lack, so the number is lowered once more by the
    share of the log's rewards that count."""
    assert data.apart is not None
    if _alike(data):
        return math.inf
    sizes, other, away = data.apart[3:6]
    share = _effective_size(*away) / float(other[0])
    unit = float(scale(sizes[2]))
    difference = _reward_apart(data, current)
    # At least what the rounds of a cluster give together, since they can depend on each other
    squares = max(float(sizes[1]), float(((difference / unit) ** 2).sum()))
    return float(sizes[0] / unit) ** 2 / squares * share


def _alike(data: Clusters) -> bool:
    """Whether the rewards other than the most common one all lie equally far from it, as 1 from 0,
    or there are none."""
    assert data.apart is not None
    other, away = data.apart[4:6]
    return _effective_size(*away) >= (1 - 1e-9) * float(other[0])


def _reward_apart(data: Clusters, current: Clusters) -> FloatArray:
    """Per cluster the sum of the distance of the two policies' weights times that of the reward,
    without its cost, from the most common one."""
    reward = data.sums[:, 1] - current.sums[:, 1]
    if data.cost is not None:
        reward = reward + data.cost
    out: FloatArray = reward - data.usual * (data.sums[:, 2] - current.sums[:, 2])
    return out


def _lacks(
    data: Clusters, current: Clusters, side: int
) -> tuple[str, dict[str, dict[str, float]]] | None:
    """Why the log gives no direction even if its probabilities are right, what to do and the count
    that is furthest from enough, and every count that falls short with the number needed, or None.
    ``side`` is 1 where every difference interval lies above 0, -1 where every one lies below 0,
    else 0."""
    size, rewarded = _apart(data, current)
    assert data.apart is not None
    above, below, other, _, count, _, lost = data.apart
    # A few rewards on large weights can count as more than there are; the text names no more
    named = min(rewarded, _effective_size(*other))
    # A log without the largest rewards understates the policy that fewer rounds show
    against = side * (_effective_size(*below) - _effective_size(*above)) < 0 and named > 0
    equal = _equal_rewards(data, current) if against else math.inf
    # Each count, the number needed and how many times as much log would reach it
    found = {}
    if size < FEW_EFFECTIVE:
        found["pushes"] = size, FEW_EFFECTIVE, FEW_EFFECTIVE / max(size, 1e-9)
    if rewarded < FEW_REWARDED:
        found["rewards"] = named, FEW_REWARDED, FEW_REWARDED / max(named, 1e-9)
    large = equal < FEW_REWARDED
    if large:
        found["rewards_by_size"] = equal, FEW_REWARDED, FEW_REWARDED / equal
    if not found:
        return None
    lacks = {name: {"count": x, "needed": needed} for name, (x, needed, _) in found.items()}
    leans = {1: "target_better", -1: "target_worse", 0: "neither side"}[side]
    # Rewards below 0 that are most of the rewards hide the others, as costs taken off them do. With
    # a column ``cost`` the note on it says what to do
    hidden = large and not data.paid and bool(lost[0] > count[0] / 2)
    rounds = float(data.sums[:, 0].sum())
    if hidden and data.usual < 0 and rounds - count[0] >= rounds / 20:
        return (
            f"no verdict yet; it leans to {leans}. Take the cost of the pushes out of reward and "
            f"put it into cost. Now most pushes have a reward below 0, {data.usual:g} most often, "
            "which hides how few purchases there are"
        ), lacks
    worst = max(found, key=lambda name: found[name][2])
    x, needed, times = found[worst]
    now = {
        "pushes": "it holds about {} pushes in which the two policies differ, where {} are needed",
        "rewards": f"it holds about {{}} rewards other than {data.usual:g} where the two policies "
        "differ, and {} are needed",
        "rewards_by_size": "its rewards count by size as about {} equal ones, where {} are needed",
    }[worst].format(f"{min(x, needed - 1):.0f}", needed)
    return (
        f"too little log for a verdict; it leans to {leans}. "
        f"{_step(times, size < FEW_EFFECTIVE, large, _alike(data))}. Now {now}"
        f"{_least_shown(data) if worst == 'pushes' else ''}"
        + ". If reward holds the cost of the pushes, take it out and put it into cost"
        * hidden
    ), lacks


def _step(times: float, pushes: bool, large: bool, alike: bool) -> str:
    """What to do about a log that lacks something for a direction and would have to be ``times`` as
    long, ``SPARE`` left out, with too few ``pushes`` or not. The number is no finer than a few
    rewards tell. Where a few ``large`` rewards stop the direction it is only the least: their count
    by size grows slowly, and often the difference shrinks as the log grows (D118). Other rewards
    that are not ``alike`` can come to that in the longer log (D122)."""
    times *= SPARE
    said = f"{times:.1f}" if times < 3 else f"{round(times, -1 if times >= 20 else 0):.0f}"
    said = "more than 100" if times > 100 else f"{'at least' if large else 'about'} {said}"
    more = "" if alike else "; with rewards of different sizes it can take far more"
    if large:
        more = ", and often far more"
    if pushes:
        return (
            f"Send the templates in which the policies differ more often, or log {said} times as "
            f"much{more}"
        )
    if large:
        return f"It takes {said} times as much log{more}"
    return f"{said[0].upper()}{said[1:]} times as much log would hold enough{more}"


def _least_shown(data: Clusters) -> str:
    """A sentence on the policy and the segment where a round logged stands for the most rounds, ""
    without a segment in which the two policies' weights differ."""
    shown = []
    for name, x in (data.segments or {}).items():
        if (x[:, 1] == x[:, 3]).all():
            continue
        rounds, *sums = x[:, :5].sum(axis=0).tolist()
        for policy, weight, squares in (("target", *sums[:2]), ("current", *sums[2:])):
            size = weight * (weight / squares) if squares > 0 else 0.0
            said = f"the {policy} policy in segment {name}, by about {size:,.0f} of {rounds:,.0f}"
            shown.append((rounds**2 / max(size, 1.0), said))
    return f". Least shown is {max(shown)[1]} pushes" if shown else ""


def _norm(x: FloatArray) -> float:
    """The square root of the sum of the squares of ``x``, which neither overflow nor vanish."""
    unit = float(scale(np.abs(x).max()))
    return unit * math.sqrt(((x / unit) ** 2).sum())


def _design_effect(data: Clusters) -> float:
    """How many times the variance of independent rounds the weights summed per cluster have, at
    least 1: about the rounds per cluster when an action is drawn once per cluster and kept. With
    ``known`` the weights are measured from 1 in standard deviations."""
    if data.known is not None:
        distance, squares = data.known[:, 2], float(data.known[:, 3].sum())
        return max(1.0, float((distance**2).sum()) / squares) if squares > 0 else 1.0
    own, distance = _squares(data)
    # 0 for weights that are all equal, or just below it by rounding
    return max(1.0, float((distance**2).sum()) / own) if own > 0 else 1.0


def _squares(data: Clusters) -> tuple[float, FloatArray]:
    """In units of ``scale`` of the largest weight the sum of the squared distances of the rounds'
    weights from their mean, and per cluster the sum of the distances."""
    rounds, weight = data.sums[:, 0], data.sums[:, 2]
    unit, mean = float(scale(data.max_weight)), data.weight_sum / rounds.sum()
    own = data.square_sum - rounds.sum() * (mean / unit) ** 2
    return own, (weight - mean * rounds) / unit


def _correlation(data: Clusters) -> float:
    """The correlation of the weights of two rounds of a cluster, by analysis of variance: 0 for
    independent rounds and 1 when an action is drawn once per cluster and kept. Weights that are all
    equal but for rounding, or one round per cluster, do not show it and give 1."""
    rounds, (own, distance) = data.sums[:, 0], _squares(data)
    chance = (len(rounds) - 1) / max(rounds.sum() - 1, 1)
    if own <= 1e-9 * data.square_sum or chance >= 1:
        return 1.0
    between = float((distance**2 / rounds).sum()) / own
    return float(np.clip((between - chance) / (1 - chance), 0, 1))


def _mean_and_distance(
    rounds: FloatArray,
    weight: FloatArray,
    squares: float,
    lowest: float,
    effect: float,
    correlation: float,
    variance: float | None,
) -> tuple[float, float | None]:
    """The mean weight of a group from its rounds and weights summed per cluster, and the distance
    from 1 beyond which it warns, ``ERRORS`` standard errors or ``ROUNDING``, None with fewer than
    ``FEW_CLUSTERS``. The error (METHODS 14.1) is that of the sums per cluster, and at least that
    of independent rounds at the propensity ``lowest`` times the design effect ``effect``, since an
    action hardly ever or never logged leaves the sums of almost all clusters equal. Such an action
    can only make the mean too low, so above 1 a second bound takes over where it is lower: the
    variance that the weights themselves show, by the sum of their ``squares`` and the
    ``correlation`` of the rounds of a cluster (D110). ``variance``, the sum of the variances that
    ``propensity_target`` gives the rounds, takes the place of both, and the sums per cluster are
    then measured from 1."""
    n = float(rounds.sum())
    mean = float(weight.sum()) / n
    if len(rounds) < FEW_CLUSTERS:
        return mean, None
    center, floor = mean, effect * n * (1 / max(lowest, LEAST) - 1)
    if variance is not None:
        center, floor = 1.0, effect * variance
    elif mean > 1:
        together = 1 + correlation * (float((rounds**2).sum()) / n - 1)
        floor = min(floor, together * n * (max(squares / (mean * n), mean) - 1))
    error = max(_norm(weight - center * rounds), math.sqrt(floor)) / n
    return mean, max(ERRORS * error, ROUNDING)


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


def evaluate(logged: Logged | Clusters, samples: int = SAMPLES, seed: int = 0) -> dict[str, object]:
    """Every estimator with its 95% percentile interval, IPS and SNIPS alone without an outcome
    model, the number of clusters resampled, the effective sample size, the largest weight and
    the mean weight with its 95% percentile interval, from the rounds or their sums per cluster.
    With a current policy in ``logged``, each estimator also gives its value for that policy
    and the difference target minus current, with a 95% percentile interval over the same
    resamples, and the output gives that policy's effective sample size, largest weight and mean
    weight and a ``verdict``: "unreadable" when the output carries a warning, as it does when the
    intervals of IPS, SNIPS and DR do not all overlap for either policy or its mean weight lies away
    from 1 on the log or in a segment, else "target_better" when the difference intervals of IPS,
    SNIPS and, with an outcome model, DR all lie above 0, "target_worse" when they all lie below 0,
    and "cannot_tell" otherwise; two of them on opposite sides of 0 carry a warning. Where too few
    rounds tell the two policies apart, or too few of those have another reward than the most common
    one, it is "cannot_tell" too, in place of that warning. So is a direction against the policy
    that fewer rounds show where a few large rewards can turn it. A ``reason`` beside "cannot_tell"
    says to which side it leans, what to do and why, and ``lacks`` gives each count that falls short
    with the number needed. A ``note`` names a mean weight
    below 1 that brings no warning and that chance does not explain, and a cost that ``reward`` most
    likely holds already; no verdict reads it.
    ``inconclusive``, which also compares DM for the target, does not decide it. With ``segment`` in
    ``logged`` the output gives the rounds, the clusters and the mean weights of each segment.
    Beside each mean weight stands ``warns_beyond``, the distance from 1 beyond which it warns, None
    with fewer than ``FEW_CLUSTERS`` clusters; at 1 or more not even an action that was never logged
    warns. With ``propensity_target`` a round in which the logging policy could not pick the
    target's action adds a warning too, and so do too few clusters that logged it. Rounds with a
    reward that are copies of the round before them, as a join makes them, add one too. ``samples``
    below ``MIN_SAMPLES`` or ``seed`` below 0 stops it with an error."""
    if samples < MIN_SAMPLES:
        raise ValueError(f"samples: expected at least {MIN_SAMPLES}, found {samples}")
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
    weights differ from the target's in some round, intervals of IPS, SNIPS and DR that do not all
    overlap for either policy, an empty one left out, difference intervals of theirs on opposite
    sides of 0, a mean weight of either policy more than ``ERRORS`` standard errors from 1 on the
    log or in a segment, or resamples without SNIPS add a one-line ``warning``. ``boot`` or
    ``current`` with another number of columns than ``bootstrap`` gives, one per estimator and the
    mean weight, stops it with an error that names it."""
    for name, draws in (("boot", boot), ("current", current)):
        if draws is not None and draws.shape[1] != len(ESTIMATORS) + 1:
            raise ValueError(
                f"{name}: expected {len(ESTIMATORS) + 1} columns as bootstrap gives them, the "
                f"estimators and the mean weight, found {draws.shape[1]}"
            )
    return _summarize(logged.clusters(), boot, current)


def _summarize(data: Clusters, boot: FloatArray, current: FloatArray | None) -> dict[str, object]:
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
    draws = boot if current is None else np.hstack([boot, current])
    undefined = int(np.isnan(draws).any(axis=1).sum())
    shown = np.array([name != "SNIPS" or not undefined for name in names])
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    estimates: dict[str, dict[str, object]] = {
        name: {"value": est[name], **_interval(lo, hi, keep)}
        for name, lo, hi, keep in zip(names, low, high, shown, strict=True)
    }
    clusters = len(data.sums)
    size = _effective_size(data.weight_sum, data.square_sum, data.max_weight)
    out: dict[str, object] = {} if data.paid is None else {"cost_per_push": data.paid / rounds}
    out |= {
        # SPEC Section 5: estimators whose intervals do not overlap make the estimate inconclusive.
        # The verdict does not read it (D103)
        "inconclusive": bool(low[shown].max() > high[shown].min()),
        "estimates": estimates,
        "effective_size": size,
        "rounds": rounds,
        "clusters": clusters,
        "max_weight": float(data.max_weight),
        "mean_weight": _mean_weight(data, data.lowest, means[0]),
    }
    # The estimators that weight the rounds, as the warnings name them. DM is left out: its interval
    # holds the outcome model fixed, so it narrows beside the truth as the logs grow (METHODS 14.1,
    # D103)
    weighted = _listed([name for name in names if name != "DM"])
    weigh = [i for i, name in enumerate(names) if name != "DM" and shown[i]]
    warnings: list[str] = []
    notes: list[str] = []
    verdict = reason = None
    lacks: dict[str, dict[str, float]] = {}
    if clusters < FEW_CLUSTERS:
        warnings.append(
            f"{clusters} clusters: intervals over fewer than {FEW_CLUSTERS} clusters "
            "can be too narrow. Log more users, since more pushes to the same ones hardly help"
        )
    if size < FEW_EFFECTIVE:
        warnings.append(
            f"effective sample size {size:.4g}: below {FEW_EFFECTIVE}, a few rounds with large "
            f"weights decide {weighted}"
        )
    if data.current is not None and current is not None:
        now = data.current
        current_size = _effective_size(now.weight_sum, now.square_sum, now.max_weight)
        out["current_effective_size"] = current_size
        out["current_max_weight"] = float(data.current.max_weight)
        out["current_mean_weight"] = _mean_weight(data.current, data.lowest, means[1])
        if current_size < FEW_EFFECTIVE:
            warnings.append(
                f"effective sample size of the current policy {current_size:.4g}: below "
                f"{FEW_EFFECTIVE}, a few rounds with large weights decide its {weighted} and the "
                "differences"
            )
        if data.differ < FEW_CLUSTERS:
            warnings.append(
                f"{data.differ} clusters with different weights: difference intervals over "
                f"fewer than {FEW_CLUSTERS} such clusters can be too narrow. Log more users, or "
                "compare policies that differ for more of them"
            )
        values = _point(data.current.sums)
        d_low, d_high = np.percentile(boot - current, [2.5, 97.5], axis=0)
        for name, lo, hi, keep in zip(names, d_low, d_high, shown, strict=True):
            estimates[name]["current"] = values[name]
            estimates[name]["difference"] = {
                "value": est[name] - values[name],
                **_interval(lo, hi, keep),
            }
        # A factor on a policy's weights moves IPS by a share of that policy's whole value and SNIPS
        # not at all, so the verdict needs both (METHODS 14.1, D109)
        above, below = (
            [names[i] for i in weigh if beyond[i]] for beyond in (d_low > 0, d_high < 0)
        )
        # Where too few pushes tell the policies apart, intervals beyond 0 give no direction and
        # opposite ones do not point to the probabilities (D111, D112)
        side = int(len(above) == len(weigh)) - int(len(below) == len(weigh))
        verdict, stopped = "cannot_tell", _lacks(data, data.current, side)
        reason, lacks = stopped or (None, {})
        if reason is None and side:
            verdict = "target_better" if side > 0 else "target_worse"
        elif reason is None and above and below:
            warnings.append(
                f"the difference intervals lie on opposite sides of 0, {_listed(above)} above and "
                f"{_listed(below)} below. Either a policy's probabilities are too high or too low, "
                "or its templates were hardly ever sent somewhere: check propensity, target_prob "
                "and current_prob, then the mean weights of the segments"
            )
        elif reason is None:
            wide = max(weigh, key=lambda i: float(d_high[i] - d_low[i]))
            reason = (
                "no verdict; the difference can lie on either side of 0. Its widest interval, that "
                f"of {names[wide]}, goes from {d_low[wide]:.3g} to {d_high[wide]:.3g}. Four times "
                "as many users would halve it"
            )
    segments = _segments(data)
    if segments:
        out["segments"] = segments
    told, already = _known_warnings(data)
    warnings += told
    # Intervals of the estimators that weight the rounds that do not all overlap, for either policy,
    # point to its weights (D103)
    for policy, sums, resamples in (("target", data, boot), ("current", data.current, current)):
        if sums is None or resamples is None:
            continue
        lows, highs = np.percentile(resamples[:, weigh], [2.5, 97.5], axis=0)
        if lows.max() > highs.min():
            warnings.append(
                f"the intervals of {_listed([names[i] for i in weigh])} for the {policy} policy do "
                f"not all overlap: its mean weight is {sums.weight_sum / rounds:.4g}, and it is "
                f"about 1 when propensity and {policy}_prob are right and the logging policy could "
                f"pick every action of the {policy} policy"
            )
    for policy, prefix in (("target", ""), ("current", "current_")):
        whole: Any = out.get(f"{prefix}mean_weight")
        if whole is None:
            continue
        groups = [("on the whole log", rounds, clusters, whole["value"], whole["warns_beyond"])]
        keys = ("rounds", "clusters", f"{prefix}mean_weight", f"{prefix}warns_beyond")
        groups += [(f"in segment {name}", *(x[k] for k in keys)) for name, x in segments.items()]
        off = [
            f"{mean:.4g} {where} ({pushes:,} pushes, {users:,} users)"
            for where, pushes, users, mean, beyond in groups
            if beyond is not None
            and abs(mean - 1) > beyond
            and not (policy == "target" and where in already)
        ]
        if off:
            warnings.append(
                f"the mean weight of the {policy} policy should be about 1 and is {_listed(off)}. "
                f"Look up the probability the sender used there for propensity, and check "
                f"{policy}_prob"
            )
        elif policy == "current" or data.known is None:
            notes += _left_out(data, policy)
    if data.paid and data.usual < 0:
        notes.append(
            f"the most common reward is {data.usual:g}, so reward was most likely already less the "
            "cost, which is now taken off twice: add the cost back to reward"
        )
    warnings += _copied(data)
    if undefined:
        which = "" if current is None else " of the target or the current policy"
        warnings.append(
            f"SNIPS has no value in {undefined} of {len(boot)} resamples, in which the weights"
            f"{which} sum to 0, so its intervals are empty"
        )
    if warnings:
        out["warning"] = "; ".join(warnings)
    if verdict is not None:
        why: dict[str, object] = {} if reason is None or warnings else {"reason": reason}
        why |= {"lacks": lacks} if lacks and not warnings else {}
        why |= {"note": "; ".join(notes)} if notes else {}
        out = {"verdict": "unreadable" if warnings else verdict, **why, **out}
    elif notes:
        out["note"] = "; ".join(notes)
    return out


def _copied(data: Clusters) -> list[str]:
    """A warning on rewards that a join wrote several times. Only those of rounds that one policy
    sends more often move the difference, so either side can bring it (D123)."""
    if data.copies is None:
        return []
    rounds, copied, beyond, variance = data.copies.T
    many = (copied >= COPIES) & (copied > COPIED * rounds) & (beyond > BEYOND * np.sqrt(variance))
    if not many.any():
        return []
    return [
        f"about {copied.sum():,.0f} of the {rounds.sum():,.0f} rounds with a reward are copies of "
        "the round before them, as after a join with a table of order lines, so their rewards "
        "count several times. Write one row per push, with the order's total once. If they are no "
        "copies, sort the file by time, add segment and run again"
    ]


def _left_out(data: Clusters, policy: str) -> list[str]:
    """A note on a mean weight below 1 that brings no warning and that chance does not explain, on
    the log or in a segment (METHODS 14.1). There is none where chance can have left out the rounds
    of a rare action."""
    i = int(policy == "current")
    own = data.current if i else data
    assert own is not None
    groups = [("on the whole log", own.sums[:, 0], own.sums[:, 2])]
    groups += [
        (f"in segment {k}", x[:, 0], x[:, 2 * i + 1]) for k, x in (data.segments or {}).items()
    ]
    effect, correlation, off = _design_effect(own), _correlation(own), []
    for where, rounds, weight in groups:
        n = float(rounds.sum())
        short = 1 - float(weight.sum()) / n
        # How many rounds of the rarest action are missing at least, counted as independent ones
        together = max(effect, 1 + correlation * (float((rounds**2).sum()) / n - 1))
        missing = short * n * data.lowest / together
        if (
            len(rounds) >= FEW_CLUSTERS
            and short > max(ERRORS * _norm(weight - rounds) / n, ROUNDING)
            and missing > math.log(len(groups) / RARELY)
        ):
            off.append((short, f"{1 - short:.4g} {where}"))
    if not off:
        return []
    return [
        f"the mean weight of the {policy} policy is {_listed([said for _, said in off])}, and "
        "chance does not explain what it lacks to 1. Either a template that this policy sends is "
        f"hardly ever in the log, or {policy}_prob is too low or propensity too high. To tell, add "
        f"up {policy}_prob / propensity over the pushes of each template, divide by the number of "
        "all pushes, and put it beside the share of pushes that the policy gives the template, "
        "shares that add up to 1. If one template falls far short, the log lacks it; if all fall "
        f"short by the same factor, about {1 - off[0][0]:.2g}, check {policy}_prob against the "
        "rule of that policy and propensity against what the sender recorded, since this sum "
        "cannot tell which of the two is off"
    ]


def _segments(data: Clusters) -> dict[str, dict[str, Any]]:
    """What the output gives for each segment: its rounds and clusters and, for the target and the
    current policy, the mean weight and the distance from 1 beyond which it warns."""
    policies = (("", data), ("current_", data.current))
    effects = [
        (prefix, _design_effect(p), _correlation(p)) for prefix, p in policies if p is not None
    ]
    out: dict[str, dict[str, Any]] = {}
    for name, x in (data.segments or {}).items():
        out[name] = {"rounds": int(x[:, 0].sum()), "clusters": len(x)}
        for i, (prefix, effect, correlation) in enumerate(effects):
            variance = float(x[:, -3].sum()) if i == 0 and data.known is not None else None
            weight, squares = x[:, 2 * i + 1], float(x[:, 2 * i + 2].sum())
            mean, distance = _mean_and_distance(
                x[:, 0], weight, squares, data.lowest, effect, correlation, variance
            )
            out[name] |= {f"{prefix}mean_weight": mean, f"{prefix}warns_beyond": distance}
    return out


def _known_warnings(data: Clusters) -> tuple[list[str], set[str]]:
    """The warnings that ``propensity_target`` gives, and the groups they name, whose mean weight
    then brings none."""
    if data.known is None:
        return [], set()
    # Per cluster its rounds, the sum of their weights, the rounds in which the sender could not
    # pick the target's action and the smallest probability of that action
    groups = {"on the whole log": np.column_stack([data.sums[:, [0, 2]], data.known[:, [1, -1]]])}
    for name, x in (data.segments or {}).items():
        groups[f"in segment {name}"] = x[:, [0, 1, -2, -1]]
    few, none = {}, {}
    for where, x in groups.items():
        # The clusters that logged the target's action and the least number expected: a cluster logs
        # it with at least the probability of its first round, which the smallest does not exceed
        got, expected = int((x[:, 1] > 0).sum()), float(x[:, 3].sum())
        if got < expected:
            # So few have at most this probability, in logarithms (METHODS 14.1)
            bound = got - expected + (got * math.log(expected / got) if got else 0)
            if bound < math.log(RARELY / len(groups)):
                few[where] = f"{got:,} of {len(x):,} {where} (at least {expected:,.0f} expected)"
        if x[:, 2].any():
            none[where] = f"{100 * x[:, 2].sum() / x[:, 0].sum():.3g}% {where}"
    warnings = []
    if few:
        warnings.append(
            "too few users got the target's action if propensity_target is right: "
            f"{_listed(list(few.values()))}. Look for a frequency cap, a holdout group, dropped "
            "rows or the probabilities of an older model"
        )
    if none:
        warnings.append(
            "the sender could not pick the target's action in some rounds, where propensity_target "
            f"is 0: {_listed(list(none.values()))}. Let the target pick something there that the "
            "sender could pick, or leave those rounds out for both policies, and the answer is "
            "then about the others. If a small probability was rounded to 0, write it in full"
        )
    return warnings, {*few, *none}


def _listed(names: list[str]) -> str:
    """``names`` as "A, B and C"."""
    return " and ".join([", ".join(names[:-1])] * (len(names) > 1) + names[-1:])


def _mean_weight(policy: Clusters, lowest: float, draws: FloatArray) -> dict[str, float | None]:
    """The mean weight of a policy on the whole log with its 95% percentile interval over the mean
    weights ``draws`` of the resamples, and the distance from 1 beyond which it warns."""
    low, high = np.percentile(draws, [2.5, 97.5])
    sums, unit = policy.sums, float(scale(policy.max_weight))
    variance = None if policy.known is None else float(policy.known[:, 0].sum())
    _, distance = _mean_and_distance(
        sums[:, 0],
        sums[:, 2],
        policy.square_sum * unit * unit,
        lowest,
        _design_effect(policy),
        _correlation(policy),
        variance,
    )
    value = float(from_sums(sums.sum(axis=0))[-1])
    return {
        "value": value,
        "ci_low": float(low),
        "ci_high": float(high),
        "warns_beyond": distance,
    }


def _interval(low: float, high: float, keep: bool) -> dict[str, float | None]:
    """``ci_low`` and ``ci_high``, both None unless ``keep``."""
    if not keep:
        return {"ci_low": None, "ci_high": None}
    return {"ci_low": float(low), "ci_high": float(high)}
