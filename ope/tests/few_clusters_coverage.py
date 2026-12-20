"""The runs of D101: how often the 95% intervals cover the truth with few clusters and a strong
user effect, and the ``FEW_CLUSTERS`` that D101's rule picks.

``python ope/tests/few_clusters_coverage.py`` runs setups A, B and C, with 60, 100 and 150 users
of 3 rounds each in the world of ``example_logs``: each user is active with probability 0.5 and
has an effect drawn from a normal distribution with standard deviation 1.5, added to the logit
of the visit rate ``VISIT[active, action]``; the logging policy picks no notification, A or B
with probability 1/3 each; the target sends B to active users and A to the others, the current
policy A to everyone; q is the example's outcome model. The true values average the visit rate
over the user effect by Gauss-Hermite quadrature with 80 points. Data set r of setup s draws its
logs with ``default_rng([101, s, r])`` and its 1,000 resamples with seed r, and is evaluated for
the target alone and with the current policy, with ``FEW_CLUSTERS`` set to each of
``THRESHOLDS`` in turn; the intervals do not depend on it, only the warnings do.

Per setup and threshold it prints the coverage of the target's value by the intervals of IPS,
SNIPS and DR over the data sets whose output for the target alone carries no warning, and of the
difference by the difference intervals of IPS and DR over those whose output with the current
policy carries none; then, for each threshold, whether it meets D101's criterion: every such
coverage counted over at least ``COUNTED`` data sets is at least ``LEAST``. It also prints, not
read by the rule, the coverages over all data sets and the target's over the data sets whose
output with the current policy carries no warning.
"""

from typing import Any

import numpy as np

import example_logs
from push_lab_ope import estimators as est

SETUPS = {"A": 60, "B": 100, "C": 150}
ROUNDS = 3
EFFECT = 1.5
DATA_SETS = 1_000
SAMPLES = 1_000
THRESHOLDS = (50, 75, 100, 150)
TARGET = ("IPS", "SNIPS", "DR")
DIFFERENCE = ("IPS", "DR")
LEAST = 0.93
COUNTED = 100


def _logit(p: est.FloatArray) -> est.FloatArray:
    out: est.FloatArray = np.log(p / (1 - p))
    return out


def _expit(x: est.FloatArray) -> est.FloatArray:
    out: est.FloatArray = 1 / (1 + np.exp(-x))
    return out


def truths() -> tuple[float, float]:
    """The true values of the target and the current policy."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    weights = weights / weights.sum()

    def rate(visit: float) -> float:
        return float(_expit(_logit(np.full(len(nodes), visit)) + EFFECT * nodes) @ weights)

    visit, share = example_logs.VISIT, example_logs.ACTIVE
    inactive = (1 - share) * rate(visit[0, 1])
    return share * rate(visit[1, 2]) + inactive, share * rate(visit[1, 1]) + inactive


def draw(users: int, rng: np.random.Generator) -> est.Logged:
    """One data set of ``users`` users, with the current policy."""
    active = (rng.random(users) < example_logs.ACTIVE).astype(np.int64)
    effect = rng.normal(0.0, EFFECT, users)
    user = np.repeat(np.arange(users), ROUNDS)
    a = rng.integers(0, 3, len(user))
    visit = _expit(_logit(example_logs.VISIT[active[user], a]) + effect[user])
    reward = (rng.random(len(user)) < visit).astype(np.float64)
    target = np.where(active[user] == 1, 2, 1)
    q = example_logs.outcome_model(active, user, a, reward)
    rows = np.arange(len(user))
    return est.Logged(
        reward,
        (a == target) * 3.0,
        q[rows, a],
        q[rows, target],
        user,
        current_weight=(a == 1) * 3.0,
        q_current=q[:, 1],
    )


def _covers(interval: dict[str, Any], truth: float) -> float:
    """1 or 0 as the interval contains ``truth``, NaN when it is empty."""
    if interval["ci_low"] is None:
        return np.nan
    return float(interval["ci_low"] <= truth <= interval["ci_high"])


def record(logged: est.Logged, seed: int, truth: float, difference: float) -> est.FloatArray:
    """One data set: whether the target's intervals cover ``truth`` for the target alone and
    with the current policy, whether the difference intervals cover ``difference``, then per
    threshold whether the output for the target alone and that with the current policy warn."""
    alone = est.Logged(
        logged.reward, logged.weight, logged.q_logged, logged.q_target, logged.cluster
    )
    data = {"alone": alone.clusters(), "paired": logged.clusters()}
    default, row = est.FEW_CLUSTERS, []
    for i, threshold in enumerate(THRESHOLDS):
        est.FEW_CLUSTERS = threshold
        out: dict[str, Any] = {name: est.evaluate(d, SAMPLES, seed) for name, d in data.items()}
        if i == 0:
            for name in ("alone", "paired"):
                row += [_covers(out[name]["estimates"][e], truth) for e in TARGET]
            row += [
                _covers(out["paired"]["estimates"][e]["difference"], difference) for e in DIFFERENCE
            ]
        row += [float("warning" in out["alone"]), float("warning" in out["paired"])]
    est.FEW_CLUSTERS = default
    return np.array(row)


# Columns of ``record``: the target's coverage alone and paired, the differences', then warnings
ALONE, PAIRED = slice(0, 3), slice(3, 6)
DIFFERENCES = slice(6, 8)


def _rates(hits: est.FloatArray, names: tuple[str, ...]) -> tuple[str, list[float]]:
    """The coverage of each column of ``hits``, over its rows, as text and as numbers."""
    rates = [float(np.nanmean(column)) if len(column) else np.nan for column in hits.T]
    text = " ".join(f"{name} {rate:.3f}" for name, rate in zip(names, rates, strict=True))
    return f"{len(hits)} data sets: {text}", rates


def main() -> None:
    truth, current = truths()
    difference = truth - current
    print(f"true values: target {truth:.4f}, current {current:.4f}, difference {difference:.4f}")
    failed: dict[int, list[str]] = {threshold: [] for threshold in THRESHOLDS}
    for s, (setup, users) in enumerate(SETUPS.items()):
        runs = np.stack(
            [
                record(draw(users, np.random.default_rng([101, s, r])), r, truth, difference)
                for r in range(DATA_SETS)
            ]
        )
        print(f"setup {setup}: {users} users x {ROUNDS} rounds, user effect sd {EFFECT}")
        print(f"  all, target alone: {_rates(runs[:, ALONE], TARGET)[0]}")
        print(f"  all, difference: {_rates(runs[:, DIFFERENCES], DIFFERENCE)[0]}")
        for i, threshold in enumerate(THRESHOLDS):
            quiet_alone = runs[:, 8 + 2 * i] == 0
            quiet_paired = runs[:, 9 + 2 * i] == 0
            print(f"  FEW_CLUSTERS {threshold}:")
            for label, hits, names in (
                ("target alone without a warning", runs[quiet_alone, ALONE], TARGET),
                ("difference without a warning", runs[quiet_paired, DIFFERENCES], DIFFERENCE),
            ):
                text, rates = _rates(hits, names)
                print(f"    {label}: {text}")
                if len(hits) >= COUNTED:
                    failed[threshold] += [
                        f"{setup} {label} {name} {rate:.3f}"
                        for name, rate in zip(names, rates, strict=True)
                        if rate < LEAST
                    ]
            text = _rates(runs[quiet_paired, PAIRED], TARGET)[0]
            print(f"    not read: target with the current policy, without a warning: {text}")
    for threshold, below in failed.items():
        met = "met" if not below else "not met: " + "; ".join(below)
        print(f"FEW_CLUSTERS {threshold}: criterion {met}")


if __name__ == "__main__":
    main()
