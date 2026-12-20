"""The runs of D100: how often the interval of a policy's mean weight excludes 1.

``python ope/tests/mean_weight_rates.py rates`` counts, at the levels 95%, 99% and 99.9%, the
runs of 1,000 on correctly specified logs in which the interval of the target's or the current
policy's mean weight excludes 1, in two setups. A: the example's world, 200 users with 5 rounds,
no notification, A and B logged with probability 1/3 each, each user active with probability
0.5; the target sends B to active users and A to the others, the current policy A to everyone.
B: 20 templates logged with probability 1/20 each, 30 users with 5 rounds; the target sends each
user one template drawn for that user, the current policy template 0 to everyone. Run r of setup
s draws its logs with ``default_rng([20261220, s, r])`` and its 1,000 resamples with seed r.

``python ope/tests/mean_weight_rates.py probe`` runs the 200 logs of the probe: the example's
world with 2,000 users, its rewards and its outcome model, no notification, A and B drawn with
probability 0.4, 0.3 and 0.3, the target as in A and a current policy that sends no
notification. Run s draws its logs with ``default_rng(s)`` and 500 resamples with seed s. It
prints the verdicts with the propensities right and written as 1/3, and with the latter the
range of each policy's mean weight, the runs in which each policy's 95% interval excludes 1 and,
as ``rates`` counts them, the runs in which either policy's interval excludes 1 at each level.

The IPS of a reward of 1 in every round is the mean weight, and the resamples depend only on the
clusters, the number of resamples and the seed, so ``bootstrap`` of such rounds gives the mean
weight of each resample that ``evaluate`` draws for the same rounds.
"""

import sys
from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np

import example_logs
from push_lab_ope import estimators as est

LEVELS = (95.0, 99.0, 99.9)
Draw = Callable[[np.random.Generator], tuple[est.IntArray, list[est.FloatArray]]]


def example_world(rng: np.random.Generator) -> tuple[est.IntArray, list[est.FloatArray]]:
    """Setup A: the users of each round and the weights of the target and the current policy."""
    active = rng.random(200) < 0.5
    user = np.repeat(np.arange(200), 5)
    a = rng.integers(0, 3, len(user))
    target = np.where(active[user], 2, 1)
    return user, [(a == target) * 3.0, (a == 1) * 3.0]


def sparse_world(rng: np.random.Generator) -> tuple[est.IntArray, list[est.FloatArray]]:
    """Setup B, as ``example_world``."""
    chosen = rng.integers(0, 20, 30)
    user = np.repeat(np.arange(30), 5)
    a = rng.integers(0, 20, len(user))
    return user, [(a == chosen[user]) * 20.0, (a == 0) * 20.0]


# The logging policy's probabilities in the probe, and the propensities as two files give them
DRAWN = np.array([0.4, 0.3, 0.3])
WRITTEN = ("right", "written as 1/3")


def nominal_logs(seed: int) -> dict[str, est.Logged]:
    """Run ``seed`` of the probe, with the propensities of each of ``WRITTEN``."""
    rng = np.random.default_rng(seed)
    active = (rng.random(2_000) < 0.5).astype(np.int64)
    user = np.repeat(np.arange(2_000), 5)
    a = rng.choice(3, len(user), p=DRAWN)
    reward = (rng.random(len(user)) < example_logs.VISIT[active[user], a]).astype(np.float64)
    target = np.where(active[user] == 1, 2, 1)
    q = example_logs.outcome_model(active, user, a, reward)
    rows = np.arange(len(user))
    return {
        name: est.Logged(
            reward,
            (a == target) / p,
            q[rows, a],
            q[rows, target],
            user,
            current_weight=(a == 0) / p,
            q_current=q[rows, 0],
        )
        for name, p in zip(WRITTEN, (DRAWN[a], np.full(len(user), 1 / 3)), strict=True)
    }


def excluded(
    user: est.IntArray, weights: list[est.FloatArray], samples: int, seed: int
) -> list[bool]:
    """Per level, whether the interval of either policy's mean weight excludes 1."""
    ips = est.ESTIMATORS.index("IPS")
    ones = np.ones(len(user))
    out = np.zeros(len(LEVELS), dtype=bool)
    for w in weights:
        draws = est.bootstrap(est.Logged(ones, w, None, None, user), samples, seed)[:, ips]
        for i, level in enumerate(LEVELS):
            low, high = np.percentile(draws, [(100 - level) / 2, (100 + level) / 2])
            out[i] |= low > 1 or high < 1
    return out.tolist()


def probe(runs: int = 200) -> None:
    """Prints what the module docstring says of ``probe``."""
    verdicts: dict[str, Counter[str]] = {name: Counter() for name in WRITTEN}
    means, outside = [], np.zeros(2, dtype=int)
    totals = np.zeros(len(LEVELS), dtype=int)
    for s in range(runs):
        for name, logged in nominal_logs(s).items():
            out: Any = est.evaluate(logged, 500, s)
            verdicts[name][out["verdict"] + (" with a warning" if "warning" in out else "")] += 1
        # The logs with the propensities written as 1/3
        weights = [out["mean_weight"], out["current_mean_weight"]]
        means.append([w["value"] for w in weights])
        outside += [w["ci_low"] > 1 or w["ci_high"] < 1 for w in weights]
        assert logged.current_weight is not None
        totals += excluded(logged.cluster, [logged.weight, logged.current_weight], 500, s)
    for name, tally in verdicts.items():
        print(f"probe, propensities {name}: verdicts {dict(tally)}")
    target, current = np.array(means).T
    print(
        f"probe, propensities {WRITTEN[1]}: mean weight of the target {target.min():.3f} to "
        f"{target.max():.3f}, {target.mean():.3f} on average, of the current policy "
        f"{current.min():.3f} to {current.max():.3f}; runs whose 95% interval excludes 1: "
        f"target {outside[0]}, current policy {outside[1]} of {runs}"
    )
    rates = ", ".join(f"{level}%: {t} of {runs}" for level, t in zip(LEVELS, totals, strict=True))
    print(f"probe: runs whose interval excludes 1 at {rates}")


def count(world: Draw, seeds: list[list[int]], samples: int) -> str:
    """The runs of ``world`` whose interval excludes 1 at each level: run r draws its logs with
    ``default_rng(seeds[r])`` and its resamples with seed r."""
    totals = np.zeros(len(LEVELS), dtype=int)
    for r, seed in enumerate(seeds):
        user, weights = world(np.random.default_rng(seed))
        totals += excluded(user, weights, samples, r)
    runs = len(seeds)
    return ", ".join(f"{level}%: {t} of {runs}" for level, t in zip(LEVELS, totals, strict=True))


def main() -> None:
    if sys.argv[1:] == ["rates"]:
        for s, (name, world) in enumerate((("A", example_world), ("B", sparse_world))):
            rates = count(world, [[20261220, s, r] for r in range(1_000)], 1_000)
            print(f"setup {name}: runs whose interval excludes 1 at {rates}")
    elif sys.argv[1:] == ["probe"]:
        probe()
    else:
        sys.exit("usage: mean_weight_rates.py rates|probe")


if __name__ == "__main__":
    main()
