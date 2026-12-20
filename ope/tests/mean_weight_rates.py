"""The runs of D100: how often the interval of a policy's mean weight excludes 1.

``python ope/tests/mean_weight_rates.py rates`` counts, at the levels 95%, 99% and 99.9%, the
runs of 1,000 on correctly specified logs in which the interval of the target's or the current
policy's mean weight excludes 1, in two setups. A: the example's world, 200 users with 5 rounds,
no notification, A and B logged with probability 1/3 each, each user active with probability
0.5; the target sends B to active users and A to the others, the current policy A to everyone.
B: 20 templates logged with probability 1/20 each, 30 users with 5 rounds; the target sends each
user one template drawn for that user, the current policy template 0 to everyone. Run r of setup
s draws its logs with ``default_rng([20261220, s, r])`` and its 1,000 resamples with seed r.

``python ope/tests/mean_weight_rates.py probe`` counts the same in the 200 runs of the
nominal-propensity probe: the example's world with 2,000 users, no notification, A and B drawn
with probability 0.4, 0.3 and 0.3 but written as 1/3, the target as in A and the current policy
no notification; run s draws its logs with ``default_rng(s)`` and 500 resamples with seed s.

The IPS of a reward of 1 in every round is the mean weight, and the resamples depend only on the
clusters, the number of resamples and the seed, so ``bootstrap`` of such rounds gives the mean
weight of each resample that ``evaluate`` draws for the same rounds.
"""

import sys
from collections.abc import Callable

import numpy as np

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


def nominal_world(rng: np.random.Generator) -> tuple[est.IntArray, list[est.FloatArray]]:
    """The probe, as ``example_world``, with the draws of the comparison's script."""
    active = (rng.random(2_000) < 0.5).astype(np.int64)
    user = np.repeat(np.arange(2_000), 5)
    a = rng.choice(3, len(user), p=[0.4, 0.3, 0.3])
    target = np.where(active[user] == 1, 2, 1)
    return user, [(a == target) * 3.0, (a == 0) * 3.0]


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
        rates = count(nominal_world, [[s] for s in range(200)], 500)
        print(f"probe: runs whose interval excludes 1 at {rates}")
    else:
        sys.exit("usage: mean_weight_rates.py rates|probe")


if __name__ == "__main__":
    main()
