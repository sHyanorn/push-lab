import json
import re
from dataclasses import replace
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

import joint_coverage
import mean_weight_rates
from push_lab_ope import estimators as est

ACTIONS = 3


def _world(n: int, seed: int, exact_q: bool) -> tuple[est.Logged, float]:
    """A contextual bandit with a known target value; logging is a softmax, the target picks
    the action with the largest true reward."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    p = 1 / (1 + np.exp(-(np.stack([x, -x, 0.5 * x + 0.3], axis=1) - 1.0)))
    logits = np.stack([0.5 * x, -0.5 * x, np.zeros(n)], axis=1)
    b = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    a = (rng.random(n)[:, None] > np.cumsum(b, axis=1)).sum(axis=1)
    r = (rng.random(n) < p[np.arange(n), a]).astype(float)
    target = p.argmax(axis=1)
    weight = (a == target) / b[np.arange(n), a]
    q = p if exact_q else np.clip(p + 0.1, 0, 1)
    logged = est.Logged(r, weight, q[np.arange(n), a], q[np.arange(n), target], np.arange(n))
    # Expected value over the context distribution, by a large separate sample
    xs = np.random.default_rng(10_000 + seed).standard_normal(200_000)
    ps = 1 / (1 + np.exp(-(np.stack([xs, -xs, 0.5 * xs + 0.3], axis=1) - 1.0)))
    return logged, float(ps.max(axis=1).mean())


def test_ips_and_dr_are_unbiased_and_cover() -> None:
    hits = {name: 0 for name in est.ESTIMATORS}
    errors: dict[str, list[float]] = {name: [] for name in est.ESTIMATORS}
    seeds = 100
    for seed in range(seeds):
        logged, truth = _world(2_000, seed, exact_q=False)
        out: Any = est.evaluate(logged, samples=300, seed=seed)
        for name, e in out["estimates"].items():
            hits[name] += e["ci_low"] <= truth <= e["ci_high"]
            errors[name].append(e["value"] - truth)
    for name in ("IPS", "DR", "SNIPS"):
        bias = np.mean(errors[name])
        se = np.std(errors[name]) / np.sqrt(seeds)
        assert abs(bias) < 3 * se + 1e-3, name
        assert hits[name] / seeds >= 0.85, name
    # The misspecified model biases DM upward by about 0.1
    assert np.mean(errors["DM"]) > 0.05


def test_dm_is_exact_with_the_true_model() -> None:
    logged, _ = _world(5_000, 1, exact_q=True)
    values = est.point(logged)
    assert logged.q_target is not None
    expected = logged.q_target.mean()
    assert values["DM"] == pytest.approx(expected)


def test_on_policy_weights_give_the_on_policy_mean() -> None:
    rng = np.random.default_rng(0)
    r = (rng.random(500) < 0.3).astype(float)
    ones = np.ones(500)
    logged = est.Logged(r, ones, np.full(500, 0.3), np.full(500, 0.3), np.arange(500))
    values = est.point(logged)
    assert values["IPS"] == pytest.approx(r.mean())
    assert values["SNIPS"] == pytest.approx(r.mean())
    assert est.effective_size(ones) == pytest.approx(500)


def test_snips_ignores_a_common_weight_scale() -> None:
    logged, _ = _world(1_000, 2, exact_q=False)
    scaled = est.Logged(
        logged.reward, 7 * logged.weight, logged.q_logged, logged.q_target, logged.cluster
    )
    assert est.point(scaled)["SNIPS"] == pytest.approx(est.point(logged)["SNIPS"])
    assert est.effective_size(scaled.weight) == pytest.approx(est.effective_size(logged.weight))


def test_the_effective_size_of_weights_whose_squares_are_not_finite() -> None:
    # Two weights of 1e200 gave NaN after a RuntimeWarning, since their squares overflow, and two
    # of 1e-200 gave 0, since theirs underflow
    for weight in (1e200, 1e-200):
        assert est.effective_size(np.full(2, weight)) == 2
    # It is the effective size that evaluate gives for the same rounds
    logged, _ = _world(500, 0, exact_q=False)
    assert est.effective_size(logged.weight) == est.evaluate(logged, samples=100)["effective_size"]


def test_without_an_outcome_model_ips_and_snips_are_given_alone() -> None:
    # The misspecified model pushes DM above the weighted estimators, so with it the estimate is
    # inconclusive; without it IPS and SNIPS are as before, on the same resamples
    logged, _ = _world(2_000, 4, exact_q=False)
    without = replace(logged, q_logged=None, q_target=None)
    full: Any = est.evaluate(logged, samples=200)
    out: Any = est.evaluate(without, samples=200)
    weighted = ("IPS", "SNIPS")
    estimates = {name: full["estimates"][name] for name in weighted}
    assert full["inconclusive"] is True
    assert out == full | {"inconclusive": False, "estimates": estimates}
    assert est.point(without) == {name: est.point(logged)[name] for name in weighted}
    # With a current policy, its values and the differences are those of IPS and SNIPS alone
    paired = _paired(500, 3, np.random.default_rng(0))
    full = est.evaluate(paired, samples=200)
    out = est.evaluate(replace(paired, q_logged=None, q_target=None, q_current=None), samples=200)
    assert out["estimates"] == {name: full["estimates"][name] for name in weighted}


def test_without_an_outcome_model_disjoint_ips_and_snips_are_inconclusive() -> None:
    # Every weight 2: IPS is twice the reward rate and SNIPS the rate, about 0.6 and 0.3
    n = 5_000
    reward = (np.random.default_rng(0).random(n) < 0.3).astype(np.float64)
    out: Any = est.evaluate(est.Logged(reward, np.full(n, 2.0), None, None, np.arange(n)))
    assert out["estimates"]["SNIPS"]["ci_high"] < out["estimates"]["IPS"]["ci_low"]
    assert out["inconclusive"] is True


def test_the_outcome_model_is_given_whole_or_not_at_all() -> None:
    logged, _ = _world(100, 0, exact_q=False)
    with pytest.raises(ValueError, match="q_logged, q_target: expected both or neither"):
        replace(logged, q_target=None)
    message = "q_current: expected it exactly when current_weight and q_target are given"
    with pytest.raises(ValueError, match=message):
        replace(logged, current_weight=logged.weight)
    with pytest.raises(ValueError, match=message):
        replace(
            logged,
            q_logged=None,
            q_target=None,
            current_weight=logged.weight,
            q_current=logged.q_target,
        )


FOUR = np.full(4, 0.5)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("reward", np.ones((4, 1)), "reward: expected one dimension, found 2"),
        ("cluster", np.arange(4).reshape(4, 1), "cluster: expected one dimension, found 2"),
        ("q_target", FOUR[:3], "q_target: expected 4 values as in reward, found 3"),
        ("cluster", np.arange(5), "cluster: expected 4 values as in reward, found 5"),
        (
            "reward",
            np.array([1, np.nan, 0, 1]),
            "reward: expected finite numbers, found nan at index 1",
        ),
        ("q_logged", np.array([0.5, 0.5, np.inf, 0.5]), "q_logged: .* found inf at index 2"),
        ("q_current", np.array([0.5, 0.5, 0.5, -np.inf]), "q_current: .* found -inf at index 3"),
        ("weight", np.array([1, -3, 1, 1.0]), "weight: expected 0 or more, found -3.0 at index 1"),
        (
            "current_weight",
            np.array([1, 1, -1e-9, 1]),
            "current_weight: .* found -1e-09 at index 2",
        ),
    ],
)
def test_logged_refuses_arrays_it_cannot_evaluate(
    field: str, value: npt.NDArray[np.float64], message: str
) -> None:
    good: dict[str, Any] = {
        "reward": np.ones(4),
        "weight": np.ones(4),
        "q_logged": FOUR,
        "q_target": FOUR,
        "cluster": np.arange(4),
        "current_weight": np.ones(4),
        "q_current": FOUR,
    }
    est.Logged(**good)
    with pytest.raises(ValueError, match=f"^{message}$"):
        est.Logged(**good | {field: value})


def test_logged_reads_a_series_by_position() -> None:
    pd = pytest.importorskip("pandas")
    # The error read a Series by label, so the weight -1.0 at position 3 was reported as the 2.0
    # labelled 3; and a reward and a weight whose labels run in opposite orders were multiplied
    # label by label, which gave an IPS of 0.285 in place of 0.408
    weight = pd.Series([2.0, 1.0, 1.0, -1.0], index=[3, 2, 1, 0])
    with pytest.raises(ValueError, match=r"^weight: expected 0 or more, found -1.0 at index 3$"):
        est.Logged(np.ones(4), weight, None, None, np.arange(4))
    logged, _ = _world(100, 0, exact_q=False)
    series = replace(
        logged,
        reward=pd.Series(logged.reward, index=np.arange(100)[::-1]),
        weight=pd.Series(logged.weight),
    )
    assert est.point(series) == est.point(logged)


def test_logged_refuses_a_list() -> None:
    # A list stopped it with "'<' not supported between instances of 'list' and 'int'"
    with pytest.raises(TypeError, match=r"^weight: expected a NumPy array, found list$"):
        weight = [1.0, 1.0, 1.0, 1.0]
        est.Logged(np.ones(4), weight, None, None, np.arange(4))  # type: ignore[arg-type]


def test_evaluate_needs_100_resamples() -> None:
    # The command refused --samples 99, while evaluate gave intervals from any number
    logged, _ = _world(100, 0, exact_q=False)
    with pytest.raises(ValueError, match=r"^samples: expected at least 100, found 99$"):
        est.evaluate(logged, samples=99)
    assert est.evaluate(logged, samples=100)["clusters"] == 100


def test_evaluate_needs_a_seed_of_0_or_more() -> None:
    # A seed of -1 stopped it with "expected non-negative integer", which named no argument
    logged, _ = _world(100, 0, exact_q=False)
    with pytest.raises(ValueError, match=r"^seed: expected 0 or more, found -1$"):
        est.evaluate(logged, seed=-1)


@pytest.mark.filterwarnings("error")
def test_sums_too_large_for_finite_estimates_are_refused() -> None:
    # A reward of 1e308 with a weight of 3 gave an IPS of Infinity after a RuntimeWarning
    reward = np.array([0.0, 1e308, 1.0, 0.0])
    logged = est.Logged(reward, np.full(4, 3.0), None, None, np.arange(4))
    with pytest.raises(ValueError, match=r"^reward: expected sums per cluster of at most 1.12e"):
        est.evaluate(logged)


def test_cluster_bootstrap_resamples_whole_clusters() -> None:
    # Two clusters with constant rewards 0 and 1: every resample mean is 0, 0.5 or 1
    r = np.array([0.0, 0.0, 1.0, 1.0])
    logged = est.Logged(r, np.ones(4), r, r, np.array([5, 5, 9, 9]))
    boot = est.bootstrap(logged, samples=200, seed=0)
    assert set(np.round(boot[:, est.ESTIMATORS.index("IPS")], 6)) <= {0.0, 0.5, 1.0}
    np.testing.assert_array_equal(boot, est.bootstrap(logged, samples=200, seed=0))
    assert est.evaluate(logged, samples=200)["clusters"] == 2


def test_each_cluster_is_drawn_once_per_resample_on_average() -> None:
    # Ten clusters of one round with weight 1: with the reward 1 in cluster j alone, ten times a
    # resample's IPS is the number of times it drew cluster j
    k, ips = 10, est.ESTIMATORS.index("IPS")
    draws = np.stack(
        [
            k * est.bootstrap(est.Logged(row, np.ones(k), None, None, np.arange(k)))[:, ips]
            for row in np.eye(k)
        ],
        axis=1,
    )
    np.testing.assert_allclose(draws.sum(axis=1), k)
    # A resample draws k clusters, so ten times each IPS is a whole number of draws
    np.testing.assert_allclose(draws, np.round(draws), rtol=0, atol=1e-9)
    # Each count is binomial(10, 0.1), so over 1,000 resamples its mean is 1 within about 0.03
    assert np.abs(draws.mean(axis=0) - 1).max() < 0.15


def test_one_cluster_gives_no_interval() -> None:
    # Two rounds of one user with rewards 0 and 1: every resample draws that user, so each
    # interval would be the point estimate
    half = np.full(2, 0.5)
    logged = est.Logged(np.array([0.0, 1.0]), np.ones(2), half, half, np.zeros(2, np.int64))
    with pytest.raises(ValueError, match="expected at least 2 clusters, found 1"):
        est.evaluate(logged)


def test_each_policy_has_a_mean_weight_with_an_interval() -> None:
    # Weights of 3 or 0 for three actions logged uniformly: the mean weight is near 1, and its
    # interval comes from the resamples of the estimates, the last column of bootstrap. The first
    # 250 users are clusters of 5 rounds and the others are paired into clusters of 10, so the
    # mean weight of the rounds is not the mean of the clusters' mean weights
    users = _two_policies(500, 0.1)
    logged = replace(
        users, cluster=np.where(users.cluster < 250, users.cluster, (users.cluster + 250) // 2)
    )
    sums = logged.sums()
    assert np.mean(sums[:, 2] / sums[:, 0]) != pytest.approx(logged.weight.mean())
    current = logged.current()
    assert logged.current_weight is not None and current is not None
    out: Any = est.evaluate(logged, samples=200, seed=3)
    for key, weight, policy in (
        ("mean_weight", logged.weight, logged),
        ("current_mean_weight", logged.current_weight, current),
    ):
        low, high = np.percentile(est.bootstrap(policy, 200, 3)[:, -1], [2.5, 97.5])
        assert out[key] == {"value": pytest.approx(weight.mean()), "ci_low": low, "ci_high": high}
        assert low < 1 < high


def test_the_mean_weight_shows_wrong_propensities() -> None:
    # Actions drawn with probabilities 0.4, 0.3 and 0.3 but written as 1/3 (D100): the target's
    # weights average about 0.9 and the current policy's 1.2, and both intervals exclude 1
    out: Any = est.evaluate(mean_weight_rates.nominal_logs(0)["written as 1/3"])
    assert out["mean_weight"]["ci_high"] < 1 < out["current_mean_weight"]["ci_low"]


def test_report_fields() -> None:
    logged, _ = _world(500, 3, exact_q=False)
    out: Any = est.evaluate(logged, samples=100)
    assert set(out["estimates"]) == set(est.ESTIMATORS)
    assert out["rounds"] == 500
    assert out["clusters"] == 500
    assert out["max_weight"] == pytest.approx(logged.weight.max())


def test_disjoint_intervals_are_inconclusive() -> None:
    logged, _ = _world(2_000, 4, exact_q=False)
    out: Any = est.evaluate(logged, samples=200)
    # The misspecified model pushes DM well above the weighted estimators
    assert out["inconclusive"] is True
    exact, _ = _world(2_000, 4, exact_q=True)
    assert est.evaluate(exact, samples=200)["inconclusive"] is False


def test_a_resample_without_weight_leaves_snips_without_an_interval() -> None:
    # One cluster of twenty carries weight; a resample misses it with probability 0.95**20,
    # about 0.36, and SNIPS has no value there
    weight, zeros, half = np.zeros(20), np.zeros(20), np.full(20, 0.5)
    weight[0] = 1.0
    logged = est.Logged(np.ones(20), weight, zeros, half, np.arange(20))
    boot = est.bootstrap(logged, samples=200, seed=0)
    missing = int(np.isnan(boot[:, est.ESTIMATORS.index("SNIPS")]).sum())
    assert 0 < missing < 200
    out: Any = est.summarize(logged, boot)
    assert out["estimates"]["SNIPS"] == {"value": 1.0, "ci_low": None, "ci_high": None}
    assert out["warning"].endswith(
        f"; SNIPS has no value in {missing} of 200 resamples, in which the weights sum to 0, so "
        "its intervals are empty"
    )
    # The other intervals stay and inconclusive compares them: IPS, at most 0.15 or so, lies
    # below DM, which is 0.5 in every resample
    assert all(out["estimates"][name]["ci_low"] is not None for name in ("DM", "IPS", "DR"))
    assert out["inconclusive"] is True
    # The same resamples leave SNIPS without intervals when that weight is the current
    # policy's and the target's weights are all 1
    ones = np.ones(20)
    paired = est.Logged(ones, ones, zeros, half, np.arange(20), weight, half)
    out = est.evaluate(paired, samples=200, seed=0)
    snips = out["estimates"]["SNIPS"]
    assert (snips["ci_low"], snips["ci_high"]) == (None, None)
    assert snips["difference"] == {"value": 0.0, "ci_low": None, "ci_high": None}
    assert out["warning"].endswith(
        f"; SNIPS has no value in {missing} of 200 resamples, in which the weights of the target "
        "or the current policy sum to 0, so its intervals are empty"
    )
    # A resample in which both policies lack SNIPS counts once
    both = est.Logged(ones, weight, zeros, half, np.arange(20), weight, half)
    out = est.evaluate(both, samples=200, seed=0)
    assert f"; SNIPS has no value in {missing} of 200 resamples, in " in out["warning"]


def test_a_policy_without_weight_stops_with_an_error() -> None:
    ones, zeros = np.ones(20), np.zeros(20)
    with pytest.raises(
        ValueError,
        match=r"^the target policy never chooses a logged action: expected a weight above 0, "
        r"found 0 in all 20 rounds$",
    ):
        est.evaluate(est.Logged(ones, zeros, None, None, np.arange(20)))
    with pytest.raises(ValueError, match=r"^the current policy never chooses a logged action: "):
        est.evaluate(est.Logged(ones, ones, None, None, np.arange(20), zeros))


def test_estimators_on_a_hand_example() -> None:
    logged = est.Logged(
        reward=np.array([1.0, 0.0]),
        weight=np.array([2.0, 0.5]),
        q_logged=np.array([0.5, 0.5]),
        q_target=np.array([0.6, 0.4]),
        cluster=np.arange(2),
    )
    # DM 0.5; IPS (2 + 0) / 2; SNIPS 2 / 2.5; DR 0.5 + (2 * 0.5 + 0.5 * -0.5) / 2
    assert est.point(logged) == pytest.approx({"DM": 0.5, "IPS": 1.0, "SNIPS": 0.8, "DR": 0.875})


def test_the_current_policy_on_a_hand_example() -> None:
    logged = est.Logged(
        reward=np.array([1.0, 0.0]),
        weight=np.array([2.0, 0.5]),
        q_logged=np.array([0.5, 0.5]),
        q_target=np.array([0.6, 0.4]),
        cluster=np.arange(2),
        current_weight=np.array([0.5, 1.0]),
        q_current=np.array([0.2, 0.3]),
    )
    out: Any = est.evaluate(logged, samples=100)
    # DM 0.25; IPS (0.5 + 0) / 2; SNIPS 0.5 / 1.5; DR 0.25 + (0.5 * 0.5 + 1 * -0.5) / 2
    current = {name: e["current"] for name, e in out["estimates"].items()}
    assert current == pytest.approx({"DM": 0.25, "IPS": 0.25, "SNIPS": 1 / 3, "DR": 0.125})
    # Effective sizes 2.5^2 / (4 + 0.25) and 1.5^2 / (0.25 + 1)
    assert out["effective_size"] == pytest.approx(6.25 / 4.25)
    assert out["current_effective_size"] == pytest.approx(1.8)
    assert out["max_weight"] == 2.0 and out["current_max_weight"] == 1.0


HELPED = 0.3


def _paired(users: int, actions: int, rng: np.random.Generator) -> est.Logged:
    """Templates drawn uniformly for users with 5 rounds each and a normal user effect. Template
    0 raises the visit logit by 0.3 for everyone and template 1 by 0.6 for the share ``HELPED``
    of users; the target sends 1 to those users and 0 to the rest, the current policy sends 0
    to all, so the two agree for the other users. ``q`` is a constant 0.15."""
    user = np.repeat(np.arange(users), 5)
    helped = np.repeat(rng.random(users) < HELPED, 5)
    effect = np.repeat(rng.normal(0, 1, users), 5)
    a = rng.integers(0, actions, len(user))
    p = 1 / (1 + np.exp(-(-2 + 0.3 * (a == 0) + 0.6 * (a == 1) * helped + effect)))
    r = (rng.random(len(user)) < p).astype(float)
    q = np.full(len(user), 0.15)
    target = np.where(helped, 1, 0)
    return est.Logged(
        r,
        (a == target) * float(actions),
        q,
        q,
        user,
        current_weight=(a == 0) * float(actions),
        q_current=q,
    )


def _true_difference() -> float:
    """Target minus current over users drawn as in ``_paired``: the helped share times the
    expected gain of template 1 over template 0, by Gauss-Hermite quadrature over the effect."""
    u, w = np.polynomial.hermite_e.hermegauss(80)
    gain = 1 / (1 + np.exp(1.4 - u)) - 1 / (1 + np.exp(1.7 - u))
    return HELPED * float(w @ gain / np.sqrt(2 * np.pi))


def test_the_difference_separates_policies_whose_intervals_overlap() -> None:
    # Ten templates and 4,000 users: the policies agree for 70% of them
    logged = _paired(4_000, 10, np.random.default_rng(7))
    out: Any = est.evaluate(logged, samples=1_000, seed=0)
    current = logged.current()
    assert current is not None
    alone: Any = est.evaluate(current, samples=1_000, seed=0)
    snips, snips_current = out["estimates"]["SNIPS"], alone["estimates"]["SNIPS"]
    assert snips["ci_low"] < snips_current["ci_high"]
    assert snips["current"] == snips_current["value"]
    assert snips["difference"]["value"] == pytest.approx(snips["value"] - snips_current["value"])
    assert snips["difference"]["ci_low"] > 0
    # The same resamples of users give both policies' estimates
    paired = est.bootstrap(logged, 1_000, 0) - est.bootstrap(current, 1_000, 0)
    for i, name in enumerate(est.ESTIMATORS):
        low, high = np.percentile(paired[:, i], [2.5, 97.5])
        assert out["estimates"][name]["difference"]["ci_low"] == low
        assert out["estimates"][name]["difference"]["ci_high"] == high


def _true_value() -> float:
    """The target's value over users drawn as in ``_paired``: template 1 for the helped share
    and template 0 for the others, by Gauss-Hermite quadrature over the effect."""
    u, w = np.polynomial.hermite_e.hermegauss(80)
    visit = HELPED / (1 + np.exp(1.4 - u)) + (1 - HELPED) / (1 + np.exp(1.7 - u))
    return float(w @ visit / np.sqrt(2 * np.pi))


def test_the_value_interval_covers_the_true_value() -> None:
    truth, runs = _true_value(), 1_000
    rng = np.random.default_rng(1)
    hits = {name: 0 for name in ("IPS", "SNIPS", "DR")}
    for run in range(runs):
        out: Any = est.evaluate(_paired(500, 3, rng), samples=500, seed=run)
        for name in hits:
            e = out["estimates"][name]
            hits[name] += e["ci_low"] <= truth <= e["ci_high"]
    # DM is left out: with a constant q its interval is the single value 0.15
    for name, hit in hits.items():
        assert 0.93 <= hit / runs <= 0.97, (name, hit / runs)


def test_the_difference_interval_covers_the_true_difference() -> None:
    truth, runs = _true_difference(), 1_000
    rng = np.random.default_rng(0)
    hits = {name: 0 for name in ("IPS", "SNIPS", "DR")}
    for run in range(runs):
        out: Any = est.evaluate(_paired(500, 3, rng), samples=500, seed=run)
        for name in hits:
            d = out["estimates"][name]["difference"]
            hits[name] += d["ci_low"] <= truth <= d["ci_high"]
    # DM is left out: with a constant q its difference is 0 in every resample
    for name, hit in hits.items():
        assert 0.93 <= hit / runs <= 0.97, (name, hit / runs)


def _two_policies(users: int, gain: float) -> est.Logged:
    """Five rounds per user with three actions logged uniformly: action 1 gives a visit with
    probability 0.2 + ``gain``, the others with 0.2. The target always takes action 1 and the
    current policy action 0; ``q`` is the true visit rate."""
    rng = np.random.default_rng(0)
    user = np.repeat(np.arange(users), 5)
    a = rng.integers(0, 3, len(user))
    rate = np.array([0.2, 0.2 + gain, 0.2])
    reward = (rng.random(len(user)) < rate[a]).astype(float)
    return est.Logged(
        reward,
        (a == 1) * 3.0,
        rate[a],
        np.full(len(user), rate[1]),
        user,
        current_weight=(a == 0) * 3.0,
        q_current=np.full(len(user), rate[0]),
    )


def test_the_verdict_reads_the_differences_of_ips_and_dr() -> None:
    for gain, verdict in ((0.1, "target_better"), (-0.1, "target_worse"), (0.0, "cannot_tell")):
        logged = _two_policies(500, gain)
        out: Any = est.evaluate(logged)
        assert out["verdict"] == verdict, gain
        assert out["inconclusive"] is False and "warning" not in out
        differences = [out["estimates"][name]["difference"] for name in ("IPS", "DR")]
        if verdict == "target_better":
            assert all(d["ci_low"] > 0 for d in differences)
        elif verdict == "target_worse":
            assert all(d["ci_high"] < 0 for d in differences)
        else:
            assert all(d["ci_low"] < 0 < d["ci_high"] for d in differences)
        # Without the outcome model it reads IPS alone
        without = replace(logged, q_logged=None, q_target=None, q_current=None)
        assert est.evaluate(without)["verdict"] == verdict
    # Without a current policy there is no verdict
    logged, _ = _world(500, 3, exact_q=False)
    assert "verdict" not in est.evaluate(logged, samples=200)


def test_summarize_refuses_resamples_without_the_mean_weight() -> None:
    # Four columns, as bootstrap gave them before the mean weight, made the mean weight's interval
    # that of DR, with no error
    logged = _two_policies(500, 0.0)
    boot = est.bootstrap(logged, 200, 0)
    with pytest.raises(ValueError, match=r"^boot: expected 5 columns as bootstrap gives them, "):
        est.summarize(logged, boot[:, :-1])
    current = logged.current()
    assert current is not None
    with pytest.raises(ValueError, match=r"^current: expected 5 columns .*, found 4$"):
        est.summarize(logged, boot, est.bootstrap(current, 200, 0)[:, :-1])


def _verdict(ips: est.FloatArray, dr: est.FloatArray) -> object:
    """The verdict of resamples in which every estimate of the target and its mean weight are 0.5
    and the differences of IPS and DR are ``ips`` and ``dr``, on logs that carry no warning."""
    boot = np.full((len(ips), len(est.ESTIMATORS) + 1), 0.5)
    current = boot.copy()
    current[:, est.ESTIMATORS.index("IPS")] -= ips
    current[:, est.ESTIMATORS.index("DR")] -= dr
    out: Any = est.summarize(_two_policies(500, 0.0), boot, current)
    assert out["inconclusive"] is False and "warning" not in out
    return out["verdict"]


def test_the_verdict_needs_every_difference_read_on_one_side_of_0() -> None:
    above, across = np.linspace(0.05, 0.15, 200), np.linspace(-0.05, 0.05, 200)
    assert (_verdict(above, above), _verdict(-above, -above)) == ("target_better", "target_worse")
    # IPS on one side and DR across 0, or the reverse, leave the question open
    for ips, dr in ((above, across), (across, above), (-above, across), (across, -above)):
        assert _verdict(ips, dr) == "cannot_tell"
    # An interval that reaches 0 does not lie above or below it: 20 of 200 differences are 0
    touching = np.where(np.arange(200) < 20, 0.0, 0.1)
    assert _verdict(touching, above) == "cannot_tell"
    assert _verdict(-touching, -above) == "cannot_tell"


def test_the_verdict_is_unreadable_when_inconclusive_or_warned() -> None:
    # Both differences lie above 0, but 40 users carry a warning
    out: Any = est.evaluate(_two_policies(40, 0.3))
    assert all(out["estimates"][name]["difference"]["ci_low"] > 0 for name in ("IPS", "DR"))
    assert out["warning"].startswith("40 clusters: ") and out["inconclusive"] is False
    assert out["verdict"] == "unreadable"
    # Both differences lie above 0, but a model that predicts 0.2 too much for the target puts DM
    # above IPS, so the estimate is inconclusive
    logged = _two_policies(500, 0.1)
    assert logged.q_target is not None
    out = est.evaluate(replace(logged, q_target=logged.q_target + 0.2))
    assert all(out["estimates"][name]["difference"]["ci_low"] > 0 for name in ("IPS", "DR"))
    assert out["inconclusive"] is True and "warning" not in out
    assert out["verdict"] == "unreadable"


def test_fewer_than_50_clusters_carry_a_warning() -> None:
    for clusters in (49, 50):
        r = np.random.default_rng(clusters).random(2 * clusters)
        half = np.full(2 * clusters, 0.5)
        logged = est.Logged(r, np.ones(2 * clusters), half, half, np.arange(2 * clusters) // 2)
        out: Any = est.evaluate(logged, samples=100)
        assert out["clusters"] == clusters
        if clusters < 50:
            assert out["warning"].startswith("49 clusters: ")
        else:
            assert "warning" not in out


def test_fewer_than_50_clusters_with_different_weights_carry_a_warning() -> None:
    # Three templates: a helped user's weights differ in a round that logged template 0 or 1
    for users, warned in ((50, True), (40, True), (500, False)):
        logged = _paired(users, 3, np.random.default_rng(users))
        assert logged.current_weight is not None
        differ = len(np.unique(logged.cluster[logged.weight != logged.current_weight]))
        out: Any = est.evaluate(logged, samples=200)
        if warned:
            assert 0 < differ < 50
            assert f"{differ} clusters with different weights: " in out["warning"]
            # With fewer than 50 clusters in all, both warnings appear
            assert out["warning"].startswith("40 clusters: ") == (users == 40)
        else:
            assert differ >= 50 and "warning" not in out


def test_an_effective_size_below_50_carries_a_warning() -> None:
    # 61 users with one round each; one round logged with propensity 1e-9 carries almost all
    # the weight, so IPS is about 1e9 / 61 and the effective size about 1
    n = 61
    weight = np.ones(n)
    weight[0] = 1 / 1e-9
    reward = np.zeros(n)
    reward[0] = 1.0
    half = np.full(n, 0.5)
    out: Any = est.evaluate(est.Logged(reward, weight, half, half, np.arange(n)), samples=100)
    assert out["effective_size"] < 1.01 and "clusters" not in out["warning"]
    assert out["warning"] == (
        "effective sample size 1: below 50, a few rounds with large weights decide IPS, SNIPS "
        "and DR"
    )
    # Without an outcome model the warning names the two estimators given
    out = est.evaluate(est.Logged(reward, weight, None, None, np.arange(n)), samples=100)
    assert set(out["estimates"]) == {"IPS", "SNIPS"}
    assert out["warning"] == (
        "effective sample size 1: below 50, a few rounds with large weights decide IPS and SNIPS"
    )
    # Weights of 1 and 2 alternating over 61 rounds: an effective size of 54.9, no warning
    alternating = np.where(np.arange(n) % 2 == 1, 2.0, 1.0)
    out = est.evaluate(est.Logged(reward, alternating, half, half, np.arange(n)), samples=100)
    assert 50 < out["effective_size"] < 60 and "warning" not in out
    # 40 weights of 2.5 among 100 rounds: an effective size of 100^2 / (40 * 2.5^2) = 40
    weight = np.where(np.arange(100) < 40, 2.5, 0.0)
    half = np.full(100, 0.5)
    logged = est.Logged(np.zeros(100), weight, half, half, np.arange(100))
    out = est.evaluate(logged, samples=100)
    assert out["warning"] == (
        "effective sample size 40: below 50, a few rounds with large weights decide IPS, SNIPS "
        "and DR"
    )


def test_the_effective_size_counts_rounds_not_clusters() -> None:
    # 60 users with 5 rounds each and every weight 1: the effective size is the 300 rounds, where
    # the weights summed per user would give 60
    user, ones = np.repeat(np.arange(60), 5), np.ones(300)
    out: Any = est.evaluate(est.Logged(ones, ones, None, None, user, current_weight=ones))
    assert out["effective_size"] == out["current_effective_size"] == 300


def test_an_effective_size_below_50_for_the_current_policy_carries_a_warning() -> None:
    # As above, but the round logged with propensity 1e-9 is one the current policy chose. The
    # target's weights are all 2, so only the current policy's effective size is about 1, and the
    # two policies' weights differ in all 61 clusters
    n = 61
    current = np.ones(n)
    current[0] = 1 / 1e-9
    reward = np.zeros(n)
    reward[0] = 1.0
    half = np.full(n, 0.5)
    logged = est.Logged(
        reward, np.full(n, 2.0), half, half, np.arange(n), current_weight=current, q_current=half
    )
    out: Any = est.evaluate(logged, samples=100)
    assert out["effective_size"] == pytest.approx(61) and out["current_effective_size"] < 1.01
    assert out["current_max_weight"] == 1 / 1e-9
    assert out["warning"] == (
        "effective sample size of the current policy 1: below 50, a few rounds with large "
        "weights decide its IPS, SNIPS and DR and the differences"
    )
    # Without an outcome model the warning names the two estimators given
    without = replace(logged, q_logged=None, q_target=None, q_current=None)
    out = est.evaluate(without, samples=100)
    assert set(out["estimates"]) == {"IPS", "SNIPS"}
    assert out["warning"] == (
        "effective sample size of the current policy 1: below 50, a few rounds with large "
        "weights decide its IPS and SNIPS and the differences"
    )


def _near(logged: est.Logged, share: float) -> est.Logged:
    """The current policy of ``logged`` with the share ``share`` of each round given to the
    choice of its target, as weights: its differences from the current policy of IPS and DR are
    that share of the target's."""
    assert logged.current_weight is not None
    return replace(logged, weight=(1 - share) * logged.current_weight + share * logged.weight)


def _joint(out: Any, name: str, estimator: str) -> tuple[float, float]:
    difference = out["targets"][name]["estimates"][estimator]["difference"]
    return difference["joint_low"], difference["joint_high"]


def test_one_target_in_a_mapping_gives_the_output_for_one_target() -> None:
    logged = _two_policies(500, 0.1)
    expected = json.dumps(est.evaluate(logged), indent=1)
    assert json.dumps(est.evaluate({"A": logged}), indent=1) == expected
    clusters = logged.clusters()
    assert json.dumps(est.evaluate({"A": clusters}), indent=1) == expected


JOINT = ("joint_low", "joint_high", "excludes_0")


def test_each_of_several_targets_keeps_its_output_for_one_target() -> None:
    targets = joint_coverage.draw(0, 3, 300, np.random.default_rng(1))
    out: Any = est.evaluate(targets, samples=500, seed=2)
    assert list(out) == [
        "targets",
        "joint_factor",
        "rounds",
        "clusters",
        "current_effective_size",
        "current_max_weight",
        "current_mean_weight",
    ]
    assert list(out["targets"]) == list(targets)
    for name, logged in targets.items():
        alone: Any = est.evaluate(logged, samples=500, seed=2)
        found = out["targets"][name]
        assert list(found) == [
            "verdict",
            "inconclusive",
            "estimates",
            "effective_size",
            "max_weight",
            "mean_weight",
        ]
        for estimator, values in found["estimates"].items():
            difference = dict(values["difference"])
            assert [difference.pop(key) is not None for key in JOINT] == [True] * 3
            # The value, the single intervals and the current policy's value, to the last bit
            assert {**values, "difference": difference} == alone["estimates"][estimator]
        for key in ("inconclusive", "effective_size", "max_weight", "mean_weight"):
            assert found[key] == alone[key]
        for key in list(out)[2:]:
            assert out[key] == alone[key]


def test_identical_targets_keep_their_single_intervals() -> None:
    logged = _two_policies(500, 0.1)
    out: Any = est.evaluate({"A": logged, "B": logged, "C": logged})
    assert out["joint_factor"] == dict.fromkeys(est.ESTIMATORS, 1.0)
    for found in out["targets"].values():
        for values in found["estimates"].values():
            difference = values["difference"]
            assert difference["joint_low"] == difference["ci_low"]
            assert difference["joint_high"] == difference["ci_high"]


def test_targets_drawn_independently_widen_every_interval() -> None:
    targets = joint_coverage.draw(0, 2, 500, np.random.default_rng(3))
    out: Any = est.evaluate(targets)
    for estimator in ("IPS", "SNIPS", "DR"):
        assert out["joint_factor"][estimator] > 1
        for found in out["targets"].values():
            difference = found["estimates"][estimator]["difference"]
            assert difference["joint_low"] < difference["ci_low"]
            assert difference["ci_high"] < difference["joint_high"]
    # The outcome model is a constant, so DM's difference is 0 in every resample
    assert out["joint_factor"]["DM"] == 1.0


def test_the_joint_intervals_follow_their_formula() -> None:
    # Two targets whose differences from the current policy are ten times apart in spread: each
    # single interval is widened on each side by the same factor c, the smallest of at least 1
    # that keeps 95% of the resamples inside both intervals at once
    drawn = joint_coverage.draw(0, 2, 400, np.random.default_rng(4))
    targets = {"t0": drawn["t0"], "near": _near(drawn["t1"], 0.1)}
    out: Any = est.evaluate(targets, samples=1_000, seed=5)
    current = targets["t0"].current()
    assert current is not None
    base = est.bootstrap(current, 1_000, 5)
    for i, estimator in enumerate(est.ESTIMATORS[1:], start=1):
        d = np.stack([est.bootstrap(t, 1_000, 5)[:, i] - base[:, i] for t in targets.values()], 1)
        low, middle, high = np.percentile(d, [2.5, 50, 97.5], axis=0)
        widths = high - low
        assert widths[0] > 5 * widths[1]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(d > middle, (d - middle) / (high - middle), (middle - d) / (middle - low))
        s[d == middle] = 0
        factor = max(1.0, float(np.sort(s.max(axis=1))[949]))
        assert out["joint_factor"][estimator] == factor > 1
        ends = np.array([_joint(out, name, estimator) for name in targets])
        np.testing.assert_array_equal(ends[:, 0], low - (factor - 1) * (middle - low))
        np.testing.assert_array_equal(ends[:, 1], high + (factor - 1) * (high - middle))
        # At least 950 resamples lie inside both joint intervals, fewer with any smaller factor
        assert (s.max(axis=1) <= factor).sum() >= 950 > (s.max(axis=1) < factor).sum()


def _gains(users: int, gain: float, seed: int) -> dict[str, est.Logged]:
    """Ten targets on five rounds per user with three actions logged uniformly: action 1 gives a
    visit with probability 0.2 + ``gain``, the others with 0.2, and q is the true rate. The
    current policy takes action 0; target A takes action 1 for everyone and each other target
    for a half of the users drawn for it, and action 2 for the rest."""
    rng = np.random.default_rng(seed)
    user = np.repeat(np.arange(users), 5)
    a = rng.integers(0, 3, len(user))
    rate = np.array([0.2, 0.2 + gain, 0.2])
    reward = (rng.random(len(user)) < rate[a]).astype(float)
    sent = np.vstack([np.ones(users), np.where(rng.random((9, users)) < 0.5, 1, 2)])[:, user]
    return {
        name: est.Logged(
            reward,
            (a == choice) * 3.0,
            rate[a],
            rate[choice.astype(np.int64)],
            user,
            current_weight=(a == 0) * 3.0,
            q_current=np.full(len(user), rate[0]),
        )
        for name, choice in zip("ABCDEFGHIJ", sent, strict=True)
    }


GAIN, SEED = 0.06, 1


def test_the_verdict_reads_the_joint_intervals() -> None:
    # Target A's single difference intervals of IPS and DR lie above 0, which alone reads as
    # target_better; among ten targets its joint intervals do not, so the logs leave it open
    targets = _gains(500, GAIN, SEED)
    assert est.evaluate(targets["A"])["verdict"] == "target_better"
    out: Any = est.evaluate(targets)
    assert "warning" not in out
    found = out["targets"]["A"]
    for estimator in ("IPS", "DR"):
        difference = found["estimates"][estimator]["difference"]
        assert difference["ci_low"] > 0 > difference["joint_low"]
        assert difference["excludes_0"] is False
    assert found["verdict"] == "cannot_tell"
    # With a gain twice as large both joint intervals lie above 0
    out = est.evaluate(_gains(500, 2 * GAIN, SEED))
    found = out["targets"]["A"]
    assert all(found["estimates"][e]["difference"]["excludes_0"] for e in ("IPS", "DR"))
    assert found["verdict"] == "target_better"


def test_a_target_without_weight_in_some_resamples_leaves_snips_without_intervals() -> None:
    # The sparse target has weight in the rounds of three users of 200, which a resample misses
    # with probability about 0.05, so SNIPS has no value there and no target keeps its intervals
    targets = joint_coverage.draw(0, 1, 200, np.random.default_rng(6))
    first = targets["t0"]
    targets["sparse"] = replace(first, weight=first.weight * (first.cluster < 3))
    out: Any = est.evaluate(targets)
    assert out["joint_factor"]["SNIPS"] is None and out["joint_factor"]["IPS"] > 1
    for found in out["targets"].values():
        snips = found["estimates"]["SNIPS"]
        assert snips["ci_low"] is None
        assert snips["difference"] == {
            "value": snips["difference"]["value"],
            "ci_low": None,
            "ci_high": None,
            "joint_low": None,
            "joint_high": None,
            "excludes_0": None,
        }
        assert found["estimates"]["IPS"]["difference"]["joint_low"] is not None
        assert found["verdict"] == "unreadable"
    assert re.search(
        r"; SNIPS has no value in \d+ of 1000 resamples, in which the weights of a target or "
        r"the current policy sum to 0, so its intervals are empty$",
        out["warning"],
    )
    assert "effective sample size of the target sparse " in out["warning"]


def test_the_warnings_of_several_targets_name_the_target() -> None:
    # Target close follows the current policy except for 10 of 300 users
    targets = joint_coverage.draw(0, 1, 300, np.random.default_rng(7))
    first = targets["t0"]
    assert first.current_weight is not None
    targets["close"] = replace(
        first, weight=np.where(first.cluster < 10, first.weight, first.current_weight)
    )
    out: Any = est.evaluate(targets)
    assert out["warning"] == (
        "10 clusters with different weights for the target close: difference intervals over "
        "fewer than 50 such clusters can be too narrow"
    )
    assert [found["verdict"] for found in out["targets"].values()] == ["unreadable"] * 2


def test_several_targets_are_checked() -> None:
    targets = joint_coverage.draw(0, 11, 100, np.random.default_rng(8))
    with pytest.raises(ValueError, match=r"^targets: expected 1 to 10, found 11$"):
        est.evaluate(targets)
    with pytest.raises(ValueError, match=r"^targets: expected 1 to 10, found 0$"):
        est.evaluate({})
    first, second = targets["t0"], targets["t1"]
    with pytest.raises(ValueError, match=r"^target name 'my-target': expected letters, "):
        est.evaluate({"t0": first, "my-target": second})
    alone = replace(second, current_weight=None, q_current=None)
    with pytest.raises(ValueError, match=r"^t1: expected a current policy to compare "):
        est.evaluate({"t0": first, "t1": alone})
    assert second.current_weight is not None
    other = replace(second, current_weight=second.current_weight[::-1].copy())
    with pytest.raises(
        ValueError, match=r"^t1: expected the clusters and the current policy of t0"
    ):
        est.evaluate({"t0": first, "t1": other})
    fewer = joint_coverage.draw(0, 1, 99, np.random.default_rng(8))["t0"]
    with pytest.raises(
        ValueError, match=r"^t1: expected the clusters and the current policy of t0"
    ):
        est.evaluate({"t0": first, "t1": fewer})
    never = replace(second, weight=np.zeros(len(second.weight)))
    with pytest.raises(
        ValueError,
        match=r"^the target policy t1 never chooses a logged action: expected a weight above 0, "
        r"found 0 in all 500 rounds$",
    ):
        est.evaluate({"t0": first, "t1": never})


def test_the_joint_intervals_cover_every_difference_at_once() -> None:
    # A small run of D102's world with five targets and 200 users: the joint intervals of IPS and
    # DR cover all five true differences at once in about 95% of the data sets, where the single
    # intervals of independently drawn targets cover all five far less often
    runs = 400
    for design, truth in enumerate(joint_coverage.differences()):
        covered = dict.fromkeys(("IPS", "DR", "single"), 0)
        for run in range(runs):
            rng = np.random.default_rng([1, design, run])
            out: Any = est.evaluate(joint_coverage.draw(design, 5, 200, rng), seed=run)
            found = [t["estimates"] for t in out["targets"].values()]
            for name in ("IPS", "DR"):
                covered[name] += all(
                    e[name]["difference"]["joint_low"]
                    <= truth
                    <= e[name]["difference"]["joint_high"]
                    for e in found
                )
            covered["single"] += all(
                e["IPS"]["difference"]["ci_low"] <= truth <= e["IPS"]["difference"]["ci_high"]
                for e in found
            )
        for name in ("IPS", "DR"):
            assert 0.92 <= covered[name] / runs <= 0.98, (design, name, covered[name] / runs)
        if design == 0:
            assert covered["single"] / runs < 0.90, covered["single"] / runs
