import re
from dataclasses import fields, replace
from itertools import product
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

import direction_rates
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
        ("segment", np.array(["a", "b"]), "segment: expected 4 values as in reward, found 2"),
        (
            "propensity",
            np.array([0.5, 1, 0, 0.5]),
            r"propensity: expected \(0, 1\], found 0.0 at index 2",
        ),
        ("propensity", np.array([0.5, 1.5, 1, 1]), "propensity: .* found 1.5 at index 1"),
        (
            "propensity_target",
            np.array([1, -0.5, 1, 1.5]),
            r"propensity_target: expected \[0, 1\], found -0.5 at index 1",
        ),
        (
            "propensity_target",
            np.array([1, 1, 0.5, 1]),
            "propensity_target: expected 1 / weight, for a target that picks one action, found 0.5 "
            "at index 2",
        ),
        ("cost", np.array([0, 0.1, -0.1, 0]), "cost: expected 0 or more, found -0.1 at index 2"),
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
        "segment": np.array(["a", "a", "b", "b"]),
        "propensity": FOUR,
        "propensity_target": np.array([1, 1, 1, 1 - 1e-7]),
        "cost": np.zeros(4),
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


MODEL = ("q_logged", "q_target", "q_current")
NUMBERS = ("reward", "weight", *MODEL, "current_weight", "propensity", "propensity_target")


@pytest.mark.parametrize("kind", [np.int64, np.int8, np.bool_, np.float32])
@pytest.mark.parametrize("model", [True, False])
def test_every_field_of_numbers_takes_integers_booleans_and_float32(kind: Any, model: bool) -> None:
    # Without an outcome model an integer reward gave a DM of -9.2e18 and a DR of -1.8e19, and a
    # boolean one 1.0 and 2.0, since an array of its type holds no NaN
    rng = np.random.default_rng(0)
    numbers: dict[str, Any] = {name: rng.integers(0, 2, 200) for name in NUMBERS}
    numbers["propensity"] = numbers["propensity_target"] = np.ones(200)
    if kind is np.float32:
        # Thirds, which float32 holds with 7 digits
        numbers = {name: x / 3 for name, x in numbers.items()}
        numbers["weight"] = numbers["weight"] * 9
    if not model:
        numbers |= dict.fromkeys(MODEL)
    given = {name: x for name, x in numbers.items() if x is not None}
    assert len(given) == (8 if model else 5)
    for name, x in given.items():
        typed = x.astype(kind)
        found, expected = (
            est.Logged(**numbers | {name: values}, cluster=np.arange(200) // 2)
            for values in (typed, typed.astype(np.float64))
        )
        assert est.evaluate(found, samples=100) == est.evaluate(expected, samples=100), name
        assert set(est.point(found)) == set(est.ESTIMATORS if model else ("IPS", "SNIPS")), name


def test_logged_refuses_an_array_without_numbers() -> None:
    # It stopped with "ufunc 'isfinite' not supported for the input types", which named no field
    for values in (np.array(["1", "0"]), np.array([1, None])):
        with pytest.raises(TypeError, match=r"^reward: expected numbers, found the type (<U1|obj)"):
            est.Logged(values, np.ones(2), None, None, np.arange(2))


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


@pytest.mark.filterwarnings("error")
def test_rewards_too_far_apart_are_refused() -> None:
    # Neither policy picks the rounds with them, so the estimates alone are finite
    logged = replace(
        _two_policies(500, 0.1), q_logged=None, q_target=None, q_current=None, segment=None
    )
    assert logged.current_weight is not None
    reward, neither = logged.reward.copy(), np.arange(len(logged.reward)) < 2
    reward[:2] = 1.7e308, -1.7e308
    weights = {x: np.where(neither, 0, getattr(logged, x)) for x in ("weight", "current_weight")}
    with pytest.raises(ValueError, match=r"^reward: expected distances from the most common"):
        est.evaluate(replace(logged, reward=reward, propensity=None, **weights))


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
        assert out[key].pop("warns_beyond") > 0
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


def test_the_verdict_reads_the_differences_of_ips_snips_and_dr() -> None:
    for gain, verdict in ((0.1, "target_better"), (-0.1, "target_worse"), (0.0, "cannot_tell")):
        logged = _two_policies(500, gain)
        out: Any = est.evaluate(logged)
        assert out["verdict"] == verdict, gain
        assert out["inconclusive"] is False and "warning" not in out
        differences = [out["estimates"][name]["difference"] for name in ("IPS", "SNIPS", "DR")]
        if verdict == "target_better":
            assert all(d["ci_low"] > 0 for d in differences)
        elif verdict == "target_worse":
            assert all(d["ci_high"] < 0 for d in differences)
        else:
            assert all(d["ci_low"] < 0 < d["ci_high"] for d in differences)
        # Without the outcome model it reads IPS and SNIPS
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


def _verdict(
    ips: est.FloatArray, snips: est.FloatArray, dr: est.FloatArray, *, rewarded: int | None = None
) -> tuple[object, str]:
    """The verdict and the warning of resamples in which every estimate of the target is spread
    evenly over 0.3 to 0.7 and the current policy's lie lower by the differences ``ips``, ``snips``
    and ``dr``, small beside that, on logs that carry no warning, with a reward in the first
    ``rewarded`` rounds alone if given."""
    boot = np.repeat(np.linspace(0.3, 0.7, len(ips))[:, None], len(est.ESTIMATORS) + 1, axis=1)
    current = boot.copy()
    for name, difference in (("IPS", ips), ("SNIPS", snips), ("DR", dr)):
        current[:, est.ESTIMATORS.index(name)] -= difference
    logged = _two_policies(500, 0.0)
    if rewarded is not None:
        reward = (np.arange(len(logged.reward)) < rewarded).astype(np.float64)
        logged = replace(logged, reward=reward)
    out: Any = est.summarize(logged, boot, current)
    assert out["inconclusive"] is False
    return out["verdict"], out.get("warning", "")


def test_the_verdict_needs_every_difference_read_on_one_side_of_0() -> None:
    above, across = np.linspace(0.01, 0.15, 200), np.linspace(-0.05, 0.05, 200)
    assert _verdict(above, above, above) == ("target_better", "")
    assert _verdict(-above, -above, -above) == ("target_worse", "")
    # An interval that reaches 0 does not lie above or below it: 20 of 200 differences are 0
    touching = np.where(np.arange(200) < 20, 0.0, 0.1)
    # One of IPS, SNIPS and DR across 0 leaves the question open, as do two or all
    for sign in (1, -1):
        for open_ in (across, touching * sign):
            for which in product((True, False), repeat=3):
                read = [open_ if x else sign * above for x in which]
                expected = {1: "target_better", -1: "target_worse"}[sign]
                assert _verdict(*read)[0] == ("cannot_tell" if any(which) else expected)


def test_differences_on_opposite_sides_of_0_carry_a_warning() -> None:
    above, across = np.linspace(0.01, 0.15, 200), np.linspace(-0.05, 0.05, 200)
    for read, sides in (
        ((above, -above, across), "IPS above and SNIPS below"),
        ((-above, above, above), "SNIPS and DR above and IPS below"),
        ((above, across, -above), "IPS above and DR below"),
    ):
        verdict, warning = _verdict(*read)
        assert verdict == "unreadable" and warning == _opposite(sides)
        # From a handful of rewards right probabilities give opposite sides too
        assert _verdict(*read, rewarded=10) == ("cannot_tell", "")


def _opposite(sides: str) -> str:
    return (
        f"the difference intervals lie on opposite sides of 0, {sides}. Either a policy's "
        "probabilities are too high or too low, or its templates were hardly ever sent somewhere: "
        "check propensity, target_prob and current_prob, then the mean weights of the segments"
    )


def test_a_factor_on_the_targets_weights_does_not_turn_the_verdict() -> None:
    # Action 1 is opened a tenth more often than action 0, and the target's column is written a
    # fifth too low: IPS alone says that the target is worse
    logged = _two_policies(8_000, 0.02)
    without = replace(logged, q_logged=None, q_target=None, q_current=None)
    assert est.evaluate(without)["verdict"] == "target_better"
    out: Any = est.evaluate(replace(without, weight=0.8 * logged.weight))
    assert out["estimates"]["IPS"]["difference"]["ci_high"] < 0
    assert out["estimates"]["SNIPS"]["difference"]["ci_low"] > 0
    assert out["verdict"] == "unreadable"
    assert out["warning"].split("; ")[0] == _opposite("SNIPS above and IPS below")


def _hidden(got: int, active: int, usual: float = 0.0) -> est.Logged:
    """One round each of 1,500 new users, who get the same from both policies, and of ``active``
    ones, of whom ``got`` got the target's action, at a propensity of 0.02, and gave a reward of
    about 1. The current policy wrote the log, the other active users gave about ``usual`` and the
    new ones about 0, and no two rewards are equal. One of the new users has a propensity of
    0.001."""
    users = 1_500 + active
    new, sent = np.arange(users) < 1_500, np.arange(users) >= users - got
    noise = np.random.default_rng(0).normal(0, 0.01, users)
    return est.Logged(
        np.where(sent, 1.0, np.where(new, 0.0, usual)) + noise,
        np.where(new, 1.0, 50.0 * sent),
        None,
        None,
        np.arange(users),
        current_weight=np.ones(users),
        segment=np.where(new, "new", "active"),
        propensity=np.where(np.arange(users) == 0, 0.001, np.where(sent, 0.02, 0.98)),
    )


def _swapped(logged: est.Logged) -> est.Logged:
    """``logged`` with the two policies in each other's place."""
    assert logged.current_weight is not None
    return replace(logged, weight=logged.current_weight, current_weight=logged.weight)


def _leans(side: int) -> str:
    to = {1: "target_better", -1: "target_worse", 0: "neither side"}[side]
    return f"too little log for a verdict; it leans to {to}. "


def _reason(size: int, policy: str, shown: str, side: int, longer: str) -> str:
    return (
        f"{_leans(side)}Send the templates in which the policies differ more often, or log "
        f"{longer} times as much; with rewards of different sizes it can take far more. Now it "
        f"holds about {size} pushes in which the two policies differ, where 50 are needed. Least "
        f"shown is the {policy} policy in segment active, by about {shown} pushes"
    )


def test_a_policy_that_the_log_hardly_shows_gives_no_direction() -> None:
    # The target's weight is 50 in k of 50 k active rounds and else 0, the current policy's 1: the
    # rounds in which they differ count as 2 * 49 k * 98 k / (49 k + 49^2 k) = 3.92 k, 51 for 13
    out: Any = est.evaluate(_hidden(13, 650), samples=200)
    assert out["verdict"] == "target_better" and "reason" not in out and "warning" not in out
    assert est.evaluate(_swapped(_hidden(13, 650)), samples=200)["verdict"] == "target_worse"
    logged = _hidden(12, 600)
    for x, policy, side in ((logged, "target", 1), (_swapped(logged), "current", -1)):
        out = est.evaluate(x, samples=200)
        differences = [out["estimates"][name]["difference"] for name in ("IPS", "SNIPS")]
        assert all(d["ci_low"] > 0 or d["ci_high"] < 0 for d in differences)
        assert out["verdict"] == "cannot_tell" and "warning" not in out
        assert out["reason"] == _reason(47, policy, "12 of 600", side, "about 1.3")
        # The reason stands right after the verdict
        assert list(out)[:2] == ["verdict", "reason"]
    # With rewards of one size the reason adds nothing to the number
    ones = est.evaluate(replace(logged, reward=logged.reward.round()), samples=200)
    assert "or log about 1.3 times as much. Now it holds" in str(ones["reason"])
    # Without segments the reason names none
    out = est.evaluate(replace(logged, segment=None), samples=200)
    assert out["verdict"] == "cannot_tell" and "Least shown" not in out["reason"]


def test_the_reason_names_the_segment_that_shows_a_policy_least() -> None:
    # Of the 600 active users 300 are in segment b, and 2 of the 12 who got the target's action
    logged, active = _hidden(12, 600), np.arange(2_100) - 1_500
    b = ((active >= 0) & (active < 298)) | (active >= 598)
    logged = replace(logged, segment=np.where(b, "b", np.where(active < 0, "new", "a")))
    out: Any = est.evaluate(logged, samples=200)
    assert out["reason"] == _reason(47, "target", "2 of 300", 1, "about 1.3").replace("active", "b")


def test_an_action_that_was_never_logged_gives_no_direction() -> None:
    # None of 200 active users got the target's action, where 4 are expected: every weight that is
    # left is 0 or 1, and both differences lie below 0 by what the active users gave
    logged = _hidden(0, 200, 0.5)
    for x, policy in ((logged, "target"), (_swapped(logged), "current")):
        out: Any = est.evaluate(x, samples=200)
        for name in ("IPS", "SNIPS"):
            difference = out["estimates"][name]["difference"]
            assert difference["ci_high"] < 0 if policy == "target" else difference["ci_low"] > 0
        assert out["verdict"] == "cannot_tell" and "warning" not in out
        side = -1 if policy == "target" else 1
        assert out["reason"] == _reason(0, policy, "0 of 200", side, "more than 100")


def test_the_rounds_of_a_user_that_depend_on_each_other_count_once() -> None:
    # 40 users of 4 rounds, a weight of 2 or 0 beside the current policy's 1. Drawn for each round
    # the 160 rounds count as they are, and drawn once per user and kept as the 40 users
    for sent, size in (([2] * 40, 160), ([4] * 20 + [0] * 20, 40)):
        data = _users(sent, 0.5, 4).clusters()
        assert data.current is not None
        assert est._apart(data, data.current) == pytest.approx((size, 0))


def _rewarded(rounds: int, value: est.FloatArray, other: float) -> est.Logged:
    """400 users with one round each, half of whom got the target's action and half the current
    policy's, at a propensity of 1/2. The first ``rounds`` have a reward of ``value`` and the others
    of ``other``."""
    sent = np.arange(400) < 200
    reward = np.where(np.arange(400) < rounds, value, other)
    target, current = np.where(sent, 2.0, 0.0), np.where(sent, 0.0, 2.0)
    return est.Logged(reward, target, None, None, np.arange(400), current_weight=current)


def test_a_handful_of_rewards_gives_no_direction() -> None:
    ones, amounts = np.ones(400), np.random.default_rng(0).uniform(20, 30, 400)
    about = "About 1.3 times as much log would hold enough"
    sizes = f"{about}; with rewards of different sizes it can take far more"
    # Rewards of 0 and 1, amounts that are mostly 0, and rewards that are nearly always 1, whose IPS
    # leaves the question open
    for value, other, verdict, step in (
        (ones, 0.0, "target_better", about),
        (amounts, 0.0, "target_better", sizes),
        (0 * ones, 1.0, "cannot_tell", about),
    ):
        out: Any = est.evaluate(_rewarded(20, value, other))
        assert out["verdict"] == verdict
        assert "lacks" not in out
        out = est.evaluate(_rewarded(19, value, other))
        if verdict == "target_better":
            differences = [out["estimates"][name]["difference"] for name in ("IPS", "SNIPS")]
            assert all(d["ci_low"] > 0 for d in differences)
        assert out["verdict"] == "cannot_tell" and "warning" not in out
        side = 1 if verdict == "target_better" else 0
        assert out["reason"] == (
            f"{_leans(side)}{step}. Now it holds about 19 rewards other than {other:g} where the "
            "two policies differ, and 20 are needed"
        )
        assert out["lacks"] == {"rewards": {"count": pytest.approx(19), "needed": 20}}
    # Two rewards on a weight of 4 beside one of 2 count as 2.7, and the text names no more than 2
    logged = _rewarded(2, ones, 0.0)
    sent = np.arange(400) < 100
    current = np.where(np.arange(400) < 200, 0.0, 2.0)
    logged = replace(logged, weight=np.where(sent, 4.0, 0.0), current_weight=current)
    data = logged.clusters()
    assert data.current is not None
    assert est._apart(data, data.current) == pytest.approx((800 / 3, 8 / 3))
    out = est.evaluate(logged)
    assert "About 12 times as much log would hold enough. Now it holds about 2 " in out["reason"]
    # Of rewards that come equally often the lowest is left out, here one of 400 that all differ
    logged = _rewarded(19, ones, 0.0)
    logged = replace(logged, reward=logged.reward + np.random.default_rng(1).normal(0, 0.01, 400))
    assert est.evaluate(logged)["verdict"] == "target_better"
    data = logged.clusters()
    assert data.current is not None
    assert data.usual == logged.reward.min()
    assert est._apart(data, data.current) == pytest.approx((400, 399))


def _amounts(large: float) -> est.Logged:
    """1,000 users with one round each, 200 of whom got the target's action, at a propensity of 0.2,
    and 800 the current policy's. 10 of the 200 and 160 of the 800 bought something, all for 1 but
    for 20 of the 160, who paid ``large``."""
    sent = np.arange(1_000) < 200
    reward = np.zeros(1_000)
    reward[:10] = reward[200:340] = 1
    reward[340:360] = large
    target, current = np.where(sent, 5.0, 0.0), np.where(sent, 0.0, 1.25)
    return est.Logged(reward, target, None, None, np.arange(1_000), current_weight=current)


def _equal(logged: est.Logged) -> float:
    data = logged.clusters()
    assert data.current is not None
    return est._equal_rewards(data, data.current)


def test_a_few_large_rewards_give_no_direction_against_the_policy_shown_less() -> None:
    # With 11 for a large one the rewards count as 18.4 equal ones, with 10 as 21.0. Their number
    # is 80 for D112's rule, whatever they paid
    assert _equal(_amounts(11.0)) == pytest.approx(
        (10 * 5 + 1.25 * 360) ** 2 / (10 * 25 + 1.25**2 * 2_560) * 370**2 / 2_570 / 170
    )
    for large, reason in ((1.0, False), (10.0, False), (11.0, True)):
        logged = _amounts(large)
        for x, verdict in ((logged, "target_worse"), (_swapped(logged), "target_better")):
            out: Any = est.evaluate(x)
            for name in ("IPS", "SNIPS"):
                difference = out["estimates"][name]["difference"]
                ends = difference["ci_low"], difference["ci_high"]
                assert max(ends) < 0 if verdict == "target_worse" else min(ends) > 0
            assert "warning" not in out and ("reason" in out) is reason
            assert out["verdict"] == ("cannot_tell" if reason else verdict)
            if reason:
                assert out["reason"] == (
                    f"{_leans(-1 if verdict == 'target_worse' else 1)}It takes at least 1.4 times "
                    "as much log, and often far more. Now its rewards count by size as about 18 "
                    "equal ones, where 20 are needed"
                )


def test_the_reason_names_the_count_furthest_from_enough_and_lacks_gives_all() -> None:
    # 12 purchases, two of them far above the rest. All are the current policy's, whose weights are
    # the smaller ones, so they count as 5, and by size as fewer
    reward = np.where(np.arange(1_000) >= 988, 1.0, 0.0)
    reward[998:] = 9
    logged = replace(_amounts(1.0), reward=reward)
    out: Any = est.evaluate(logged)
    equal = _equal(logged)
    assert equal < 4
    assert out["reason"] == (
        f"{_leans(-1)}It takes at least {25 / equal:.0f} times as much log, and often far more. "
        f"Now its rewards count by size as about {equal:.0f} equal ones, where 20 are needed"
    )
    assert out["lacks"] == {
        "rewards": {"count": pytest.approx(4.8), "needed": 20},
        "rewards_by_size": {"count": pytest.approx(equal), "needed": 20},
    }
    assert list(out)[:3] == ["verdict", "reason", "lacks"]


@pytest.mark.parametrize(
    ("large", "alike", "pushes", "step"),
    [
        (True, False, True, "log at least 5 times as much, and often far more"),
        (True, False, False, "It takes at least 5 times as much log, and often far more"),
        (False, False, True, "log about 5 times as much; with rewards of different sizes it can"),
        (False, True, True, "log about 5 times as much"),
    ],
)
def test_the_length_is_the_least_where_large_rewards_stop_the_direction(
    large: bool, alike: bool, pushes: bool, step: str
) -> None:
    # Four times what the counts ask for, and a quarter more
    said = est._step(4, pushes, large, alike)
    assert step in said and ("Send the templates" in said) is pushes
    assert ("far more" in said) is not alike


def test_a_reward_that_holds_costs_is_told_to_put_them_into_cost() -> None:
    logged = _amounts(20.0)
    cost = np.where(np.arange(1_000) % 3 == 0, 0.01, 0.02)
    out: Any = est.evaluate(replace(logged, reward=logged.reward - cost))
    assert out["verdict"] == "cannot_tell"
    assert out["reason"] == (
        "no verdict yet; it leans to target_worse. Take the cost of the pushes out of reward and "
        "put it into cost. Now most pushes have a reward below 0, -0.02 most often, which hides "
        "how few purchases there are"
    )
    # In their own column, or the same for every push, they hide nothing
    same = np.full(1_000, 0.02)
    for x in (replace(logged, cost=cost), replace(logged, reward=logged.reward - same)):
        out = est.evaluate(x)
        assert "Now its rewards count by size as" in out["reason"]
        assert "the cost of the pushes" not in out["reason"]


@pytest.mark.parametrize("large", [1.0, 20.0])
def test_a_cost_in_its_column_and_in_reward_has_a_note(large: float) -> None:
    logged = _amounts(large)
    cost = np.where(np.arange(1_000) % 3 == 0, 0.01, 0.02)
    twice = replace(logged, reward=logged.reward - cost, cost=cost)
    said = (
        "the most common reward is -0.02, so reward was most likely already less the cost, which "
        "is now taken off twice: add the cost back to reward"
    )
    out: Any = est.evaluate(twice)
    # The note stands beside a direction and beside none, and the reason asks for no column
    assert out["note"] == said
    assert out["verdict"] == ("target_worse" if large == 1 else "cannot_tell")
    assert ("reason" in out) is (large > 1) and "into cost" not in out.get("reason", "")
    # Beside a warning, and without a current policy
    few: Any = est.evaluate(replace(twice, cluster=np.arange(1_000) % 49))
    assert few["verdict"] == "unreadable" and few["note"] == said
    assert est.evaluate(replace(twice, current_weight=None))["note"] == said
    # The cost in one of the two places alone brings none
    for x in (replace(logged, cost=cost), replace(twice, cost=None)):
        assert "note" not in est.evaluate(x)


def test_refunds_are_not_taken_for_costs() -> None:
    logged = _amounts(20.0)
    # 60 of the 160 purchases of the current policy's pushes were paid back later
    some = np.where((np.arange(1_000) >= 280) & (np.arange(1_000) < 340), -1.0, logged.reward)
    # All but the large ones were, so that most rewards lie below 0 and most pushes have none
    most = np.where((np.arange(1_000) >= 200) & (np.arange(1_000) < 340), -0.1, logged.reward)
    for reward, unsure in ((some, False), (most, True)):
        out: Any = est.evaluate(replace(logged, reward=reward))
        assert out["verdict"] == "cannot_tell" and "rewards_by_size" in out["lacks"]
        assert "Take the cost" not in out["reason"] and "hides" not in out["reason"]
        assert ("If reward holds the cost of the pushes, take it out" in out["reason"]) is unsure
    # Rewards with noise lie below 0 in half of the pushes, and no two are equal
    noise = np.random.default_rng(0).normal(0, 1e-3, 1_000) - 1e-3
    out = est.evaluate(replace(logged, reward=logged.reward + noise))
    assert "Take the cost" not in out.get("reason", "")


@pytest.mark.parametrize(
    ("row", "verdict"),
    [
        (0, "target_better"),
        (1, "target_worse"),
        (2, "target_worse"),
        (3, "target_worse"),
        (4, "target_worse"),
        (5, "target_worse"),
        (6, "cannot_tell"),
    ],
)
def test_a_team_with_20_000_users_learns_what_its_policy_earns(row: int, verdict: str) -> None:
    # The logs of D116: revenue, 20% higher and 10% and 20% lower, the last two less the same cost
    # for every push and less one for each template, and policies that are equal
    logs = direction_rates.drawn((7, row, 0, 20_000, 10, 0))
    log, better = logs.get("column", logs["log"])
    cost = direction_rates.TEAMS[row][0]
    assert (log.cost is None) is (cost == "no")
    assert better is {"target_better": True, "target_worse": False}.get(verdict)
    out: Any = est.evaluate(log, samples=200)
    assert out["verdict"] == verdict and "warning" not in out


def test_a_log_with_costs_and_without_a_reward_has_no_direction() -> None:
    logged = replace(_amounts(1.0), reward=np.zeros(1_000), cost=np.full(1_000, 0.01))
    # The target's pushes cost more
    assert logged.cost is not None
    logged = replace(logged, cost=np.where(np.arange(1_000) < 200, 0.02, logged.cost))
    out: Any = est.evaluate(logged)
    assert out["estimates"]["IPS"]["difference"]["ci_high"] < 0
    assert out["verdict"] == "cannot_tell"
    assert out["reason"] == (
        f"{_leans(-1)}More than 100 times as much log would hold enough. Now it holds about 0 "
        "rewards other than 0 where the two policies differ, and 20 are needed"
    )


def test_without_a_rule_that_stops_it_the_reason_gives_the_widest_interval() -> None:
    logged = replace(_two_policies(200, 0.0), q_logged=None, q_target=None, q_current=None)
    out: Any = est.evaluate(logged)
    differences = {k: x["difference"] for k, x in out["estimates"].items()}
    name = max(differences, key=lambda k: differences[k]["ci_high"] - differences[k]["ci_low"])
    low, high = differences[name]["ci_low"], differences[name]["ci_high"]
    assert low < 0 < high and out["verdict"] == "cannot_tell"
    assert out["reason"] == (
        "no verdict; the difference can lie on either side of 0. Its widest interval, that of "
        f"{name}, goes from {low:.3g} to {high:.3g}. Four times as many users would halve it"
    )
    assert "lacks" not in out


def test_a_few_large_rewards_may_speak_for_the_policy_shown_less() -> None:
    # 60 of the target's 200 users bought, 6 of them for 30, and 40 of the other 800 for 1
    reward = np.where(np.arange(1_000) < 60, 1.0, 0.0)
    reward[:6], reward[200:240] = 30, 1
    logged = replace(_amounts(1.0), reward=reward)
    assert _equal(logged) < 20
    out: Any = est.evaluate(logged)
    assert out["verdict"] == "target_better" and "reason" not in out


def test_rewards_of_a_single_size_are_counted_and_not_weighed() -> None:
    # 60 rewards from 10 users who got the current policy's action. By size they would count as 10
    user = np.where(np.arange(1_000) >= 940, 940 + np.arange(1_000) % 10, np.arange(1_000))
    logged = replace(_amounts(1.0), reward=(user >= 940).astype(np.float64), cluster=user)
    assert _equal(logged) == np.inf
    out: Any = est.evaluate(logged)
    assert out["verdict"] == "target_worse" and "reason" not in out


def test_the_estimates_are_of_the_reward_less_the_cost() -> None:
    logged = replace(_two_policies(300, 0.1), segment=np.arange(1_500) % 2)
    cost = np.random.default_rng(0).uniform(0, 0.2, len(logged.reward))
    column: Any = est.evaluate(replace(logged, cost=cost))
    taken_off: Any = est.evaluate(replace(logged, reward=logged.reward - cost))
    # The output says how much it took off, so that costs taken off twice are seen
    assert column.pop("cost_per_push") == pytest.approx(cost.mean())
    assert column == taken_off
    alone: Any = est.evaluate(
        replace(logged, cost=cost, current_weight=None, q_current=None), samples=200
    )
    assert alone["cost_per_push"] == pytest.approx(cost.mean())
    assert set(column["estimates"]) == set(est.ESTIMATORS)
    assert column["estimates"] != est.evaluate(logged)["estimates"]


def test_a_cost_does_not_enter_the_counts_of_the_rewards() -> None:
    # Two costs, which would give every push a reward of its own
    cost = np.where(np.arange(1_000) % 3 == 0, 0.01, 0.02)
    logged = _amounts(10.0)
    data, plain = replace(logged, cost=cost).clusters(), logged.clusters()
    assert data.current is not None and plain.current is not None
    assert est._apart(data, data.current) == est._apart(plain, plain.current)
    # With two pushes to a user the rewards of both count together, and their costs still do not
    for user in (logged.cluster, np.arange(1_000) // 2):
        x = replace(logged, cluster=user)
        assert _equal(replace(x, cost=cost)) == pytest.approx(_equal(x))
    out: Any = est.evaluate(replace(logged, cost=cost))
    assert out["verdict"] == "target_worse"
    # Taken off the reward before, they hide the 170 purchases among 1,000 rewards
    assert _equal(replace(logged, reward=logged.reward - cost)) < 10 < 20 < _equal(logged)
    # A handful of purchases stays one
    few = replace(_rewarded(19, np.ones(400), 0.0), cost=cost[:400])
    out = est.evaluate(few)
    assert out["verdict"] == "cannot_tell" and "about 19" in out["reason"]


def test_the_error_of_a_mean_weight_does_not_depend_on_the_rewards() -> None:
    # Without propensities the least error comes from the largest weight, 5 here, for amounts too
    ones, amounts = (est.evaluate(_amounts(large)) for large in (1.0, 1_000.0))
    for name in ("mean_weight", "current_mean_weight"):
        assert ones[name] == amounts[name]


def test_large_rewards_of_one_user_count_together() -> None:
    # The 20 large ones come from two users with 10 rounds each
    logged = _amounts(10.0)
    user = np.where(logged.reward == 10, 340 + np.arange(1_000) % 2, np.arange(1_000))
    squares = 10 * 25 + 1.25**2 * (140 + 2 * 100**2)
    assert _equal(replace(logged, cluster=user)) == pytest.approx(
        (10 * 5 + 1.25 * 340) ** 2 / squares * 350**2 / 2_150 / 170
    )


def test_the_verdict_is_unreadable_with_a_warning() -> None:
    # Both differences lie above 0, but 40 users carry a warning
    out: Any = est.evaluate(_two_policies(40, 0.3))
    assert all(out["estimates"][name]["difference"]["ci_low"] > 0 for name in ("IPS", "DR"))
    assert out["warning"].startswith("40 clusters: ") and out["inconclusive"] is False
    assert out["verdict"] == "unreadable"


def test_the_verdict_does_not_rest_on_dm() -> None:
    # A model that predicts 0.2 too much everywhere puts DM above the three estimators that weight
    # the rounds, which agree, so the estimate is inconclusive and the verdict still read
    logged = _two_policies(500, 0.1)
    assert logged.q_logged is not None and logged.q_target is not None
    assert logged.q_current is not None
    high = logged.q_target + 0.2
    out: Any = est.evaluate(
        replace(
            logged, q_logged=logged.q_logged + 0.2, q_target=high, q_current=logged.q_current + 0.2
        )
    )
    dm = out["estimates"]["DM"]["ci_low"]
    assert all(dm > out["estimates"][name]["ci_high"] for name in ("IPS", "SNIPS", "DR"))
    assert out["inconclusive"] is True and "warning" not in out
    assert out["verdict"] == "target_better"
    # Predictions for the target alone that do not come from the model of q_logged move DR too
    out = est.evaluate(replace(logged, q_target=high))
    assert out["warning"].startswith("the intervals of IPS, SNIPS and DR for the target policy ")
    assert out["verdict"] == "unreadable"


def _off(target: bool, current: bool) -> est.Logged:
    """``_two_policies`` with a policy's probability written as 1 in every row, which gives each
    round a weight of 3, for the target, the current policy or both."""
    logged = _two_policies(500, 0.1)
    three = np.full(len(logged.reward), 3.0)
    if target:
        logged = replace(logged, weight=three)
    return replace(logged, current_weight=three) if current else logged


def _disagree(policy: str, column: str, names: str) -> str:
    return (
        f"the intervals of {names} for the {policy} policy do not all overlap: its mean weight is "
        f"3, and it is about 1 when propensity and {column} are right and the logging policy could "
        f"pick every action of the {policy} policy"
    )


def _away(policy: str, groups: str) -> str:
    return (
        f"the mean weight of the {policy} policy should be about 1 and is {groups}. Look up the "
        f"probability the sender used there for propensity, and check {policy}_prob"
    )


def test_estimators_that_disagree_for_either_policy_carry_a_warning() -> None:
    target, current = ("target", "target_prob"), ("current", "current_prob")
    # A weight of 3 in every round is never below the other policy's, so ``_too_few`` holds, and
    # where IPS then lies on the other side of 0 no warning says so
    for off, policies in (
        ((True, False), [target]),
        ((False, True), [current]),
        ((True, True), [target, current]),
    ):
        logged = _off(*off)
        out: Any = est.evaluate(logged)
        # Two policies with the same weight in every round carry the warning for that too
        same = "0 clusters with different weights: difference intervals over fewer than 50 such "
        narrow = "clusters can be too narrow. Log more users, or compare policies that differ for "
        prefix = f"{same}{narrow}more of them; " if all(off) else ""
        found = "; ".join(_disagree(*p, "IPS, SNIPS and DR") for p in policies)
        # A mean weight of 3 lies away from 1 too
        three = "3 on the whole log (2,500 pushes, 500 users)"
        away = "".join("; " + _away(policy, three) for policy, _ in policies)
        assert out["warning"] == prefix + found + away and "reason" not in out
        assert out["verdict"] == "unreadable"
        # Without an outcome model IPS and SNIPS alone are compared
        without = replace(logged, q_logged=None, q_target=None, q_current=None)
        out = est.evaluate(without)
        found = "; ".join(_disagree(*p, "IPS and SNIPS") for p in policies)
        assert out["warning"] == prefix + found + away
        assert out["verdict"] == "unreadable"
    # The target alone gets the same warning, and no verdict
    alone = replace(_off(True, False), current_weight=None, q_current=None)
    out = est.evaluate(alone)
    assert out["warning"] == _disagree(*target, "IPS, SNIPS and DR") + "; " + _away("target", three)
    assert "verdict" not in out
    # Weights that are right give none
    assert "warning" not in est.evaluate(_off(False, False))


def test_the_intervals_compared_are_95_percent_and_those_of_all_three() -> None:
    # Resamples of the current policy in which IPS is spread evenly over 0 to 1, SNIPS over the
    # same moved up by ``shift`` and DR halfway between them. From 0.95 on, the 95% intervals of IPS
    # and SNIPS do not overlap; at 0.93 the 90% intervals do not either, at 0.97 the 99% ones do
    logged, even = _two_policies(500, 0.0), np.linspace(0, 1, 1_001)
    columns = {name: i for i, name in enumerate(est.ESTIMATORS)}
    boot = np.repeat(even[:, None], len(columns) + 1, axis=1)
    for shift, disagree in ((0.93, False), (0.97, True)):
        current = boot.copy()
        current[:, columns["SNIPS"]] += shift
        current[:, columns["DR"]] += shift / 2
        out: Any = est.summarize(logged, boot, current)
        assert ("IPS, SNIPS and DR for the current policy" in out.get("warning", "")) == disagree
        assert (out["verdict"] == "unreadable") == disagree


def test_ips_and_dr_are_compared_when_snips_has_no_interval() -> None:
    # A weight of 3 in every round but in one resample, whose weights sum to 0 and leave SNIPS
    # without an interval: IPS lies above DR for the current policy
    logged = _off(False, True)
    current = logged.current()
    assert current is not None
    boot, draws = est.bootstrap(logged, 200, 0), est.bootstrap(current, 200, 0)
    draws[0, est.ESTIMATORS.index("SNIPS")] = np.nan
    out: Any = est.summarize(logged, boot, draws)
    assert out["estimates"]["SNIPS"]["ci_low"] is None
    first, away, last = out["warning"].split("; ")
    assert first == _disagree("current", "current_prob", "IPS and DR")
    assert away == _away("current", "3 on the whole log (2,500 pushes, 500 users)")
    assert last.startswith("SNIPS has no value in 1 of 200 resamples")


def _width(out: Any, name: str) -> float:
    difference = out["estimates"][name]["difference"]
    return float(difference["ci_high"] - difference["ci_low"])


def test_q_logged_stands_for_q_current_when_the_current_policy_wrote_the_log() -> None:
    # 2,000 users of two segments with five rounds each, three templates logged with
    # probabilities 0.5, 0.25 and 0.25 and an outcome model that is right. The target sends each
    # segment its best template
    rng = np.random.default_rng(0)
    b, rate = np.array([0.5, 0.25, 0.25]), np.array([[0.1, 0.2, 0.1], [0.2, 0.2, 0.35]])
    user = np.repeat(np.arange(2_000), 5)
    segment, a = user % 2, rng.choice(3, len(user), p=b)
    best, mean = 1 + segment, rate[segment, a]
    opened = (rng.random(len(user)) < mean).astype(float)
    logged = est.Logged(
        opened,
        (a == best) / b[a],
        mean,
        rate[segment, best],
        user,
        current_weight=np.ones(len(user)),
        q_current=(rate @ b)[segment],
    )
    exact: Any = est.evaluate(logged)
    standing: Any = est.evaluate(replace(logged, q_current=mean))
    assert exact["verdict"] == standing["verdict"] == "target_better"
    assert _width(standing, "DR") == pytest.approx(_width(exact, "DR"), rel=0.01)
    # DR of the current policy is then the mean reward, as IPS and SNIPS are
    for name in ("IPS", "SNIPS", "DR"):
        assert standing["estimates"][name]["current"] == pytest.approx(opened.mean())
    # A reward that the template decides but for a little noise: the interval grows
    steady = replace(logged, reward=mean + rng.normal(0, 0.02, len(user)))
    exact, standing = est.evaluate(steady), est.evaluate(replace(steady, q_current=mean))
    assert _width(standing, "DR") > 1.3 * _width(exact, "DR")
    # A target that differs from the current policy for 5% of the users only: the rounds of the
    # others add 0 to the difference with q_current, and noise with q_logged in its place
    changed = user % 20 < 1
    few = replace(
        logged,
        weight=np.where(changed, logged.weight, 1.0),
        q_target=np.where(changed, rate[segment, best], (rate @ b)[segment]),
    )
    exact, standing = est.evaluate(few), est.evaluate(replace(few, q_current=mean))
    assert _width(standing, "DR") > 1.02 * _width(exact, "DR")
    # A current policy that sends template 0 to everyone did not write the log: DR is then off by
    # the mean prediction for the logged templates less that for template 0
    always = replace(logged, current_weight=(a == 0) / b[a], q_current=rate[segment, 0])
    exact, standing = est.evaluate(always), est.evaluate(replace(always, q_current=mean))
    off = standing["estimates"]["DR"]["current"] - exact["estimates"]["DR"]["current"]
    assert off == pytest.approx((mean - rate[segment, 0]).mean()) and off > 0.02


def _users(
    sent: list[int],
    propensity: float,
    rounds: int = 1,
    segment: list[str] | None = None,
) -> est.Logged:
    """Users of ``rounds`` rounds each, all with ``propensity`` written: user u got the action that
    the target always picks in its first ``sent[u]`` rounds and another action in the others. The
    current policy wrote the log and every reward is 0."""
    user = np.repeat(np.arange(len(sent)), rounds)
    got = np.tile(np.arange(rounds), len(sent)) < np.repeat(sent, rounds)
    return est.Logged(
        np.zeros(len(user)),
        got / propensity,
        None,
        None,
        user,
        current_weight=np.ones(len(user)),
        segment=None if segment is None else np.repeat(segment, rounds),
        propensity=np.full(len(user), propensity),
    )


def _far(logged: est.Logged) -> bool:
    out: Any = est.evaluate(logged, samples=100)
    return "the mean weight of the target policy should" in out.get("warning", "")


def test_a_mean_weight_more_than_5_errors_from_1_carries_a_warning() -> None:
    # 400 users with one round each and a propensity of 1/2: the least error of the mean weight is
    # that of independent rounds, sqrt(400 * (2 - 1)) / 400 = 0.05, and the error of k rounds with a
    # weight of 2 is smaller. 150 of them give a mean weight of 0.75, 5 errors below 1
    assert not _far(_users([1] * 150 + [0] * 250, 0.5))
    logged = _users([1] * 149 + [0] * 251, 0.5)
    out: Any = est.evaluate(logged, samples=100)
    away = _away("target", "0.745 on the whole log (400 pushes, 400 users)")
    assert out["verdict"] == "unreadable" and away in out["warning"].split("; ")
    # The two policies change places
    assert logged.current_weight is not None
    swapped = replace(logged, weight=logged.current_weight, current_weight=logged.weight)
    out = est.evaluate(swapped, samples=100)
    assert away.replace("target", "current") in out["warning"].split("; ")
    # Without a current policy too
    out = est.evaluate(replace(logged, current_weight=None), samples=100)
    assert out["warning"].split("; ")[-1] == away
    # And above 1
    assert not _far(_users([1] * 250 + [0] * 150, 0.5))
    assert _far(_users([1] * 251 + [0] * 149, 0.5))


def test_the_error_of_a_mean_weight_adds_up_the_rounds_of_a_user() -> None:
    # An action drawn once per user and kept for 50 rounds: 36 of 60 users got it at a propensity of
    # 0.4, 3.2 standard deviations above 24, and 22 if each round had been drawn on its own
    assert not _far(_users([50] * 36 + [0] * 24, 0.4, 50))
    # As many rounds spread over all users
    assert _far(_users([30] * 60, 0.4, 50))


def test_a_rare_action_does_not_put_the_mean_weight_away_from_1() -> None:
    # One round where 8 are expected, 2.5 standard deviations below. The sums per user alone would
    # put it 7 below, since almost all of them are equal
    assert not _far(_users([1] + [0] * 399, 0.02))
    # Without propensities the largest weight gives the least error
    assert not _far(replace(_users([1] + [0] * 399, 0.02), propensity=None))


def test_a_mean_weight_that_probabilities_rounded_in_the_file_move_carries_no_warning() -> None:
    # The sender always picks this action, so its weight has no error; written with 4 digits it
    # moves the mean weight by 0.0005, and by 0.002 where a digit is wrong
    always = _users([1] * 400, 1.0)
    assert not _far(replace(always, weight=np.full(400, 0.9995)))
    assert _far(replace(always, weight=np.full(400, 0.998)))


def test_equal_weights_of_users_with_different_numbers_of_rounds_have_no_error() -> None:
    # A policy's probability written as 1 in every row gives every round the weight 1 / 0.3, also of
    # the user who has 300 of the 359 rounds
    user = np.repeat(np.arange(60), [300] + [1] * 59)
    propensity, zeros = np.full(len(user), 0.3), np.zeros(len(user))
    assert _far(est.Logged(zeros, 1 / propensity, None, None, user, propensity=propensity))


def test_the_output_gives_the_distance_from_1_beyond_which_a_mean_weight_warns() -> None:
    # 8 rounds a user and a propensity of 1/4 everywhere. In segment "kept" 40 users got the
    # target's action in every round and 60 in none, and the 200 of "drawn" got it in 2 of 8
    sent, segment = [8] * 40 + [0] * 60 + [2] * 200, ["kept"] * 100 + ["drawn"] * 200
    logged = _users(sent, 0.25, 8, segment)
    # The current policy always picks the action too, but its weights are spread over the rounds
    current = np.tile([4.0, 0, 0, 0], 2 * 300)
    out: Any = est.evaluate(replace(logged, current_weight=current), samples=100)
    n = 8 * 300
    # On the whole log the weights summed per user: 32 or 0 in "kept", 8 in "drawn"
    mean = (40 * 32 + 200 * 8) / n
    between = 40 * (32 - 8 * mean) ** 2 + 60 * (8 * mean) ** 2 + 200 * (8 - 8 * mean) ** 2
    own = 16 * (40 * 8 + 200 * 2) - n * mean**2
    effect = between / own
    assert effect > 1
    beyond = 5 * np.sqrt(max(between, effect * n * 3)) / n
    assert out["mean_weight"]["warns_beyond"] == pytest.approx(beyond)
    # In "kept" the sums per user decide: a mean weight of 1.6, 12.8 of 8 rounds
    kept, drawn = out["segments"]["kept"], out["segments"]["drawn"]
    spread = 40 * 19.2**2 + 60 * 12.8**2
    assert spread > effect * 800 * 3
    assert kept["warns_beyond"] == pytest.approx(5 * np.sqrt(spread) / 800)
    # In "drawn" all users have the same sum, so the lowest propensity and the design effect decide
    assert drawn["warns_beyond"] == pytest.approx(5 * np.sqrt(effect * 3 / 1_600))
    # The current policy has its own design effect, here the least, 1
    for x, rounds in ((out, n), (kept, 800), (drawn, 1_600)):
        found = x["current_mean_weight"]["warns_beyond"] if x is out else x["current_warns_beyond"]
        assert found == pytest.approx(5 * np.sqrt(3 / rounds))
    # An error of 0 leaves the allowance for rounded probabilities
    out = est.evaluate(_users([1] * 400, 1.0), samples=100)
    assert out["mean_weight"]["warns_beyond"] == est.ROUNDING


def test_a_low_propensity_anywhere_widens_the_distance_and_the_output_shows_it() -> None:
    # 60 users of 4 rounds never got the action, at a propensity of 1/2 elsewhere
    sent, segment = [2] * 1_000 + [0] * 60, ["others"] * 1_000 + ["vip"] * 60
    logged = _users(sent, 0.5, 4, segment)
    out: Any = est.evaluate(logged, samples=100)
    assert out["segments"]["vip"]["warns_beyond"] == pytest.approx(5 * np.sqrt(1 / 240))
    # One round of another action with a propensity of 0.01, which carries no weight, hides it: a
    # distance of 1 or more says that not even an action never logged would warn
    assert logged.propensity is not None and logged.weight[3] == 0
    rare = np.where(np.arange(len(logged.reward)) == 3, 0.01, logged.propensity)
    out = est.evaluate(replace(logged, propensity=rare), samples=100)
    assert "warning" not in out and out["segments"]["vip"]["mean_weight"] == 0
    assert out["segments"]["vip"]["warns_beyond"] == pytest.approx(5 * np.sqrt(99 / 240))


def test_above_1_a_low_propensity_of_another_action_does_not_widen_the_distance() -> None:
    # 1,000 users got the target's action in 2 of 4 rounds at a propensity of 1/2, and a round of
    # another action has 0.01. An action never logged cannot make the mean weight too high, so above
    # 1 the weights give their own variance: a round's weight, 2 f with a factor f on target_prob
    # or 0, has a variance of 2 f - 1 where its mean is 1
    logged = _users([2] * 1_000, 0.5, 4, ["new"] * 500 + ["casual"] * 500)
    rare = np.where(np.arange(4_000) == 3, 0.01, 0.5)
    for factor, far in ((1.1, True), (0.9, False)):
        off = replace(logged, weight=factor * logged.weight, propensity=rare)
        assert off.current_weight is not None
        out: Any = est.evaluate(off, samples=100)
        swapped = replace(off, weight=off.current_weight, current_weight=off.weight)
        other: Any = est.evaluate(swapped, samples=100)
        variance = 2 * factor - 1 if far else 99
        for x, policy, prefix in ((out, "target", ""), (other, "current", "current_")):
            beyond = 5 * np.sqrt(variance / 4_000)
            assert x[f"{prefix}mean_weight"]["warns_beyond"] == pytest.approx(beyond)
            for segment in x["segments"].values():
                beyond = 5 * np.sqrt(variance / 2_000)
                assert segment[f"{prefix}warns_beyond"] == pytest.approx(beyond)
            away = _away(policy, f"{factor:.4g} on the whole log (4,000 pushes, 1,000 users)")
            assert (away in x.get("warning", "").split("; ")) == far


def _kept(rounds: list[int], got: list[int], propensity: float) -> est.Logged:
    """Users of ``rounds`` rounds each who got the target's action in all of them, at
    ``propensity``, or, where ``got`` is 0, another action. One round of that has 0.001."""
    user = np.repeat(np.arange(len(rounds)), rounds)
    weight = np.repeat(got, rounds) / propensity
    rare = np.where(np.arange(len(user)) == np.argmin(weight), 0.001, propensity)
    ones = np.ones(len(user))
    return est.Logged(0 * ones, weight, None, None, user, ones, propensity=rare)


def test_above_1_users_with_many_rounds_and_one_draw_widen_the_distance() -> None:
    # 150 users with 200 rounds and 1,000 with 5, an action drawn once per user at a propensity of
    # 0.99 and kept: that all of the first got it happens in a fifth of the logs. Ten of the others
    # did not, and the design effect of their rounds alone would put the mean weight 7 errors away
    rounds = [200] * 150 + [5] * 1_000
    logged = _kept(rounds, [1] * 1_140 + [0] * 10, 0.99)
    out: Any = est.evaluate(logged, samples=100)
    n, squares = sum(rounds), sum(x**2 for x in rounds)
    beyond = 5 * np.sqrt(squares * (1 / 0.99 - 1)) / n
    assert out["mean_weight"]["value"] == pytest.approx(34_950 / 0.99 / n)
    assert out["mean_weight"]["warns_beyond"] == pytest.approx(beyond)
    assert "warning" not in out or "mean weight" not in out["warning"]
    # Weights that are all equal do not show whether the draws were kept, and count as if they were
    equal = replace(logged, weight=np.full(n, 1.05))
    out = est.evaluate(equal, samples=100)
    beyond = 5 * np.sqrt(squares * 0.05) / n
    assert out["mean_weight"]["warns_beyond"] == pytest.approx(beyond)


def test_above_1_independent_rounds_of_a_user_do_not_widen_the_distance() -> None:
    # 2,000 users with 1 to 9 rounds, a draw for each at a propensity of 1/2 and the target's column
    # written a tenth too high. Independent rounds have a correlation of 0, though the sums per user
    # vary by chance, and the distance is that of the rounds: a weight of 2.2 or 0 has a variance of
    # about 2.2 - 1 around 1
    rng = np.random.default_rng(110)
    user = np.repeat(np.arange(2_000), rng.integers(1, 10, 2_000))
    weight: est.FloatArray = np.where(rng.random(len(user)) < 0.5, 2.2, 0.0)
    rare = np.where(np.arange(len(user)) == np.argmin(weight), 0.001, 0.5)
    zeros = np.zeros(len(user))
    out: Any = est.evaluate(
        est.Logged(zeros, weight, None, None, user, propensity=rare), samples=100
    )
    assert out["mean_weight"]["value"] > 1
    beyond = 5 * np.sqrt(1.2 / len(user))
    assert out["mean_weight"]["warns_beyond"] == pytest.approx(beyond, rel=0.05)


def test_above_1_the_propensity_of_the_targets_action_gives_the_distance() -> None:
    # 2,000 users with a stated propensity of 1/4, drawn with 0.35, and 500 with 0.01, none of whom
    # got the action: the weights that are in the log do not show the variance of the 500, and the
    # column does
    known = np.repeat([0.25, 0.01], [2_000, 500])
    sent = np.random.default_rng(110).random(2_500) < np.repeat([0.35, 0.0], [2_000, 500])
    logged = est.Logged(
        np.zeros(2_500),
        sent / known,
        None,
        None,
        np.arange(2_500),
        propensity=np.where(sent, known, 1 - known),
        propensity_target=known,
    )
    out: Any = est.evaluate(logged, samples=100)
    assert out["mean_weight"]["value"] > 1
    beyond = 5 * np.sqrt(2_000 * 3 + 500 * 99) / 2_500
    assert out["mean_weight"]["warns_beyond"] == pytest.approx(beyond)


def test_the_distance_is_a_finite_number_for_every_propensity() -> None:
    # 1 / 1e-320 is infinite, and Infinity is no JSON
    logged = _users([1] * 60, 1.0, segment=["new"] * 60)
    tiny = np.where(np.arange(60) == 0, 1e-320, 1.0)
    # The square of the weight 1e250 is infinite too
    heavy = np.where(np.arange(60) == 0, 1e250, 1.0)
    for off in (replace(logged, propensity=tiny), replace(logged, weight=heavy)):
        out: Any = est.evaluate(off, samples=100)
        for x in (out["mean_weight"], out["segments"]["new"]):
            assert 1 < x["warns_beyond"] < np.inf


def _mixed(factor: float) -> est.Logged:
    """4,000 users with one round each. The sender picks three actions with 0.6, 0.3 and 0.1, and
    the target with 0.5, 0.3 and 0.2, written times ``factor``. The current policy wrote the log,
    and the first 500 users are in segment a."""
    a = np.random.default_rng(0).choice(3, 4_000, p=[0.6, 0.3, 0.1])
    p = np.array([0.6, 0.3, 0.1])[a]
    return est.Logged(
        (np.arange(4_000) % 5 == 0).astype(np.float64),
        factor * np.array([0.5, 0.3, 0.2])[a] / p,
        None,
        None,
        np.arange(4_000),
        current_weight=np.ones(4_000),
        segment=np.where(np.arange(4_000) < 500, "a", "b"),
        propensity=p,
    )


def _note(policy: str, means: str, factor: str) -> str:
    return (
        f"the mean weight of the {policy} policy is {means}, and chance does not explain what it "
        "lacks to 1. Either a template that this policy sends is hardly ever in the log, or "
        f"{policy}_prob is too low or propensity too high. To tell, add up {policy}_prob / "
        "propensity over the pushes of each template, divide by the number of all pushes, and put "
        "it beside the share of pushes that the policy gives the template, shares that add up to "
        "1. If one template falls far short, the log lacks it; if all fall short by the same "
        f"factor, about {factor}, check {policy}_prob against the rule of that policy and "
        "propensity against what the sender recorded, since this sum cannot tell which of the two "
        "is off"
    )


def test_a_mean_weight_below_1_that_chance_does_not_explain_has_a_note() -> None:
    right: Any = est.evaluate(_mixed(1.0), samples=200)
    assert "note" not in right and "warning" not in right
    logged = _mixed(0.9)
    out: Any = est.evaluate(logged, samples=200)
    whole, a, b = out["mean_weight"], out["segments"]["a"], out["segments"]["b"]
    # The bound for the action sent with 0.1 is too wide to warn
    assert 1 - whole["value"] < whole["warns_beyond"] and "warning" not in out
    means = f"{whole['value']:.4g} on the whole log and {b['mean_weight']:.4g} in segment b"
    share = f"{whole['value']:.2g}"
    # Segment a lacks as much, and with its 500 users chance can still explain it
    assert 1 - a["mean_weight"] > 0.05
    assert out["note"] == _note("target", means, share)
    assert list(out)[:3] == ["verdict", "reason", "note"]
    # The verdict and everything else are those without the note
    assert out["verdict"] == est.evaluate(replace(logged, weight=logged.weight / 0.9))["verdict"]
    current: Any = est.evaluate(_swapped(logged), samples=200)
    assert current["note"] == _note("current", means, share)
    # Without a current policy there is no verdict, and the note comes last
    alone: Any = est.evaluate(replace(logged, current_weight=None), samples=200)
    assert "verdict" not in alone and list(alone)[-1] == "note" and alone["note"] == out["note"]


def test_the_way_to_tell_that_the_note_gives_tells_a_missing_template_from_a_wrong_column() -> None:
    # Three templates that the target sends with 0.6, 0.32 and 0.08. The target's column is 8% too
    # low, the sender's as much too high, or the sender never picks the third one
    share, rng = np.array([0.6, 0.32, 0.08]), np.random.default_rng(0)
    found = {}
    for cause, sender, factor, high in (
        ("too low", np.array([0.55, 0.3, 0.15]), 0.92, 1.0),
        ("not in the log", np.array([0.65, 0.35, 0.0]), 1.0, 1.0),
        ("too high", np.array([0.55, 0.3, 0.15]), 1.0, 1 / 0.92),
    ):
        a = rng.choice(3, 4_000, p=sender)
        p, column = high * sender[a], factor * share[a]
        ones, reward = np.ones(4_000), (np.arange(4_000) % 5 == 0).astype(np.float64)
        user = np.arange(4_000)
        logged = est.Logged(reward, column / p, None, None, user, ones, propensity=p)
        out: Any = est.evaluate(logged, samples=200)
        assert "To tell, add up target_prob / propensity over the pushes" in out["note"]
        assert "target_prob is too low or propensity too high" in out["note"]
        assert "warning" not in out
        shown = np.bincount(a, weights=column / p, minlength=3) / len(a)
        found[cause] = shown / share
    # All three fall short by the factor, whichever column is off, or one alone does
    assert found["too low"] == pytest.approx(0.92, abs=0.06)
    assert found["too high"] == pytest.approx(0.92, abs=0.06)
    assert found["not in the log"][:2] == pytest.approx(1.0, abs=0.06)
    assert found["not in the log"][2] == 0


def test_a_rare_action_or_a_large_account_explains_a_mean_weight_below_1() -> None:
    logged = replace(_mixed(0.9), segment=None)
    assert "note" in est.evaluate(logged, samples=200)
    # One round with 0.01: that of an action that chance can have left out 4 times
    assert logged.propensity is not None
    propensity = np.where(np.arange(4_000) == 0, 0.01, logged.propensity)
    assert "note" not in est.evaluate(replace(logged, propensity=propensity), samples=200)
    # One user with 2,000 of the rounds, whose own mean weight would pull the mean to itself
    user = np.maximum(np.arange(4_000) - 1_999, 0)
    out: Any = est.evaluate(replace(logged, cluster=user), samples=200)
    assert "note" not in out and "warning" not in out
    # Fewer than 50 users are not judged
    out = est.evaluate(replace(logged, cluster=np.arange(4_000) % 49), samples=200)
    assert "note" not in out and out["warning"].startswith("49 clusters")


def test_a_mean_weight_that_warns_has_no_note() -> None:
    out: Any = est.evaluate(_mixed(0.7), samples=200)
    assert "the mean weight of the target policy should be about 1" in out["warning"]
    assert out["verdict"] == "unreadable" and "note" not in out


def _segments(out: Any) -> dict[str, object]:
    keys = ("rounds", "clusters", "mean_weight")
    return {name: tuple(x[key] for key in keys) for name, x in out["segments"].items()}


def test_segments_show_shares_of_the_log_that_the_mean_weight_hides() -> None:
    # The sender picks the target's action in 4 of 5 rounds for the first 100 users and in 1 of 5
    # for the others, and the file states its share of the log, 1/2, for all
    sent, segment = [4] * 100 + [1] * 100, ["new"] * 100 + ["casual"] * 100
    logged = _users(sent, 0.5, 5, segment)
    out: Any = est.evaluate(logged, samples=100)
    assert out["mean_weight"]["value"] == 1
    assert _segments(out) == {
        "casual": (500, 100, pytest.approx(0.4)),
        "new": (500, 100, pytest.approx(1.6)),
    }
    assert out["segments"]["new"]["current_mean_weight"] == 1
    assert out["warning"] == _away(
        "target",
        "0.4 in segment casual (500 pushes, 100 users) and 1.6 in segment new (500 pushes, 100 "
        "users)",
    )
    assert out["verdict"] == "unreadable"
    # Without the segments nothing else changes, and nothing shows the fault
    without: Any = est.evaluate(replace(logged, segment=None), samples=100)
    assert "warning" not in without and without["verdict"] == "cannot_tell"
    dropped = ("warning", "segments", "verdict", "reason", "lacks")
    whole, part = ({k: v for k, v in x.items() if k not in dropped} for x in (without, out))
    assert whole == part
    # A target alone has no mean weight of a current policy
    out = est.evaluate(replace(logged, current_weight=None), samples=100)
    assert set(out["segments"]["new"]) == {"rounds", "clusters", "mean_weight", "warns_beyond"}


def test_a_segment_that_never_got_the_action_of_a_policy_has_a_mean_weight_of_0() -> None:
    # 1,000 users got the action in half of their rounds and 60 never
    sent, segment = [2] * 1_000 + [0] * 60, ["others"] * 1_000 + ["vip"] * 60
    out: Any = est.evaluate(_users(sent, 0.5, 4, segment), samples=100)
    assert out["warning"] == _away("target", "0 in segment vip (240 pushes, 60 users)")


def test_a_segment_of_fewer_than_50_users_is_not_judged() -> None:
    for users in (49, 50):
        sent, segment = [2] * 1_000 + [0] * users, ["others"] * 1_000 + ["vip"] * users
        out: Any = est.evaluate(_users(sent, 0.5, 4, segment), samples=100)
        assert _segments(out)["vip"] == (4 * users, users, 0)
        assert ("warning" in out) == (users == 50)
        vip = out["segments"]["vip"]
        for key in ("warns_beyond", "current_warns_beyond"):
            assert vip[key] == (pytest.approx(5 * np.sqrt(1 / 200)) if users == 50 else None)
    # The same for the whole log
    out = est.evaluate(_users([2] * 49, 0.5, 4), samples=100)
    assert out["mean_weight"]["warns_beyond"] is None
    assert out["current_mean_weight"]["warns_beyond"] is None


def test_a_segment_can_be_a_period() -> None:
    # Every user has two rounds before and two after a change of the sender, which sent the action
    # always before and never after it, and the file states a share of 1/2
    logged = replace(_users([2] * 60, 0.5, 4), segment=np.tile([1, 1, 2, 2], 60))
    out: Any = est.evaluate(logged, samples=100)
    assert _segments(out) == {"1": (120, 60, 2), "2": (120, 60, 0)}
    assert out["warning"].count(" in segment ") == 2


def test_draws_kept_for_a_user_in_the_log_widen_the_error_in_a_segment() -> None:
    # An action drawn once per user at a propensity of 1/4 and kept for 8 rounds: none of the 60
    # users of a segment got it, where 15 are expected. Independent rounds would put that 12 errors
    # below; the whole log shows that the draws were kept, which makes it 4.5
    sent, segment = [8] * 250 + [0] * 750 + [0] * 60, ["others"] * 1_000 + ["vip"] * 60
    logged = _users(sent, 0.25, 8, segment)
    assert not _far(logged)
    # The same pushes with independent draws, two of eight for each of the other users
    assert _far(_users([2] * 1_000 + [0] * 60, 0.25, 8, segment))


def _known(logged: est.Logged, propensity: float) -> est.Logged:
    """``logged`` with ``propensity`` as that of the target's action in every round."""
    return replace(logged, propensity_target=np.full(len(logged.reward), propensity))


def test_the_propensity_of_the_targets_action_shows_what_a_rare_action_hides() -> None:
    # 60 users got the action in 1 of 4 rounds and 1,000 in 2, the file states 1/2, and one round of
    # another action has a propensity of 0.01
    sent, segment = [2] * 1_000 + [1] * 60, ["others"] * 1_000 + ["vip"] * 60
    logged = _users(sent, 0.5, 4, segment)
    rare = np.where(np.arange(len(logged.reward)) == 3, 0.01, 0.5)
    logged = replace(logged, propensity=rare)
    assert not _far(logged)
    out: Any = est.evaluate(_known(logged, 0.5), samples=100)
    assert out["warning"] == _away("target", "0.5 in segment vip (240 pushes, 60 users)")
    # The error of the sums per user from 1, 2 of each user in "vip" and 0 of the others
    beyond = {name: x["warns_beyond"] for name, x in out["segments"].items()}
    assert beyond["vip"] == pytest.approx(5 * np.sqrt(60 * 2**2) / 240)
    # A round's weight, 2 or 0, has variance 1, and the design effect is below 1
    assert beyond["others"] == pytest.approx(5 * np.sqrt(4_000) / 4_000)
    assert out["mean_weight"]["warns_beyond"] == pytest.approx(5 * np.sqrt(4_240) / 4_240)
    # The current policy keeps the lowest propensity of the log
    current = out["segments"]["vip"]["current_warns_beyond"]
    assert current == pytest.approx(5 * np.sqrt(99 / 240))


def _few(groups: str) -> str:
    return (
        f"too few users got the target's action if propensity_target is right: {groups}. Look for "
        "a frequency cap, a holdout group, dropped rows or the probabilities of an older model"
    )


def test_an_action_that_too_few_users_got_is_named() -> None:
    # 100 users of 4 rounds in "vip", one of whom has half of its rounds, and one other round states
    # a propensity of 1e-6. Each alone takes the warning on a mean weight of 0 away
    user = np.repeat(np.arange(1_100), [4] * 1_000 + [396] + [4] * 99)
    segment = np.where(user < 1_000, "others", "vip")
    for reached, tiny in ((0, False), (0, True), (1, True)):
        got = (np.arange(len(user)) % 4 == 0) & (user < 1_000 + reached)
        known, zeros = np.full(len(user), 0.25), np.zeros(len(user))
        known[-1] = 1e-6 if tiny else 0.25
        logged = est.Logged(
            zeros, got / known, None, None, user, segment=segment, propensity_target=known
        )
        out: Any = est.evaluate(logged, samples=100)
        # 99 or 100 users with a quarter each, less what the round of 1e-6 takes from its user's
        said = _few(f"{reached} of 100 in segment vip (at least 25 expected)")
        assert out["warning"] == said
        assert out["segments"]["vip"]["warns_beyond"] > 1
    # Where the mean weight would warn too, with 60 users of 4 rounds, one warning names the group
    logged = _users([2] * 1_000 + [0] * 60, 0.5, 4, ["others"] * 1_000 + ["vip"] * 60)
    out = est.evaluate(_known(logged, 0.5), samples=100)
    assert out["segments"]["vip"]["warns_beyond"] < 1
    assert out["warning"] == _few("0 of 60 in segment vip (at least 30 expected)")


def test_pushes_that_follow_an_open_do_not_make_the_users_too_few() -> None:
    # 250 of 1,000 users got the action, as its probability of 1/4 in their first round says. They
    # opened it, and it was sent 8 times more with 0.9, 7 of them drawn. The mean of the column over
    # a user's rounds is then 0.83 for them and adds up to 394 users
    user = np.repeat(np.arange(1_000), [9] * 250 + [1] * 750)
    first = np.append(True, user[1:] != user[:-1])
    known, zeros = np.where(first, 0.25, 0.9), np.zeros(len(user))
    got = (user < 250) & (np.arange(len(user)) % 9 < 8)
    logged = est.Logged(zeros, got / known, None, None, user, propensity_target=known)
    assert "too few users" not in str(est.evaluate(logged, samples=100).get("warning"))


def test_too_few_users_are_those_of_which_1_in_1000_right_logs_has_so_few() -> None:
    def warned(users: int, got: int, propensity: float, segments: int) -> bool:
        # Segment 0, and others in which every user got the action
        sent = [1] * got + [0] * (users - got) + [1] * 60 * (segments - 1)
        names = [str(max(0, i - users + 60) // 60) for i in range(len(sent))]
        logged = _users(sent, propensity, 1, names)
        out: Any = est.evaluate(_known(logged, propensity), samples=100)
        return " in segment 0 (at least " in out.get("warning", "")

    # With no user the bound is exp(-m), m the number expected, over the segments and the log: 3
    # groups need more than ln(3,000) = 8.006, 33 users with 1/4, and 11 more than 9.31, 38
    assert warned(33, 0, 0.25, 2) and not warned(32, 0, 0.25, 2)
    assert warned(38, 0, 0.25, 10) and not warned(37, 0, 0.25, 10)
    # With 2 users exp(2 - m) (m / 2)^2, 3.0e-4 for m = 14 and 3.7e-4 for 13.75, of 3.3e-4 allowed
    assert warned(56, 2, 0.25, 2) and not warned(55, 2, 0.25, 2)
    # As many as expected, or more
    assert not warned(60, 15, 0.25, 2) and not warned(60, 40, 0.25, 2)


def test_each_round_adds_its_own_variance_and_counts_alike_in_the_design_effect() -> None:
    # 100 users kept an action of propensity 1/2 for 4 rounds, half of them the target's. The others
    # drew the target's, of propensity 1/10, in one of 10 rounds each
    for drew, kept in ((300, False), (60, True)):
        user = np.repeat(np.arange(100 + drew), [4] * 100 + [10] * drew)
        first = np.append(True, user[1:] != user[:-1])
        got = np.where(user < 100, user % 2 == 0, first)
        p = np.where(user < 100, 0.5, 0.1)
        segment = np.where(user < 100, "kept", "drawn")
        zeros, weight = np.zeros(len(user)), got / p
        logged = est.Logged(zeros, weight, None, None, user, None, None, segment, p, p)
        out: Any = est.evaluate(logged, samples=100)
        # In standard deviations a weight of 2 or 0 is 1 away from 1: 4 for the sum of each user who
        # kept the action. The sum of the others is 0 and that of their squares 9 + 9 / 9
        effect = 100 * 4**2 / (100 * 4 + drew * 10)
        assert (effect > 1) == kept
        beyond = 5 * np.sqrt(max(1, effect) * drew * 10 * 9) / (drew * 10)
        assert out["segments"]["drawn"]["warns_beyond"] == pytest.approx(beyond)


def test_one_user_with_most_rounds_does_not_put_the_mean_weight_away_from_1() -> None:
    # The first user of "vip" kept another action than the target's, with probability 3/4, for 2,000
    # rounds, and every other user got the target's in 1 of 4. The user is near the mean weight of
    # "vip", 0.11, and as far from 1 as that. Among 100 other users the design effect is large, and
    # among 20,000 it is not large enough
    for others in (100, 20_000):
        user = np.repeat(np.arange(60 + others), [2_000] + [4] * (59 + others))
        got = (user > 0) & (np.arange(len(user)) % 4 == 0)
        p, zeros = np.full(len(user), 0.25), np.zeros(len(user))
        segment = np.where(user < 60, "vip", "others")
        logged = est.Logged(zeros, got / p, None, None, user, segment=segment, propensity=p)
        assert not _far(_known(logged, 0.25))
    # Without the column it warns, as D105's notes say
    assert _far(logged)


def test_a_sender_that_could_not_pick_the_targets_action_is_named() -> None:
    # "vip" never could get the action and "new" could not in 1 of its 4 rounds
    sent = [2] * 1_000 + [0] * 60 + [2] * 100
    segment = ["others"] * 1_000 + ["vip"] * 60 + ["new"] * 100
    logged = _known(_users(sent, 0.5, 4, segment), 0.5)
    assert logged.segment is not None and logged.propensity_target is not None
    push = np.tile(np.arange(4), len(sent))
    never = (logged.segment == "vip") | ((logged.segment == "new") & (push == 3))
    known = replace(logged, propensity_target=np.where(never, 0, logged.propensity_target))
    out: Any = est.evaluate(known, samples=100)
    # 240 and 100 of 4,640 rounds. No warning on a mean weight: this one says why it is not 1
    assert out["warning"] == (
        "the sender could not pick the target's action in some rounds, where propensity_target is "
        "0: 7.33% on the whole log, 25% in segment new and 100% in segment vip. Let the target "
        "pick something there that the sender could pick, or leave those rounds out for both "
        "policies, and the answer is then about the others. If a small probability was rounded to "
        "0, write it in full"
    )
    assert out["verdict"] == "unreadable"
    # Such a round has a weight of 0 for sure and adds no variance
    assert out["segments"]["new"]["warns_beyond"] == pytest.approx(5 * np.sqrt(300) / 400)
    # Without segments, and with one such round
    one = np.where(np.arange(len(push)) == 3, 0, logged.propensity_target)
    out = est.evaluate(replace(logged, propensity_target=one, segment=None), samples=100)
    assert " where propensity_target is 0: 0.0216% on the whole log. " in out["warning"]
    # A segment without such rounds is judged by its mean weight as before
    sent[:1_000] = [1] * 1_000
    moved = replace(known, weight=_users(sent, 0.5, 4).weight)
    out = est.evaluate(moved, samples=100)
    assert out["warning"].split("; ")[1:] == [
        _away("target", "0.5 in segment others (4,000 pushes, 1,000 users)")
    ]


def test_the_distance_is_finite_for_every_propensity_of_the_targets_action() -> None:
    logged = _users([1] * 60 + [0] * 60, 1.0)
    known = np.repeat([1.0, 1e-320], 60)
    out: Any = est.evaluate(replace(logged, propensity_target=known), samples=100)
    assert 1 < out["mean_weight"]["warns_beyond"] < np.inf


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
    # Weights of 0.7 and 1.3 alternating over 61 rounds: an effective size of 55.9, no warning
    alternating = np.where(np.arange(n) % 2 == 1, 1.3, 0.7)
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
    # target's weights are 0.9 and 1.1, so only the current policy's effective size is about 1, and
    # the two policies' weights differ in all 61 clusters
    n = 61
    weight = np.where(np.arange(n) % 2 == 1, 1.1, 0.9)
    current = np.ones(n)
    current[0] = 1 / 1e-9
    reward = np.zeros(n)
    reward[0] = 1.0
    half = np.full(n, 0.5)
    logged = est.Logged(
        reward, weight, half, half, np.arange(n), current_weight=current, q_current=half
    )
    out: Any = est.evaluate(logged, samples=100)
    assert out["effective_size"] > 60 and out["current_effective_size"] < 1.01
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


def _shop(rng: np.random.Generator, users: int = 2_000, pushes: int = 5) -> est.Logged:
    """A log in the order of time whose sender picks one of three templates alike, a target that
    always sends the first and one of three prices in 6% of the pushes, more for a few users."""
    n = users * pushes
    user, action = np.tile(np.arange(users), pushes), rng.integers(0, 3, n)
    bought = rng.random(n) < np.minimum(0.06 * rng.gamma(0.5, 2, users)[user], 0.9)
    return est.Logged(
        np.where(bought, rng.choice([9.99, 14.99, 29.99], n), 0.0),
        3.0 * (action == 0),
        None,
        None,
        user,
        np.ones(n),
        segment=user % 2,
        propensity=np.full(n, 1 / 3),
    )


def _repeated(logged: est.Logged, times: npt.NDArray[np.int64]) -> est.Logged:
    """``logged`` with each round written ``times``, one behind the other."""
    rows = np.repeat(np.arange(len(times)), times)
    columns: dict[str, Any] = {f.name: getattr(logged, f.name) for f in fields(logged)}
    return replace(logged, **{k: x[rows] for k, x in columns.items() if x is not None})


COPIED = "rounds with a reward are copies of the round before them"


@pytest.mark.parametrize("side", ["more", "fewer"])
def test_purchases_written_once_for_each_line_of_an_order_warn(side: str) -> None:
    logged = _shop(np.random.default_rng(1))
    assert COPIED not in str(est.evaluate(logged))
    # The orders of one policy's pushes have three lines
    more = logged.weight > 1
    on = (logged.reward > 0) & (more if side == "more" else ~more)
    out = est.evaluate(_repeated(logged, np.where(on, 3, 1)))
    assert out["verdict"] == "unreadable"
    found = re.search(rf"about ([\d,]+) of the ([\d,]+) {COPIED}", str(out["warning"]))
    assert found is not None
    copied, rewarded = (int(x.replace(",", "")) for x in found.groups())
    assert rewarded == (logged.reward > 0).sum() + 2 * on.sum()
    assert copied == pytest.approx(2 * on.sum(), rel=0.1)


def test_copies_warn_without_a_current_policy() -> None:
    logged = replace(_shop(np.random.default_rng(1)), current_weight=None)
    joined = _repeated(logged, np.where(logged.reward > 0, 3, 1))
    assert COPIED in str(est.evaluate(joined)["warning"])
    assert "warning" not in est.evaluate(logged)


def test_every_round_written_twice_does_not_warn() -> None:
    # No reward counts more often than the others, and no estimate moves
    logged = _shop(np.random.default_rng(1))
    twice = _repeated(logged, np.full(len(logged.reward), 2))
    assert COPIED not in str(est.evaluate(twice))
    assert est.point(twice) == pytest.approx(est.point(logged))


def test_equal_rewards_of_a_user_are_no_copies() -> None:
    # Users who buy one thing in most of their pushes: two in five neighbors of a purchase that have
    # its template are equal in every column
    rng = np.random.default_rng(2)
    logged = _shop(rng)
    price, buys = rng.choice([9.99, 14.99, 29.99], 2_000), rng.random(2_000) < 0.2
    bought = buys[logged.cluster] & (rng.random(len(logged.reward)) < 0.7)
    logged = replace(logged, reward=np.where(bought, price[logged.cluster], 0.0))
    rewarded = float(logged.copies()[:, 0].sum())
    assert rewarded == bought.sum() > 1_000
    order = np.argsort(logged.cluster, kind="stable")
    alike = [np.diff(x[order]) == 0 for x in (logged.cluster, logged.reward, logged.weight)]
    assert (np.logical_and.reduce(alike) & bought[order][1:]).sum() > 0.25 * rewarded
    assert COPIED not in str(est.evaluate(logged))


def test_a_cost_in_the_reward_is_no_copy() -> None:
    # Each template has a cost, so its pushes without a purchase all have the same reward
    logged = _shop(np.random.default_rng(3), 500, 20)
    logged = replace(
        logged, reward=np.where(logged.weight > 0, logged.reward - 0.05, logged.reward - 0.1)
    )
    assert COPIED not in str(est.evaluate(logged))


def test_rewards_of_two_values_have_no_copies() -> None:
    logged = _shop(np.random.default_rng(1))
    opened = replace(logged, reward=np.sign(logged.reward))
    joined = _repeated(opened, np.where(opened.reward > 0, 3, 1))
    assert not joined.copies().any()
