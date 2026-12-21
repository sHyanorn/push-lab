"""The world of D102: several targets compared with one current policy on the same rounds.

Each user has ``ROUNDS`` rounds and draws whether it is helped, with probability ``HELPED``, and an
effect from a standard normal distribution. The logging policy picks template 0, 1 or 2 with
probability 1/3, and a round gives a visit with probability
expit(-2 + 0.3 [template 0] + 0.6 [template 1] helped + effect), as in ``_paired`` of
``test_estimators.py``. The outcome model predicts ``Q`` for every round and template. The current
policy sends template 0 to everyone. In design I (0) each target sends each user template 1 or 2
with probability 1/2; in design S (1) a shared rule sends template 1 to helped users and 2 to the
others, and each target sends a user the other of the two with probability ``FLIP``; users and
targets draw independently.
"""

import numpy as np

from push_lab_ope import estimators as est

ROUNDS = 5
HELPED = 0.3
FLIP = 0.1
Q = 0.15
DESIGNS = ("I", "S")


def _expit(x: est.FloatArray) -> est.FloatArray:
    out: est.FloatArray = 1 / (1 + np.exp(-x))
    return out


def draw(design: int, targets: int, users: int, rng: np.random.Generator) -> dict[str, est.Logged]:
    """One data set: the logged rounds of ``users`` users as seen by each of ``targets`` targets,
    named t0, t1 and so on, each with the current policy."""
    helped = rng.random(users) < HELPED
    effect = rng.normal(0.0, 1.0, users)
    if design == 0:
        sent = rng.integers(1, 3, (targets, users))
    else:
        shared = np.where(helped, 1, 2)
        sent = np.where(rng.random((targets, users)) < FLIP, 3 - shared, shared)
    user = np.repeat(np.arange(users), ROUNDS)
    a = rng.integers(0, 3, len(user))
    visit = _expit(-2 + 0.3 * (a == 0) + 0.6 * (a == 1) * helped[user] + effect[user])
    reward = (rng.random(len(user)) < visit).astype(np.float64)
    q = np.full(len(user), Q)
    current = (a == 0) * 3.0
    return {
        f"t{j}": est.Logged(
            reward, (a == sent[j, user]) * 3.0, q, q, user, current_weight=current, q_current=q
        )
        for j in range(targets)
    }


def differences() -> tuple[float, float]:
    """The true difference of every target from the current policy per round, in designs I and
    S, by Gauss-Hermite quadrature with 80 points over the effect."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(80)
    weights = weights / weights.sum()

    def rate(logit: float) -> float:
        return float(_expit(logit + nodes) @ weights)

    current, helped, other = rate(-1.7), rate(-1.4), rate(-2.0)
    design_i = HELPED * (helped + other) / 2 + (1 - HELPED) * other
    design_s = HELPED * ((1 - FLIP) * helped + FLIP * other) + (1 - HELPED) * other
    return design_i - current, design_s - current
