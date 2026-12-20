"""The example logs of ``push-lab-ope --example`` and the output expected from them.

``python ope/tests/example_logs.py`` rewrites both files; the tests check that the committed
files match a fresh run.

200 users with 5 rounds each. In every round the logging policy picks one of three actions
uniformly at random (propensity 1/3): 0 no notification, 1 template A, 2 template B. Each user
is active with probability ``ACTIVE`` = 0.5; 111 of the 200 drawn are. The reward is a visit,
with probability ``VISIT[active, action]``. The target policy sends B to active users and A to
the others, so its true value over users drawn this way is 0.5 * 0.48 + 0.5 * 0.14 = 0.31; on
the 200 drawn it is 0.329. The current policy sends A to everyone: its true value is
0.5 * 0.42 + 0.5 * 0.14 = 0.28, 0.03 below the target's, and on the 200 drawn it is 0.295.
``q`` is the visit rate of the same action and activity among the users of the other fold, with
users split into two folds, so no round is scored by a model that saw it.
"""

import json
from pathlib import Path

import numpy as np

from push_lab_ope import estimators as est
from push_lab_ope import logs

USERS = 200
ROUNDS = 5
ACTIONS = 3
ACTIVE = 0.5
VISIT = np.array([[0.10, 0.14, 0.12], [0.40, 0.42, 0.48]])
TRUE_VALUE = float(ACTIVE * VISIT[1, 2] + (1 - ACTIVE) * VISIT[0, 1])
SEED = 20261213
ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "src" / "push_lab_ope" / "example" / "logs.csv"
EXPECTED = ROOT / "tests" / "example.json"


def rounds() -> tuple[list[str], est.Logged]:
    """The example as CSV lines with a header, and as the ``Logged`` built from the same
    numbers."""
    rng = np.random.default_rng(SEED)
    active = (rng.random(USERS) < ACTIVE).astype(np.int64)
    user = np.repeat(np.arange(USERS), ROUNDS)
    a = rng.integers(0, ACTIONS, len(user))
    reward = (rng.random(len(user)) < VISIT[active[user], a]).astype(np.float64)
    propensity = np.full(len(user), 1 / ACTIONS)
    target = np.where(active[user] == 1, 2, 1)
    target_prob = (a == target).astype(np.float64)
    current_prob = (a == 1).astype(np.float64)
    q = outcome_model(active, user, a, reward)
    rows = np.arange(len(user))
    q_logged, q_target, q_current = q[rows, a], q[rows, target], q[:, 1]
    columns = (reward, propensity, target_prob, q_logged, q_target, current_prob, q_current)
    lines = [",".join(logs.COLUMNS + logs.MODEL + logs.CURRENT)] + [
        ",".join([f"user-{u:03d}", *map(repr, values)])
        for u, *values in zip(user.tolist(), *(x.tolist() for x in columns), strict=True)
    ]
    return lines, est.Logged(
        reward,
        target_prob / propensity,
        q_logged,
        q_target,
        user,
        current_weight=current_prob / propensity,
        q_current=q_current,
    )


def outcome_model(
    active: est.IntArray, user: est.IntArray, a: est.IntArray, reward: est.FloatArray
) -> est.FloatArray:
    """q of each round for each action: the visit rate of the action among the users of the
    other fold with the same activity."""
    fold = user % 2
    q = np.empty((len(user), ACTIONS))
    for f in (0, 1):
        other = fold != f
        rate = np.array(
            [
                [reward[other & (active[user] == g) & (a == k)].mean() for k in range(ACTIONS)]
                for g in (0, 1)
            ]
        )
        q[fold == f] = rate[active[user[fold == f]]]
    return q


def main() -> None:
    lines, logged = rounds()
    CSV.parent.mkdir(parents=True, exist_ok=True)
    CSV.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    text = json.dumps(est.evaluate(logged), indent=1) + "\n"
    EXPECTED.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {CSV} and {EXPECTED}")


if __name__ == "__main__":
    main()
