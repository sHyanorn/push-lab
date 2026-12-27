"""The runs of D126: how often the verdict names a side though both policies earn the same, where
the sender hardly ever picks the target's action for part of the users, and by how many rewards of
that action the log holds there.

``python ope/tests/rare_rates.py`` prints a line for each cell, committed as ``rare_rates.txt``. It
takes about 20 minutes on 4 cores. Every probability is right. A user has 4 pushes, and each push is
opened with the same rate whatever is sent, so every direction is wrong. The target always sends one
template, which the sender picks with a low probability for part of the users and with 0.5 for the
others. The current policy is the sender. Whether a user belongs to that part is the ``segment``.
The parts:

1. the cells of ``LOWEST``, ``PARTS``, ``OPENS`` and ``USERS``
2. the same with 0.5 for every user, where no template is rare
3. the logs of part 1 by the rewarded pushes with the target's template in the part where it is rare
4. the same logs below and from a number of such pushes on, with the worst cell of those that have
   at least ``ENOUGH`` logs there
"""

import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from push_lab_ope import estimators as est
from segment_rates import WORKERS

LOWEST = (0.01, 0.02, 0.05, 0.1)
PARTS = (0.05, 0.15)
OPENS = (0.02, 0.05, 0.1)
USERS = (2_000, 10_000)
PUSHES, LOGS = 4, 1_000
# The first and the last number of rewarded pushes of a line of part 3
REWARDED = ((0, 0), (1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, None))
BOUNDS = (1, 2, 3, 6, 11, 21)
ENOUGH = 200
# The first number of every seed; another one tries the script
SEED = 20261228

# The lowest probability, the share of the users who have it, the open rate and the users
Cell = tuple[float, float, float, int]


def drawn(cell: Cell, seed: list[int]) -> tuple[est.Logged, int]:
    """A log of a cell and its rewarded pushes with the target's template where it is rare."""
    lowest, part, opens, users = cell
    rng = np.random.default_rng(seed)
    user = np.repeat(np.arange(users), PUSHES)
    rare = (rng.random(users) < part)[user]
    chance = np.where(rare, lowest, 0.5)
    sent = rng.random(len(user)) < chance
    reward = (rng.random(len(user)) < opens).astype(np.float64)
    propensity = np.where(sent, chance, 1 - chance)
    log = est.Logged(
        reward,
        sent / propensity,
        None,
        None,
        user,
        np.ones(len(user)),
        segment=rare.astype(np.int64),
        propensity=propensity,
    )
    return log, int(reward[rare & sent].sum())


def run(task: tuple[int, Cell, int]) -> tuple[Cell, int, str, bool]:
    """The cell of log ``r``, its rewarded pushes, its verdict and whether the output has a
    ``warning`` or a ``note``."""
    number, cell, r = task
    log, rewarded = drawn(cell, [SEED, number, r])
    out = est.evaluate(log, seed=r)
    return cell, rewarded, str(out["verdict"]), "warning" in out or "note" in out


def share(wrong: int, logs: int) -> str:
    return f"{wrong} of {logs:,} target_worse, {wrong / logs:.1%}" if logs else "no log"


def main() -> None:
    # One thread to a worker, read by the numpy that each worker imports
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    rare = list(product(LOWEST, PARTS, OPENS, USERS))
    cells = [*rare, *product((0.5,), (0.15,), OPENS, USERS)]
    tasks = [(number, cell, r) for number, cell in enumerate(cells) for r in range(LOGS)]
    with ProcessPoolExecutor(WORKERS) as pool:
        logs = list(pool.map(run, tasks, chunksize=10))
    for cell in cells:
        lowest, part, opens, users = cell
        count = Counter(verdict for of, _, verdict, _ in logs if of == cell)
        said = sum(told and "target" in verdict for of, _, verdict, told in logs if of == cell)
        title = f"(1) lowest {lowest:.0%} for {part:.0%}" if lowest < 0.5 else "(2) 50% for all"
        print(
            f"{title}, opened {opens:.0%}, {users:,} users, {LOGS:,} logs | target_better "
            f"{count['target_better']}, target_worse {count['target_worse']}, cannot_tell "
            f"{count['cannot_tell']}, unreadable {count['unreadable']}; directions with a warning "
            f"or a note {said}"
        )
    found = [(cell, n, verdict == "target_worse") for cell, n, verdict, _ in logs if cell in rare]
    for first, last in REWARDED:
        wrong = [w for _, n, w in found if n >= first and (last is None or n <= last)]
        title = f"{first} or more" if last is None else f"{first} to {last}"
        print(f"(3) {title if first != last else first} rewarded: {share(sum(wrong), len(wrong))}")
    for bound in BOUNDS:
        below = [w for _, n, w in found if n < bound]
        above = [(cell, w) for cell, n, w in found if n >= bound]
        size, wrong_in = Counter(c for c, _ in above), Counter(c for c, w in above if w)
        worst = max((c for c in rare if size[c] >= ENOUGH), key=lambda c: wrong_in[c] / size[c])
        lowest, part, opens, users = worst
        print(
            f"(4) fewer than {bound}: {share(sum(below), len(below))}; {bound} or more: "
            f"{share(sum(w for _, w in above), len(above))}, at most {wrong_in[worst]} of "
            f"{size[worst]} in a cell, {wrong_in[worst] / size[worst]:.1%} (lowest {lowest:.0%} "
            f"for {part:.0%}, opened {opens:.0%}, {users:,} users)"
        )


if __name__ == "__main__":
    main()
