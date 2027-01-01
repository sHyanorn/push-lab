# Off-policy estimates for your own logs

For a new log use [ope-checks](https://github.com/sHyanorn/ope-checks), whose `compare_policies` answers the same question. [The README of push-lab-ope](ope/README.md) has the code for your file and says who should stay. This page is for those who use 0.5.x.

`push-lab-ope` reads logged rounds from a CSV file and estimates the value of a target policy with the estimators of [METHODS 14.1](docs/METHODS.md): IPS and SNIPS, and DM and DR when the file has an outcome model's predictions. Given the policy you run now, it also estimates the difference between the target and that current policy. Each estimate has a 95% percentile interval over 1,000 bootstrap resamples of whole clusters, such as users. It needs Python 3.10 or later and NumPy 1.21.2 or later, but for 1.23.

## Install

```bash
pip install push-lab-ope
```

This installs the newest [release](https://github.com/sHyanorn/push-lab/releases). With [uv](https://docs.astral.sh/uv/), `uvx push-lab-ope` runs the command without installing it into an environment.

## Run the example

```bash
push-lab-ope --example
```

The example is synthetic: 200 users with 5 rounds each. The logging policy picks no notification, template A or template B with probability 1/3 each. The target policy sends B to active users and A to the others; its true value is 0.31. The current policy, to which the target is compared, sends A to everyone; its true value is 0.28. On these 1,000 rounds the difference intervals of IPS, SNIPS and DR all contain 0, so `verdict` is `cannot_tell`: the logs leave open which policy is better. [`ope/tests/example_logs.py`](ope/tests/example_logs.py) writes the file and states how it is built. The output, from [`ope/tests/example.json`](ope/tests/example.json):

```json
{
 "verdict": "cannot_tell",
 "reason": "no verdict; the difference can lie on either side of 0. Its widest interval, that of IPS, goes from -0.057 to 0.078. Four times as many users would halve it",
 "inconclusive": false,
 "estimates": {
  "DM": {"value": 0.3109749790327093, "ci_low": 0.28312530260201485, "ci_high": 0.3384719535302707,
   "current": 0.2640792838874683,
   "difference": {"value": 0.046895695145241, "ci_low": 0.03982590548131103, "ci_high": 0.05366900945905477}},
  "IPS": {"value": 0.288, "ci_low": 0.237, "ci_high": 0.342,
   "current": 0.276,
   "difference": {"value": 0.011999999999999955, "ci_low": -0.05700000000000005, "ci_high": 0.07800000000000001}},
  "SNIPS": {"value": 0.31475409836065577, "ci_low": 0.2614721536991355, "ci_high": 0.3716314223780094,
   "current": 0.2804878048780488,
   "difference": {"value": 0.03426629348260696, "ci_low": -0.024135244171607246, "ci_high": 0.08960730431063856}},
  "DR": {"value": 0.3123285465784491, "ci_low": 0.2636259123101297, "ci_high": 0.3630469162809723,
   "current": 0.266805399261154,
   "difference": {"value": 0.04552314731729512, "ci_low": -0.009212971719360578, "ci_high": 0.09614095092474165}}
 },
 "effective_size": 305.0,
 "rounds": 1000,
 "clusters": 200,
 "max_weight": 3.0,
 "mean_weight": {"value": 0.915, "ci_low": 0.8339249999999999, "ci_high": 0.999, "warns_beyond": 0.22360679774997896},
 "current_effective_size": 328.0,
 "current_max_weight": 3.0,
 "current_mean_weight": {"value": 0.984, "ci_low": 0.9, "ci_high": 1.068, "warns_beyond": 0.22360679774997896}
}
```

The command prints each number on a line of its own; here each estimate takes three lines. On another machine the last digits can differ.

## Your own logs

Write one row per push, with the total of its order once. Where each order line has an amount of its own, add them up. A join of the pushes with a table of order lines writes a push once for each line, and the command does not see that. In 24 simulated logs of a new rule that loses money it turned `target_worse` into `target_better` in 21 ([D123](docs/DECISIONS.md), [`joined_logs.txt`](ope/tests/joined_logs.txt)). Count the rewards in equal rows before you run the command, here with pandas:

```python
import pandas as pd

rows = pd.read_csv("logs.csv")
print(rows[rows.reward > 0].duplicated().sum(), "of", (rows.reward > 0).sum(), "rewards")
```

With amounts the first number is close to 0. In those logs it was 0 before the join and 23% to 33% of the rewards after it. Equal rows are ordinary where the reward is 0 or 1, where a shop has a few prices and where users buy the same thing again. Lines with amounts of their own do not show in it. In these cases count in your push log by the user, the time and the template, as `push_log.py` does.

Then run:

```bash
push-lab-ope logs.csv
```

[`push_log.py`](ope/examples/push_log.py) goes from a raw push log (time, user, segment, template, probability, opens or amounts and, if logged, the cost and every template's probability) to `verdict`: it writes the columns below, with an outcome model cross-fitted by user, and runs again without one. The names of your columns go at its top. It stops where rewards stand twice in the log, by the user, time and template of their push. `TIME` can also name an id of the push, which tells two pushes at one time apart. Give the ids in the push log, before the join: ids given after it hide the copies. For a log with neither set `TIME = ""`.

Of its two verdicts, follow the one with the outcome model. It gives a direction only where the one without gives the same and the interval of DR lies on that side too. If only the one without gives a direction, log for longer. The script tries rules that send each segment one template. For any other rule, such as one that goes by a feature of the user or picks at random with given shares, write the file yourself, with `target_prob` as the table below describes it.

The first three lines of the example's file, [`logs.csv`](ope/src/push_lab_ope/example/logs.csv), show the format; the tables below describe each column:

```csv
cluster,reward,propensity,target_prob,q_logged,q_target,current_prob,q_current
user-000,0.0,0.3333333333333333,0.0,0.0392156862745098,0.09259259259259259,0.0,0.09259259259259259
user-000,0.0,0.3333333333333333,1.0,0.09259259259259259,0.09259259259259259,1.0,0.09259259259259259
```

The file is UTF-8 CSV with a header and one row per logged round; blank lines are skipped. It must have the first four of these columns; `q_logged` and `q_target` come together or not at all, and the last two are optional. The order is free, and other columns are ignored.

| Column | Meaning |
|---|---|
| `cluster` | Rounds with the same id are resampled together: use the user id, a different id per row if rounds are independent, or what shares one draw, such as segment and day. Any text |
| `reward` | The reward of the round, 0 where there was none. What the push cost goes into `cost` |
| `propensity` | The probability $b(a_i \mid x_i)$ with which the logging policy chose the logged action, in (0, 1] |
| `target_prob` | The probability $\pi(a_i \mid x_i)$ that the target policy chooses the logged action, in [0, 1]: 1 or 0 for a policy that always picks one action; for a policy that picks at random, the probability it gives the logged action in that round's context |
| `q_logged` | Your outcome model's prediction of the reward for the logged action, $\hat q(x_i, a_i)$ |
| `q_target` | Its prediction for the target policy, $\hat q(x_i, \pi) = \sum_a \pi(a \mid x_i)\, \hat q(x_i, a)$ |
| `cost` | What the push cost, known when it is sent, 0 or more. Every estimate and difference is then of the reward less the cost, and your model's columns must predict that. A discount paid only with a purchase belongs in `reward` |
| `segment` | The group by which the sender picked, such as the user's segment at the time of the push, or the period if the sender changed during the log. Any text |
| `propensity_target` | For a target that always picks one action, the probability with which the sender would have picked it in the round, whatever it sent: `propensity` where `target_prob` is 1, 0 where it could not pick it |

- [ope-checks](https://github.com/sHyanorn/ope-checks), which says whether an interval can be trusted on your log, reads no file. Its `Log` takes arrays: `target_prob` here is the argument `target` there, `cluster` is `impression`, and it also needs `time`.
- The weight of a round is `target_prob / propensity`. Write the propensities at full precision: 1/3 written as 0.33 made 27 of 40 simulated logs of 500,000 rows `unreadable`.
- `q_logged` and `q_target` are the predictions of an outcome model that you fit yourself; the command fits none. They give DM, the mean of the model's predictions for the target, and DR, which corrects IPS with them and stays unbiased if either the propensities or the model is right (METHODS 14.1). Without them the output gives IPS and SNIPS alone: `estimates` has no `DM` or `DR` key, and from Python `point` leaves the two out and `bootstrap` gives NaN in their columns. They must come from a model that did not see the round, for example with 2-fold cross-fitting by user, where each fold's rows are scored by the model fitted on the other fold, as in [METHODS 14.1](docs/METHODS.md#141-estimators).
- The estimators assume that the logged propensities are the true ones, that the logging policy gives every action the target may choose a probability above 0, and that a round's reward depends only on its own context and action (METHODS 14.1). Faults in the first two can move a mean weight away from 1, on the whole log or in a `segment`; `warns_beyond` says from what distance on the command warns.
- What the command cannot read stops it with a message that names the line or the column and, for a missing column or value, what to do, and exit status 1: a missing column or one named twice, one of `q_logged` and `q_target` without the other, a row with the wrong number of fields, an empty cluster id or segment, a cost below 0, a `propensity_target` for a target that picks at random or unlike the `propensity` of the same action, a number outside its range, not finite or above 4.49e307 in absolute value, a propensity so small that the square of a weight is not finite, rewards or q values whose sums are too large for finite estimates, and a line that is not UTF-8.
- `--samples` sets the number of bootstrap resamples (default 1000, at least 100) and `--seed` their seed (default 0, at least 0). `--version` prints the version installed, also `push_lab_ope.__version__` in Python.
- Memory grows with the number of clusters, in each segment, and not of rounds: a file of 10 million rounds of 1 million users without segments peaks at 0.8 GB.

To compare the target with the policy you run now, the current policy, add `current_prob` in the form of `target_prob` and, in a file with `q_logged` and `q_target`, `q_current` in the form of `q_target`. A file with the outcome model's columns and only one of `current_prob` and `q_current`, or with `q_current` and without the outcome model's columns, stops with an error.

| Column | Meaning |
|---|---|
| `current_prob` | The probability $\pi_0(a_i \mid x_i)$ that the current policy chooses the logged action, in [0, 1] |
| `q_current` | With `q_logged` and `q_target` only: your outcome model's prediction for the current policy, $\hat q(x_i, \pi_0) = \sum_a \pi_0(a \mid x_i)\, \hat q(x_i, a)$ |

When the current policy wrote the log, `current_prob` equals `propensity` in every row, and `q_logged` can stand for `q_current`: DR of the current policy is then the mean reward, and for opens the interval of the difference hardly changes ([METHODS 14.1](docs/METHODS.md#141-estimators)). This stops holding when another policy picked some of the actions, which puts that DR off. The interval widens when the action decides most of the reward or the target equals the current policy for most users.

Both policies are estimated on the same resamples of clusters. When the two choose the same action for many users, their separate intervals can overlap while the difference interval lies above 0, so the policies are compared by the difference.

Logs with fewer than two clusters stop the command with an error. With fewer than 50 clusters, or fewer than 50 in which the two policies' weights differ in some round, the intervals can be too narrow, and the output carries a warning. When some resamples hold no round with a weight above 0, SNIPS keeps its value, its `ci_low` and `ci_high` are `null`, in its `difference` too, and a warning gives the number of such resamples. A policy whose weights are all 0 never chooses a logged action and stops the command with an error.

## Reading the output

- `estimates`: each estimator's value with its 95% interval (`ci_low`, `ci_high`). The intervals hold the outcome model fixed, so they leave out its fitting noise and understate the uncertainty, above all of DM: in 1,000 simulated logs of 1,000 users, DM's intervals contained the true difference in 12% with a model of the right form and in 5% with one that lacks an interaction, and DR's in 95% and 94% ([D103](docs/DECISIONS.md)). With the current policy's columns, each estimator also has `current`, the current policy's value, and `difference`, the target's value minus `current` with its 95% interval (`value`, `ci_low`, `ci_high`).
- `inconclusive`: true when at least one pair of the target's intervals, four or without the outcome model's columns two, does not overlap, that is when the largest `ci_low` is above the smallest `ci_high`; an empty SNIPS interval is left out ([SPEC Section 5](docs/SPEC.md)). When it is true and `verdict` is not `unreadable`, the outcome model or the weights are off, and `verdict` does not rest on DM.
- `effective_size`: $(\sum w)^2 / \sum w^2$ over the weights. When it is far below `rounds`, a small share of the rounds carries most of the weight; below 50, the output carries a warning, since a few rounds then decide IPS, SNIPS and, with the outcome model's columns, DR.
- `rounds`: the number of rows. `clusters`: the number of distinct cluster ids, the independent units the intervals resample. `max_weight`: the largest weight.
- `mean_weight`: the mean of the weights `target_prob / propensity`, as `value`, `ci_low` and `ci_high`, with the 95% interval over the same resamples. When the propensities are right and the logging policy gives every action the policy chooses a probability above 0, its expected value is 1. Further from 1 than `warns_beyond`, it adds a warning ([D105](docs/DECISIONS.md)). An interval that only excludes 1 does not: with right propensities that of one of the two policies did in 10% of runs with 200 users, as the target's does in the example ([D100](docs/DECISIONS.md)).
- `current_effective_size`, `current_max_weight` and `current_mean_weight`: the same for the current policy, whose weights are `current_prob / propensity`.
- `warns_beyond`: 5 standard errors of the mean weight, `null` with fewer than 50 users. Fewer pushes widen it, as do users with a large share of them and, for a mean weight below 1, one low `propensity` anywhere in the log: if the sender picks any template with less than 10%, add `propensity_target`, which takes its place for the target. Without the column, a template that was never sent warns in a segment of more than 100 pushes at a lowest propensity of 0.2, or 2,475 at 0.01, and more when a user's template is drawn once and kept. With it the users who got it are counted too: one of three segments warns from 34 users on at 0.25, or 830 at 0.01 ([D108](docs/DECISIONS.md)). A template sent at a fifth of its stated share can stay silent where a few accounts hold much of a segment: where `warns_beyond` is above 0.5, run once more without the column, which shows this unless a low `propensity` hides it.
- `segments`: for each `segment` its `rounds`, `clusters` and mean weights, each with its `warns_beyond`.
- `cost_per_push`: with a column `cost`, the mean cost taken off each push. If `reward` was already less the cost, it is now taken off twice, and where the most common reward is below 0 a `note` says so.
- `verdict`: with the current policy's columns, whether the target beats the current policy ([below](#the-verdict)). `reason`: after `cannot_tell`, to which side it leans, what to do and why. `lacks`: each count of the log that falls short, with the number needed.
- `note`: a mean weight below 1 within `warns_beyond` that chance does not explain, and how to tell a template that the log lacks from a wrong column: `target_prob` too low or `propensity` too high. The output cannot tell these two apart. A `propensity` too high lowers the mean weight of the current policy too, unless `current_prob` is a copy of it. Another `note` names a cost that is taken off twice. The verdict reads neither ([D119, D122](docs/DECISIONS.md)).
- `warning`: present only with fewer than 50 clusters, an effective size below 50 for either policy, intervals of IPS, SNIPS and DR that do not all overlap for either policy, difference intervals of theirs on opposite sides of 0, a mean weight away from 1 for either policy on the log or in a segment, a `propensity_target` of 0 or too few users with the target's template, with the current policy fewer than 50 clusters in which the two policies' weights differ, or resamples that leave SNIPS without a value, and then also printed to stderr as one line. In simulations the 95% intervals of IPS, SNIPS and DR covered a policy's value in 93% to 95% of runs with 50 to 1,000 users and in 84% with 20 ([D089](docs/DECISIONS.md)). With a strong user effect they covered it in 93.2% to 95.8% of the runs without a warning, with 60, 100 and 150 users, and the difference intervals of IPS and DR the true difference in 94.4% to 96.2%, with 100 and 150 ([D101](docs/DECISIONS.md)).

### The verdict

`verdict` reads the `difference` of IPS, of SNIPS and, with the outcome model's columns, of DR ([why these](docs/METHODS.md#141-estimators)).

| `verdict` | It means | What to do |
|---|---|---|
| `target_better` | All these intervals lie above 0 | See below what can still be wrong |
| `target_worse` | All lie below 0 | The same |
| `cannot_tell` | The log leaves the question open. It does not say that the policies are equal | Read the `reason`: log for as long as it says, or compare policies that differ more |
| `unreadable` | A `warning` says what makes the numbers unreliable | See [After a warning](#after-a-warning) |

"It leans to `target_worse`" means that all these intervals lie below 0. That is a hint and no direction. The `reason` names the count that is furthest from enough, and `lacks` holds all that fall short:

- `pushes` and `rewards`, where the two policies differ: 50 pushes and 20 rewards other than the most common one. The pushes of a user who keeps one template count as one ([D111, D112](docs/DECISIONS.md)).
- `rewards_by_size`, for a direction against the policy that fewer pushes show, mostly the new one. The largest amounts are the ones a log is most likely to lack, and without them that policy looks worse than it is. It takes rewards that count by size as 20 equal ones ([D114](docs/DECISIONS.md)).

Without `lacks` an interval simply holds 0, and four times as many users halve its width.

"About 5 times as much log" is a quarter more than the counts ask for. At that length 18% of the simulated logs still fell short, and 41% without the quarter. Where `rewards_by_size` falls short it says "at least": 81% of those logs still fell short at that length, since often the difference shrinks as the log grows. With other rewards of different sizes, as amounts, it adds that it can take far more: 17% still fell short, but a longer log can come to lack `rewards_by_size` ([D118, D122](docs/DECISIONS.md)). Enough of each count is no promise of a direction: the intervals can still hold 0. Fix how long you log, and read the verdict once, at the end. Reading it again and again and stopping at the first direction gives a wrong one more often.

A run with a reward of 1 for every purchase answers whether more people buy. It says nothing about revenue: a policy that sells more and smaller can win there and lose money.

If `reward` already holds the costs, nearly every push has a reward of its own and the purchases no longer count. Put the cost into `cost` ([D115, D116](docs/DECISIONS.md)).

What is still wrong without a warning, in simulated logs without an outcome model. But for one team's revenue, the row in which the sender picks the new policy's template with 1% to 10%, and the last row, the policies are drawn at random; for one pair close in value the share can be far higher. In all other logs the verdict is `cannot_tell` or `unreadable`.

| Logs, users x pushes of each | Wrong direction | Right one |
|---|---|---|
| Right probabilities, 6,000 x 20 | 0.4% | 44% |
| Right, a reward in 0.5% to 3% of pushes, 200 x 5 | 0.2% | 0.3% |
| The same, 1,000 x 5 | 0.9% | 4.9% |
| Right, amounts in 0.5% to 3% of pushes, a few of them far above the rest, 1,000 x 5 | 0% | 1.2% |
| The same, 5,000 x 5 | 0.2% | 4.2% |
| Right, amounts in 0.1% to 0.5% of pushes, with their cost in `cost`, 5,000 x 5 | 0.1% to 0.9% | 3.0% to 6.0% |
| Right, one team's revenue, a new policy that earns 10% less, 2,000 x 10 | 0% | 0% to 8% |
| The same, a new policy that sells fewer and larger and earns 10% more | 0% to 0.5% | 0.3% to 9% |
| The same, one that sells fewer and larger and earns up to 21% more or less, with amounts close to each other | 2.5% | 15% |
| The same, a new policy that sells alike and earns the same, 2,000 and 20,000 x 10 | 0.8% to 6.5% | |
| The same, a new policy that sells fewer and larger and earns the same, 2,000 and 20,000 x 10 | 0% to 19% | |
| Right, one policy's templates sent with 0.1% to 0.3% in some segments and the policies alike in the others, 100 to 2,000 x 5 | at most 0.2% | at most 0.3% |
| Right, one policy's templates sent with 0.1% to 0.3% in two segments, the policies different in all and in what they earn, 1,000 x 5 | 1.4% | 2.4% |
| The same, 3,000 x 5 | 2.9% | 5.3% |
| Right, the new policy's template sent with 1% to 10% to 5% or 15% of the users and with 50% to the others, both policies earn the same, opens in 2% to 10% of pushes, 2,000 and 10,000 x 4 | 0% to 29% | |
| Another model's probabilities, with odds typically 5% to 35% off, 6,000 x 20 | 0.2% to 0.3% | 10% to 41% |
| `target_prob` 5% too low, which hides a gain, 6,000 x 20 | 0.3% | 13% |
| Right, one team's revenue, joined with order lines: the orders of the worse policy have 5 lines on average and the others 1, 2,000 x 10 | 3% to 82% | 0% |
| The same, 20,000 x 10 | 0% | 0% |
| `propensity` as each template's share of the whole log, after a change of the sender, 2,000 x 5 | 98% | 0% |

The 19% come from a new policy whose purchases are few and hold some very large amounts, in a log whose other amounts are close to each other: 0.4 purchases for one of the policy you run, 2,000 users. With 20,000 users it is 9% to 13%. The verdict is nearly always `target_worse`, and nothing in the output warns ([D121](docs/DECISIONS.md)). If your new policy is meant to sell fewer and larger, look at its largest purchases before you drop it; no rule for what to do then has been checked.

The 29% come from a new policy whose template the sender picked with 1% for 15% of the users, in logs of 10,000 users with opens in 2% of the pushes. The few opens it would have there are mostly missing from the log, so it looks worse than it is, and nothing in the output warns. In the row where the policies are alike in the other segments, nearly every log lacks `pushes` or `rewards` or is `unreadable`; here the other users fill these counts. Before you act on `target_worse`, count the rewarded pushes with the new policy's template in the segments where the sender hardly ever picked it. With none, give the verdict no weight. If your rewards are below 0, such as -1 for an opt-out, the missing ones make the new policy look better than it is: `target_better` is then the wrong one, as often, and the opt-outs are what to count. `target_worse` came, wrongly, in 24.1% of the simulated logs with none and in 1.6% of those with one or more, at most 4.9% in one kind of log ([D126](docs/DECISIONS.md), [`rare_rates.txt`](ope/tests/rare_rates.txt)).

Joined with order lines, 82% of the logs named the wrong policy where the two differ for 30% of the users and by 10%. In 88% to 97% of the logs of the other two teams, and in all logs with 20,000 users, the repeated rows moved the mean weight away from 1 and the verdict was `unreadable`. [Count the equal rows](#your-own-logs) before you run the command ([D123](docs/DECISIONS.md)).

The last fault of the table keeps the mean weight at 1. `segment` shows it only if it holds what the sender went by, here the period ([D105](docs/DECISIONS.md)). Where `warns_beyond` is 1 or more, a mean weight of 0 can come without a warning. A direction in favour of the policy that fewer pushes show can rest on a few large amounts without a `reason`.

### After a warning

- Fewer than 50 clusters: log more users, since more pushes to the same ones hardly help. Where a cluster is a segment and a day, it takes 50 of those.
- A mean weight away from 1: look up the probability with which the sender picked each template in the segment named, and check that policy's column. `current_prob` written as 1 in every row gives 3 where the sender picked one of three templates. Below 1, look for a frequency cap, a holdout group, dropped rows or an older model's probabilities. At 0 the sender never sent that template there: change the target there or collect such pushes. Right propensities can warn too: when a few users have most of the pushes, when segments were made from opens within the log, or when users keep one template in one segment and get a new draw for each push in the others.
- Difference intervals on opposite sides of 0: look for a policy whose probabilities are all too high or too low by the same share, which moves IPS and not SNIPS. If they are right, look for a segment that hardly ever got a policy's templates, where its mean weight is below 1.
- Intervals that do not all overlap, with a mean weight close to 1: add `segment` and check that `q_logged` and the policy's q column come from the same model.
- A low effective size: check the propensities of the rounds with the largest weights. If they are right, the estimate needs more rounds or a logging policy closer to the target.

## From Python

Save this as `script.py`:

```python
from pathlib import Path

from push_lab_ope import estimators, logs

logged = logs.read_logs(Path("logs.csv"))
print(estimators.evaluate(logged, samples=1000, seed=0))
```

Then run it with `python script.py` in the environment where the package is installed.

`logs.read_logs` returns the rounds summed per cluster as an `estimators.Clusters`, which `evaluate` takes as it takes a `Logged`. `estimators.Logged(reward, weight, q_logged, q_target, cluster)` takes NumPy arrays of rounds directly, of integers, booleans or floats, which it reads as float64, with integer cluster ids and `None` for both `q_logged` and `q_target` without an outcome model; the keyword argument `current_weight` (`current_prob / propensity`) adds the current policy, with `q_current` when `q_logged` and `q_target` are given and without it when they are `None`. `segment` takes a label for each round, `propensity` and `propensity_target` the probabilities and `cost` the costs. `Logged.clusters()` gives its `Clusters`. `Logged` reads each array by position, so a pandas Series is read in its order whatever its index. A list, an array with more than one dimension or another length than `reward`, a value that is not a finite number outside `cluster` and `segment`, a weight below 0 or a propensity outside (0, 1] stops `Logged` with an error that names the field, and `evaluate` stops with an error for `samples` below 100 or `seed` below 0, as the command does for `--samples` and `--seed`. The public interface of version 0.5.1 is:

- `push_lab_ope.estimators`: `Logged`, `Clusters`, `point`, `evaluate`, `bootstrap`, `summarize`, `effective_size` and `ESTIMATORS`
- `push_lab_ope.logs`: `read_logs` and `main`, the function behind `push-lab-ope`

Every other module can change in any version.
