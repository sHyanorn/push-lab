# Off-policy estimates for your own logs

`push-lab-ope` reads logged rounds from a CSV file and estimates the value of a target policy with the estimators of [METHODS 14.1](docs/METHODS.md): IPS and SNIPS, and DM and DR when the file has an outcome model's predictions. Given the policy you run now, it also estimates the difference between the target and that current policy. Each estimate has a 95% percentile interval over 1,000 bootstrap resamples of whole clusters, such as users. It is the package `push-lab-ope` in the `ope/` folder of this repository, which needs Python 3.10 or later and NumPy 1.21.2 or later, and none of the lab's other dependencies.

## Install

```bash
pip install "push-lab-ope @ git+https://github.com/sHyanorn/push-lab#subdirectory=ope"
```

The package is not on PyPI yet, so this installs main, which needs [Git](https://git-scm.com/). pip installs it into the current environment, keeping a NumPy of version 1.21.2 or later that is already there. On Linux with Python 3.14 the environment then takes 53 MB, almost all of it NumPy. With [uv](https://docs.astral.sh/uv/), `uv pip install "push-lab-ope @ git+https://github.com/sHyanorn/push-lab#subdirectory=ope"` does the same, and `uvx --from "git+https://github.com/sHyanorn/push-lab#subdirectory=ope" push-lab-ope` runs the command without installing it into an environment.

## Run the example

```bash
push-lab-ope --example
```

The example is synthetic: 200 users with 5 rounds each, in which the logging policy picks no notification, template A or template B with probability 1/3 each. The target policy sends B to active users and A to the others; its true value is 0.31. The current policy, to which the target is compared, sends A to everyone; its true value is 0.28. On these 1,000 rounds the difference intervals of IPS and DR both contain 0, so `verdict` is `cannot_tell`: the logs leave open which policy is better. [`ope/tests/example_logs.py`](ope/tests/example_logs.py) writes the file and states how it is built. The output, from [`ope/tests/example.json`](ope/tests/example.json):

```json
{
 "verdict": "cannot_tell",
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
 "mean_weight": {"value": 0.915, "ci_low": 0.8339249999999999, "ci_high": 0.999},
 "current_effective_size": 328.0,
 "current_max_weight": 3.0,
 "current_mean_weight": {"value": 0.984, "ci_low": 0.9, "ci_high": 1.068}
}
```

The command prints each number on a line of its own; here each estimate takes three lines. On another machine the last digits can differ, since a matrix product can round differently; CI checks the output on Linux, macOS and Windows, with the lowest and the highest NumPy allowed, against this file to within 1e-12.

## Your own logs

```bash
push-lab-ope logs.csv
```

The first three lines of the example's file, [`logs.csv`](ope/src/push_lab_ope/example/logs.csv), show the format; the tables below describe each column:

```csv
cluster,reward,propensity,target_prob,q_logged,q_target,current_prob,q_current
user-000,0.0,0.3333333333333333,0.0,0.0392156862745098,0.09259259259259259,0.0,0.09259259259259259
user-000,0.0,0.3333333333333333,1.0,0.09259259259259259,0.09259259259259259,1.0,0.09259259259259259
```

The file is UTF-8 CSV with a header and one row per logged round; blank lines are skipped. It must have the first four of these columns, and the last two together or not at all, in any order; other columns are ignored.

| Column | Meaning |
|---|---|
| `cluster` | Rounds with the same id are resampled together: use the user id, or a different id per row if rounds are independent. Any text |
| `reward` | The reward of the round |
| `propensity` | The probability $b(a_i \mid x_i)$ with which the logging policy chose the logged action, in (0, 1] |
| `target_prob` | The probability $\pi(a_i \mid x_i)$ that the target policy chooses the logged action, in [0, 1]: 1 or 0 for a policy that always picks one action; for a policy that picks at random, the probability it gives the logged action in that round's context |
| `q_logged` | Your outcome model's prediction of the reward for the logged action, $\hat q(x_i, a_i)$ |
| `q_target` | Its prediction for the target policy, $\hat q(x_i, \pi) = \sum_a \pi(a \mid x_i)\, \hat q(x_i, a)$ |

- The weight of a round is `target_prob / propensity`. Write the propensities at full precision: a propensity of 1/3 rounded to 0.333333 gives weights of 3.000003.
- `q_logged` and `q_target` are the predictions of an outcome model that you fit yourself; the command fits none. They give DM, the mean of the model's predictions for the target, and DR, which corrects IPS with them and stays unbiased if either the propensities or the model is right (METHODS 14.1). Without them the output gives IPS and SNIPS alone: `estimates` has no `DM` or `DR` key, and from Python `point` leaves the two out and `bootstrap` gives NaN in their columns. `inconclusive` then compares only IPS and SNIPS, so it no longer checks the weighted estimates against the model. They must come from a model that did not see the round, for example with 2-fold cross-fitting by user, where each fold's rows are scored by the model fitted on the other fold, as in [METHODS 14.1](docs/METHODS.md#141-estimators).
- The estimators assume that the logged propensities are the true ones, that the logging policy gives every action the target may choose a probability above 0, and that a round's reward depends only on its own context and action (METHODS 14.1).
- A missing column, one of `q_logged` and `q_target` without the other, a column it reads named twice in the header, a row with the wrong number of fields, an empty cluster id, a value that is not a finite number or exceeds 4.49e307 in absolute value, a propensity or policy probability outside its range, a propensity so small that the square of a weight is not a finite number, such as 1e-200 under a policy probability of 1, or rewards or q values whose sums in a cluster are too large for the estimates to be finite numbers stops the command with a message that names the line or the column, and it exits with status 1. A missing column also shows the header as read, so a file separated by semicolons shows its whole header as one column; a file that is not UTF-8 stops at the first line that is not, with a note to save the file as UTF-8. The assumptions above are not checked.
- `--samples` sets the number of bootstrap resamples (default 1000, at least 100) and `--seed` their seed (default 0, at least 0). `--help` lists the columns and links this page, and `--version` prints the version installed, also `push_lab_ope.__version__` in Python.
- The command adds the rounds to sums per cluster as it reads them, so its memory grows with the number of clusters, not of rounds: a file of 10 million rounds of 1 million users peaks at 0.8 GB, most of it for the resamples.

To compare the target with the policy you run now, the current policy, add `current_prob` in the form of `target_prob` and, in a file with `q_logged` and `q_target`, `q_current` in the form of `q_target`. A file with the outcome model's columns and only one of `current_prob` and `q_current`, or with `q_current` and without the outcome model's columns, stops with an error.

| Column | Meaning |
|---|---|
| `current_prob` | The probability $\pi_0(a_i \mid x_i)$ that the current policy chooses the logged action, in [0, 1] |
| `q_current` | With `q_logged` and `q_target` only: your outcome model's prediction for the current policy, $\hat q(x_i, \pi_0) = \sum_a \pi_0(a \mid x_i)\, \hat q(x_i, a)$ |

The output then gives, for each estimator, the current policy's value and the difference target minus current with its 95% interval. Both policies are estimated on the same resamples of clusters. When the two choose the same action for many users, their separate intervals can overlap while the difference interval lies above 0, so the policies are compared by the difference, which `verdict` reads as the last paragraph of [Reading the output](#reading-the-output) describes.

Logs with fewer than two clusters give no intervals: the command stops with an error that gives the number of clusters. With fewer than 50 clusters the intervals can be too narrow, and the output carries a warning that gives the number of clusters. The difference draws on the clusters in which the two policies' weights differ in at least one round, so fewer than 50 of those add a warning that gives their number. With few clusters whose rounds have a weight above 0, some resamples contain none of them, and SNIPS has no value there. SNIPS then keeps its value, but its `ci_low` and `ci_high` are `null`, in its `difference` too, and a warning gives the number of such resamples; the other estimators keep their intervals. More clusters with a weight above 0 make this less likely. A target or current policy whose weights are all 0 never chooses a logged action, and the command stops with an error that says so.

## Reading the output

- `estimates`: each estimator's value with its 95% interval (`ci_low`, `ci_high`). The intervals hold the outcome model fixed, so they leave out its fitting noise and understate the uncertainty of DM and DR (METHODS 14.1). With the current policy's columns, each estimator also has `current`, the current policy's value, and `difference`, the target's value minus `current` with its 95% interval (`value`, `ci_low`, `ci_high`).
- `inconclusive`: true when at least one pair of the intervals, four or without the outcome model's columns two, does not overlap, that is when the largest `ci_low` is above the smallest `ci_high`; an empty SNIPS interval is left out. The estimators then disagree beyond their intervals, and the lab reports the estimate as inconclusive ([SPEC Section 5](docs/SPEC.md)).
- `effective_size`: $(\sum w)^2 / \sum w^2$ over the weights. When it is far below `rounds`, a small share of the rounds carries most of the weight; below 50, the output carries a warning, since a few rounds then decide IPS, SNIPS and, with the outcome model's columns, DR. One round with a propensity of 1e-9 written by mistake among 61 gives an IPS of 16 million and an effective size of 1.
- `rounds`: the number of rows. `clusters`: the number of distinct cluster ids, the independent units the intervals resample. `max_weight`: the largest weight.
- `mean_weight`: the mean of the weights `target_prob / propensity`, about 1 when the propensities are right; when its interval lies far from 1, check how the propensities were written. It is given as `value`, `ci_low` and `ci_high`, with the 95% interval over the same resamples. When the propensities are right and the logging policy gives every action the policy chooses a probability above 0, its expected value is 1, so an interval far from 1 points to wrong propensities or to actions the logging policy never chooses. With right propensities, the interval of one of the two policies still excluded 1 in 10% of runs with 200 users, as the target's does in the example, and at a level of 99.9% in 2.2% of runs with 30 users and 20 templates, so the output gives no warning for it ([D100](docs/DECISIONS.md)).
- `current_effective_size`, `current_max_weight` and `current_mean_weight`: with the current policy's columns, the effective size, the largest and the mean of its weights `current_prob / propensity`, with the same warning below 50. One propensity of 1e-9 written by mistake among 1,000 rounds, on a round where the current policy chose the logged action, makes its IPS about a million and its effective size 1, while the target's effective size stays as it was.
- `verdict`: with the current policy's columns, `target_better`, `target_worse`, `cannot_tell` or `unreadable`, by the rule of the last paragraph below.
- `warning`: present only with fewer than 50 clusters, an effective size below 50 for either policy, with the current policy fewer than 50 clusters in which the two policies' weights differ, or resamples that leave SNIPS without a value, and then also printed to stderr as one line; when several apply, it gives each. In D089's simulation, with ten templates logged uniformly, five rounds per user, a normal user effect and a constant outcome model, the 95% intervals of IPS, SNIPS and DR for one policy covered its value in 93% to 95% of 300 runs per size with 50 to 1,000 users, and in 84% with 20 users ([D089](docs/DECISIONS.md)). In D101's simulation, with three rounds per user and a user effect of standard deviation 1.5 on the logit of the visit rate, the intervals of IPS, SNIPS and DR covered the target's value in 93.2% to 95.8% of the runs whose output for the target alone carried no warning, with 60, 100 and 150 users, and the difference intervals of IPS and DR covered the true difference in 94.4% to 96.2% of the runs with 100 and 150 users whose output with the current policy carried no warning. With 60 users every output with the current policy carried one, since the two policies differ only for the active half of the users, about 30 clusters; over all those runs the difference intervals of IPS and DR covered 91.1% and 92.5% ([D101](docs/DECISIONS.md)).

`verdict` answers whether the target beats the current policy. It reads the `difference` of IPS and, with the outcome model's columns, that of DR as well. These two are the lab's primary estimators ([METHODS 14.4](docs/METHODS.md#144-pre-registered-decision-rule)): IPS needs no model and is unbiased under the assumptions above, and DR stays unbiased also when the propensities are wrong and the model is right (METHODS 14.1). In D089's simulation the difference intervals of both covered the true difference in 94.7% of runs ([D089](docs/DECISIONS.md)). `verdict` is `unreadable` when `inconclusive` is true, since the estimators then disagree beyond their intervals, or when the output has a `warning`, which names what makes the estimates or their intervals unreliable. Otherwise it is `target_better` when every interval read lies above 0, `target_worse` when every one lies below 0, and `cannot_tell` when the logs leave the question open. After an effective-size warning, check the propensities of the rounds with the largest weights for mistakes, and when a mean weight lies far from 1, check how the propensities were written for all rounds; if they are right, the estimate needs more rounds or a logging policy closer to the target.

## From Python

Save this as `script.py`:

```python
from pathlib import Path

from push_lab_ope import estimators, logs

logged = logs.read_logs(Path("logs.csv"))
print(estimators.evaluate(logged, samples=1000, seed=0))
```

Then run it with `python script.py` in the environment where the package is installed.

`logs.read_logs` returns the rounds summed per cluster as an `estimators.Clusters`, which `evaluate` takes as it takes a `Logged`. `estimators.Logged(reward, weight, q_logged, q_target, cluster)` takes NumPy arrays of rounds directly, with integer cluster ids and `None` for both `q_logged` and `q_target` without an outcome model; the keyword argument `current_weight` (`current_prob / propensity`) adds the current policy, with `q_current` when `q_logged` and `q_target` are given and without it when they are `None`, and `Logged.clusters()` gives its `Clusters`. `Logged` reads each array by position, so a pandas Series is read in its order whatever its index. A list, an array with more than one dimension or another length than `reward`, a value that is not a finite number outside `cluster`, or a weight below 0 stops `Logged` with an error that names the field, and `evaluate` stops with an error for `samples` below 100 or `seed` below 0, as the command does for `--samples` and `--seed`. The public interface of version 0.3.0 is:

- `push_lab_ope.estimators`: `Logged`, `Clusters`, `point`, `evaluate`, `bootstrap`, `summarize`, `effective_size` and `ESTIMATORS`
- `push_lab_ope.logs`: `read_logs` and `main`, the function behind `push-lab-ope`

The lab's own package, push-lab, imports its estimators from this package. Its other modules serve the lab's own studies and can change in any version.
