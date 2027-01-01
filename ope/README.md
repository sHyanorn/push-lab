# push-lab-ope

For a new log use [ope-checks](https://github.com/sHyanorn/ope-checks). Its `compare_policies` answers the question of this package: would a new rule for what to send beat the one you run? 0.5.1 is the last version of push-lab-ope. It can still be installed, and its output is that of 0.5.0.

```bash
pip install "ope-checks>=0.7.0" pandas
```

With the columns that push-lab-ope reads and one more, `time`, which says when each push was sent:

```python
import pandas as pd
from ope_checks import Log, compare_policies

df = pd.read_csv("logs.csv", parse_dates=["time"])
log = Log(
    reward=df.reward,
    time=df.time,
    propensity=df.propensity,
    target=df.target_prob,
    impression=df.cluster,
)
result = compare_policies(log, minutes="impressions", current=df.current_prob)
print(result.verdict, result.reason, sep="\n")
```

- If the file has `segment` or `cost`, pass it to `compare_policies` too, as `segment=df.segment` or `cost=df.cost`. A cost that you leave out is not taken off.
- If it has no `current_prob`, leave `current` out. The new rule is then compared with the sender that wrote the log.
- If you have no times, number the pushes before you join them with any other table, give the numbers as `time`, and leave out `parse_dates`.

[Coming from push-lab-ope](https://github.com/sHyanorn/ope-checks/blob/main/docs/from-push-lab-ope.md) lists every column and field and says where the verdicts differ.

## What is wrong in push-lab-ope

- **A message that your sender hardly ever picked.** Where that is the new rule's message for part of the users, `target_worse` can be wrong without a warning: it was in up to 29% of the [simulated logs of one kind](https://github.com/sHyanorn/push-lab/blob/main/ope/tests/rare_rates.txt). Count the opens or purchases of that message there, and with none give the verdict no weight. With rewards below 0, such as -1 for an opt-out, the same holds for `target_better`. `compare_policies` looks for this and mostly says `cannot_tell`.
- **A push written once for each line of its order.** This turned the verdict round in 21 of [24 simulated logs](https://github.com/sHyanorn/push-lab/blob/main/ope/tests/joined_logs.txt), and the command does not see it. `compare_policies` says `unreadable` where times are to the minute or finer, or are numbers given before the join. It can miss such rows where times are dates, where the numbers were given after the join, and where each line has an amount of its own. So count the rows before and after each join ([more](https://github.com/sHyanorn/ope-checks/blob/main/docs/from-push-lab-ope.md)).

## Who should stay

- **You run 0.5.x in a job.** Nothing changes for it.
- **You have NumPy 1.** ope-checks needs NumPy 2.
- **Your file has `propensity_target`**, and part of the users may never have got the new rule's message, while your sender picks some other message with about 1%. ope-checks, which has no such column, gave a wrong direction on [104 of 200 simulated logs](https://github.com/sHyanorn/ope-checks/blob/main/docs/intervals.md) of that kind.

An outcome model is no reason to stay for the verdict. It never adds a direction here, it only withholds some: in [72,000 simulated logs](https://github.com/sHyanorn/push-lab/blob/main/ope/tests/factor_rates.txt) 53 wrong ones and 498 right ones. Stay if you want the estimates that use the model, DM and DR.

## Reading the output

```bash
pip install push-lab-ope
push-lab-ope --example
```

```json
{
 "verdict": "cannot_tell",
 "reason": "no verdict; the difference can lie on either side of 0. Its widest interval, that of IPS, goes from -0.057 to 0.078. Four times as many users would halve it",
 ...
```

| `verdict` | Meaning |
|---|---|
| `target_better`, `target_worse` | the new rule is better, or worse: every interval of the difference lies on one side of 0 |
| `cannot_tell` | the log leaves it open, and `reason` says what it lacks |
| `unreadable` | the numbers cannot be trusted, and `warning` says why |

[USAGE.md](https://github.com/sHyanorn/push-lab/blob/main/USAGE.md) explains each column and field, the use from Python and what else can be wrong. [`push_log.py`](https://github.com/sHyanorn/push-lab/blob/main/ope/examples/push_log.py) writes the file from a raw push log.

Use either package to choose what to send. To choose how often, run a randomized test: when pushes annoy users, such estimates [favor sending too many](https://github.com/sHyanorn/push-lab#what-the-lab-found).

It needs Python 3.10 or later and NumPy 1.21.2 or later, except 1.23. MIT licensed, part of [push-lab](https://github.com/sHyanorn/push-lab).
