# push-lab-ope

`push-lab-ope` reads your push notification log and says whether a new rule for what to send would beat the one you run, before you send anything. It is for teams whose sender picks messages at random and logs the probability of each pick.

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

The example log holds 5 pushes to each of 200 users. That is too few to say which of two rules is better, and the `reason` says what more users would bring. IPS is the estimate that weights each push by how much more, or less, often the new rule sends that message.

| `verdict` | Meaning |
|---|---|
| `target_better`, `target_worse` | the new rule is better, or worse: every interval of the difference lies on one side of 0 |
| `cannot_tell` | the log leaves it open, and `reason` says what it lacks |
| `unreadable` | the numbers cannot be trusted, for example because the logged probabilities look wrong, and `warning` says why |

`target_worse` can be wrong without a warning where your sender hardly ever picked the new rule's message for part of the users: count the opens or purchases of that message there, and with none give the verdict no weight. With rewards below 0, such as -1 for an opt-out, that holds for `target_better` ([why](https://github.com/sHyanorn/push-lab/blob/main/USAGE.md#the-verdict)).

## Your own log

1. Download [`push_log.py`](https://github.com/sHyanorn/push-lab/blob/main/ope/examples/push_log.py). At its top, name the columns of your log and the rule you want to try. `TIME` names the time or an id of the push, or is `""` if the log has neither.
2. Run `python push_log.py push_log.csv`. Without a file it runs on a synthetic log.
3. Of the two verdicts it prints, follow the one with an outcome model. It gives a direction only where the other gives the same one and a third estimate agrees. If only the one without gives a direction, log for longer.

The log needs the time, the user, the segment that sets the probabilities of the messages, the message sent, the probability of that pick, and what came of it: an open or an amount, with the cost of the push in a column of its own. Write one row per push, with the total of its order once. Where each order line has an amount of its own, add them up. After a join with a table of order lines, a row for each line turned the verdict round in 21 of [24 simulated logs](https://github.com/sHyanorn/push-lab/blob/main/ope/tests/joined_logs.txt). `push_log.py` stops at such a log by the time or an id of the push, given before the join. The command does not see it. [USAGE.md](https://github.com/sHyanorn/push-lab/blob/main/USAGE.md) explains each column and field, the use from Python and what can still be wrong without a warning.

The script tries rules that send each segment one message. If yours goes by something else, such as a feature of the user, or picks at random with shares of your own, write the file of USAGE.md yourself: `target_prob` is the probability that your rule gives the message sent.

- It estimates both rules with IPS and SNIPS, and with DR if you add the predictions of an outcome model. The 95% intervals resample whole users.
- Use it to choose what to send. To choose how often, run a randomized test: when pushes annoy users, such estimates [favor sending too many](https://github.com/sHyanorn/push-lab#what-the-lab-found).
- To ask whether the interval of a single rule can be trusted on your log, use [ope-checks](https://github.com/sHyanorn/ope-checks).

It needs Python 3.10 or later and NumPy 1.21.2 or later, except 1.23. MIT licensed, part of [push-lab](https://github.com/sHyanorn/push-lab).
