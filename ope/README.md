# push-lab-ope

`push-lab-ope` reads logged rounds from a CSV file and estimates the value of a target policy with the off-policy estimators IPS and SNIPS, and DM and DR when the file has an outcome model's predictions. Given the policy you run now, it also estimates the difference between the two. The output then starts with `verdict`: `target_better` or `target_worse` when the difference intervals of IPS, SNIPS and, with the outcome model's predictions, DR all lie above or all below 0, `cannot_tell` when they do not or when the log holds too few pushes that tell the two apart, which a `reason` then says, and `unreadable` when the output carries a warning, as it does when two of these intervals lie on opposite sides of 0, when the intervals of IPS, SNIPS and DR do not all overlap for either policy or when its mean weight lies away from 1, on the log or in one of the groups named in an optional column `segment`. Each estimate has a 95% percentile interval over bootstrap resamples of whole clusters, such as users. It needs Python 3.10 or later and NumPy 1.21.2 or later, but for 1.23.

This package answers whether the new policy is better than the one you run; [ope-checks](https://github.com/sHyanorn/ope-checks) says whether an interval can be trusted on your log.

```bash
pip install push-lab-ope
push-lab-ope --example
```

This installs the newest [release](https://github.com/sHyanorn/push-lab/releases).

[USAGE.md](https://github.com/sHyanorn/push-lab/blob/main/USAGE.md) gives the CSV format, the output and the Python use, and [`push_log.py`](https://github.com/sHyanorn/push-lab/blob/main/ope/examples/push_log.py) goes from a raw push log to `verdict`. The package is part of [push-lab](https://github.com/sHyanorn/push-lab), MIT licensed.
