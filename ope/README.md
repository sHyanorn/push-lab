# push-lab-ope

`push-lab-ope` reads logged rounds from a CSV file and estimates the value of a target policy with the off-policy estimators IPS and SNIPS, and DM and DR when the file has an outcome model's predictions. The reward can be an open or an amount, less what the push cost. Given the policy you run now, the output starts with `verdict`: `target_better` or `target_worse` when the difference intervals of IPS, SNIPS and, with the outcome model's predictions, DR all lie above or all below 0; `cannot_tell` when they do not or when the log holds too little for a direction, with a `reason` that says what it lacks; and `unreadable` with a `warning`, as when the logged probabilities look wrong on the log or in one of the groups named in an optional column `segment`. Each estimate has a 95% percentile interval over bootstrap resamples of whole clusters, such as users. It needs Python 3.10 or later and NumPy 1.21.2 or later, but for 1.23.

This package answers whether the new policy is better than the one you run, from the difference of the two; [ope-checks](https://github.com/sHyanorn/ope-checks) says whether the interval of one policy can be trusted on your log, and its `coverage_check` takes rewards of 0 and 1 only so far.

```bash
pip install push-lab-ope
push-lab-ope --example
```

This installs the newest [release](https://github.com/sHyanorn/push-lab/releases).

[USAGE.md](https://github.com/sHyanorn/push-lab/blob/main/USAGE.md) gives the CSV format, the output and the Python use, and [`push_log.py`](https://github.com/sHyanorn/push-lab/blob/main/ope/examples/push_log.py) goes from a raw push log to `verdict`. The package is part of [push-lab](https://github.com/sHyanorn/push-lab), MIT licensed.
