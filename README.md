# push-lab

[![CI](https://github.com/sHyanorn/push-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sHyanorn/push-lab/actions/workflows/ci.yml?query=branch%3Amain)

This is a lab on push notifications: which text to send, whom to push and how often, studied on public data and in a simulator.

**To ask whether a new rule would beat yours on your own log, use [ope-checks](https://github.com/sHyanorn/ope-checks)** ([how](#ask-your-own-log)). It takes over from `push-lab-ope`, the package in [`ope/`](ope). The lab found:

<!-- results:summary -->
- **A bandit that picks the reminder text raises the share of reminders followed by a completed session from 12.95% to 13.12%.** It was scored against random text on 114,486,159 logged Duolingo reminders; a session counts within two hours.
- **At our default setting a daily push costs active users. It pays where pushes annoy less, or are opened more often.** Of 13 parameters varied one at a time in a simulator, no other changes the answer.
- **Half as many pushes, sent by predicted uplift, beat a daily push in 43 of 64 simulated settings** and lose in 19.
<!-- /results:summary -->

The first comes from randomized real data, the other two from a simulator. [The table below](#what-the-lab-found) gives the intervals and the tier of evidence of each finding.

## What the lab found

A bandit for the text helps a little. How often to push depends on how much pushes annoy users, which no log here shows. Brackets give 95% intervals.

<!-- results:findings -->
| # | Finding | Evidence |
|---|---|---|
| 1 | **Which text to send.** A bandit that learns which template works raises completed sessions per reminder by 0.00174 (0.00126 to 0.00221) over random choice. A penalty for repeating a recent template adds nothing measurable: +0.00029 (−0.00002 to 0.00061). | Tier A. Real logs: 114,486,159 Duolingo reminders over 18 days, each with a template drawn at random |
| 2 | **Whether to push daily.** At our default setting a daily push changes the daily active share by −2.3% (−2.4% to −2.2%) against no pushes. It gains only where pushes annoy users less or are opened more often. | Tier C. Simulator: 61 settings over 13 parameters, one changed at a time |
| 3 | **Whom to push at half the volume.** Sending by predicted uplift changes active days per user by +0.093 (0.052 to 0.136) on average against a daily push. Sending by predicted response does slightly better still. | Tier C. Simulator: 64 settings, all parameters varied together |
| 4 | **How often to push cannot be read from a daily log.** When pushes annoy users, the usual estimate favors sending too many, because it misses the visits that a push costs later. At our default setting none of the estimators we tried puts it right, so compare volumes in a randomized test. | Tier C. Simulator: 24 settings, and 8 in a study of estimators that follow users over days |
| 5 | **Simple models win twice.** A fine ranker orders random exposures worse than the two-tower score it refines, and a T-learner targets visits worse than a plain response model. | Tier A. Real randomized data: KuaiRand and Criteo |
| 6 | **The estimators fell short of a known click rate on one campaign of three.** There IPS gives 0.891 (0.815 to 0.966) of it and DR 0.897 (0.824 to 0.975), and the data do not show why. On the two others IPS gives 0.948 (0.867 to 1.033) and 1.004 (0.917 to 1.099). | Tier A. Real logs: Open Bandit Dataset; the two others from [ope-checks](https://github.com/sHyanorn/ope-checks) |

Before the runs we wrote down the [story](docs/SPEC.md) we expected: fewer pushes, sent by predicted uplift, keep more users active. It holds only in part. The [report](https://shyanorn.github.io/push-lab/) gives each finding in full, with its charts and limits, and the outcome of each item of the story.
<!-- /results:findings -->

The tier in the table says what kind of evidence a finding rests on, and what it can support:

<!-- results:evidence -->
| Tier | Evidence | Can support | Cannot support | Claims |
|---|---|---|---|---|
| A | Randomized real data: KuaiRand random exposures, Hillstrom, Criteo, Open Bandit Dataset, Duolingo notification logs | A component ranks or targets better in that domain; on the Open Bandit Dataset, how close an off-policy estimator comes to a known policy value; on the Duolingo logs, the value of one notification under a template policy given the logged histories | Push outside the Duolingo logs; volume fatigue or long-term effects | 17 |
| B | Off-policy estimate on real logs from an estimator first validated against a known answer | The value of a new policy within the support of the logging policy | Policies outside that support; long horizons | 0 |
| C | Simulator runs with a sensitivity sweep | Policy A beats B across a stated share of assumptions, or flips at a stated threshold | Real-world effect sizes | 53 |

The project has no Tier B result: no estimator passed the check on the full Men's campaign of OBD, the only real logs with two policies and known propensities here.
<!-- /results:evidence -->

[![Report](docs/report.png)](https://shyanorn.github.io/push-lab/)

## Ask your own log

ope-checks reads the log of a sender that picks messages at random and logs the probability of each pick. It says whether a new rule would do better, before you send anything. Name your columns, and in `rule` the message for each segment:

```bash
pip install "ope-checks>=0.7.0" pandas
```

```python
import pandas as pd
from ope_checks import Log, compare_policies

df = pd.read_csv("push_log.csv", parse_dates=["time"])
rule = {"new": "tips", "casual": "streak", "active": "streak"}
log = Log(
    reward=df.opened,
    time=df.time,
    propensity=df.probability,
    action=df.template,
    target=(df.template == df.segment.map(rule)).astype(float),
    impression=df.user,
)
result = compare_policies(log, minutes="impressions", segment=df.segment)
print(result.verdict, result.reason, sep="\n")
```

Write one row per push, with the total of its order once. `segment` is the group that sets the probabilities of the messages, `probability` is that of this pick, and `opened` is an open or an amount. Holding a push back is a template too, with a row of its own.

The [README of ope-checks](https://github.com/sHyanorn/ope-checks#readme) explains each verdict and what can be wrong. For files of `push-lab-ope`, see [its page](ope/README.md). Use either to choose what to send. To choose how often, run a randomized test (finding 4 above).

## How it works

Everything that real randomized data can answer is measured there: the text on Duolingo's reminder logs, ranking on KuaiRand, uplift models on Hillstrom and Criteo, and the estimators on the Open Bandit Dataset. No public dataset here randomizes how often or when to push. A simulator built from KuaiRand compares those rules, each over many settings.

The numbers above and in the report are generated from [`results/`](results). Formulas and assumptions are in [docs/METHODS.md](docs/METHODS.md), and every decision, with what was fixed before each run, in [docs/DECISIONS.md](docs/DECISIONS.md).

## Run the lab

You need Python 3.14 and [uv](https://docs.astral.sh/uv/). It runs on 4 CPU cores without a GPU.

```bash
uv sync
uv run pytest                                   # synthetic fixtures and the committed results; no downloads
uv run python -m push_lab.data.download         # datasets into data/raw, checksums verified
uv run python -m push_lab.data.download --only duolingo  # optional Duolingo logs, 9.35 GB; prepare takes the same flag
uv run python -m push_lab.data.prepare          # Parquet into data/processed
uv run python -m push_lab.report.build          # report in site/ and the README numbers
```

[docs/PIPELINE.md](docs/PIPELINE.md) lists every step with what it reads and writes. The [demo notebook](notebooks/demo.ipynb) recomputes the main summaries from the committed results.

## Limits

- The simulator shows which rule wins under stated assumptions. It gives no effect sizes for a real app, and it does not read the text of a push.
- The findings on daily pushes and on estimates from a log vary one parameter at a time. Several that change together can give another answer.
- The Duolingo result is for one reminder, given what each user got before. A rule in use would change that history.
- Fitted models, and the numbers that follow from them, differ between machines ([D053](docs/DECISIONS.md)).

The [report](https://shyanorn.github.io/push-lab/#limits) lists the others.

The code is under the [MIT licence](LICENSE). The datasets are not in the repository and keep their own licences: see [DATA_SOURCES.md](DATA_SOURCES.md).
