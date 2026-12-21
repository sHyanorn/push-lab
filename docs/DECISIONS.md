# Technical Decisions

Entries are in the order they were made. Some entries up to D048 were corrected in place soon after they were written; the history of each is in git. A later entry that amends or supersedes an earlier one is noted in a status line at the end of the earlier entry.

| Id | Decision | Status |
|---|---|---|
| D001 | Python only, static report | Active |
| D002 | Offline only, with evidence tiers | Active |
| D003 | Raw data is not committed | Active |
| D004 | Datasets | Active |
| D005 | Python 3.14 without causalml | Active |
| D006 | Own OPE estimators | Active |
| D007 | faiss-cpu for ANN | Active |
| D008 | LightGBM for fine ranking, two-tower score for coarse ranking | Active |
| D009 | Volume control is separate from ranking | Active |
| D010 | Duolingo data is optional | Active; study registered in D067 |
| D011 | Copy generated once with the Claude API and committed | Active |
| D012 | Statistics conventions | Amended by D029 |
| D013 | Simulator uplift gate is learned inside the simulator | Active |
| D014 | Send-time policy does not read the simulator's profile | Amended by D025 |
| D015 | Data layout, sources and measured cost | Active |
| D016 | Data quality checks | Active |
| D017 | CPU-only torch | Active |
| D018 | HNSW search breadth | Active |
| D019 | Model-internal truncation measures on a user sample | Active |
| D020 | Ranking evaluation cost and first results | Active; variants registered in D085 |
| D021 | Uplift evaluation cost and first results | Amended by D022 |
| D022 | Changes to the uplift evaluation after review | Amended by D055 |
| D023 | Simulator components added or changed against SPEC Section 6 | Active |
| D024 | Simulator inputs: cost and checks | Active |
| D025 | Simulator data choices after review | Active |
| D026 | Delivery policies push from the cascade list | Active |
| D027 | What policies observe | Active |
| D028 | Per-day budget in the primary analysis | Active |
| D029 | Statistics for the policy comparisons | Active |
| D030 | Design choices made after a synthetic replica | Active |
| D031 | Sweep design, users and cost | Amended by D033 |
| D032 | Random streams keyed by purpose | Active |
| D033 | Changes to the design before it was frozen | Active |
| D034 | Policy sweep: cost and results | Active |
| D035 | Copy language and placeholders | Active |
| D036 | Eligible templates and template numbering | Active |
| D037 | Template bandit design | Results in D040 |
| D038 | Generated copy | Active |
| D039 | Template comparisons, pre-registered | Results in D040 |
| D040 | Template comparisons: cost and results | Active |
| D041 | Off-policy evaluation: tiers and units | Superseded in part by D046 |
| D042 | Off-policy checks, pre-registered | Amended by D044, D046 |
| D043 | Off-policy checks: cost and results | Superseded in part by D046, D048; wording corrected by D060 |
| D044 | Amended simulator check, pre-registered | Results in D045; wording corrected by D060 |
| D045 | Amended simulator check: results | Superseded in part by D046, D048 |
| D046 | Corrections after the M7 results | Superseded in part by D048; post hoc block intervals in D063; confirmatory results of ope-checks in D065 |
| D047 | Carryover sweep of the simulator check, pre-registered | Results in D048 |
| D048 | Carryover sweep: results | Active |
| D049 | Report and README are generated from the results | Active |
| D050 | Scope of the reproduce workflow | Amended by D052 |
| D051 | The notebook is checked against its committed outputs | Active |
| D052 | Reproduce workflow as built, and its first runs | Active |
| D053 | Results differ across machines | Qualified by D062 |
| D054 | Mean open probability of pushed items, measured after the fact | Active |
| D055 | One treat-everyone interval decides the budget shares | Active |
| D056 | Implementation notes against METHODS | Active |
| D057 | Sweep labels with refit and seed spread, post hoc | Active |
| D058 | Measurements behind three METHODS corrections, post hoc | Active |
| D059 | One integer seed shared by draws, folds and bootstrap in the off-policy checks | Active |
| D060 | "Paired" in the OBD check, corrected | Active |
| D061 | Crossing intervals are conditional on a crossing | Active |
| D062 | Outputs of the two-tower fit vary between runs | Active |
| D063 | OBD check with ten-minute blocks as resampling units, post hoc | Active; confirmatory results of ope-checks in D065 |
| D064 | Source readings in METHODS 11.2 to 11.4, corrected | Active |
| D065 | Confirmatory OBD results of ope-checks, cited | Active |
| D066 | Long-horizon OPE in the simulator, pre-registered | Active |
| D067 | Duolingo study, pre-registered | Active |
| D068 | Download requests carry a fixed User-Agent | Active |
| D069 | Long-horizon OPE: readings and implementation | Active |
| D070 | Duolingo study: download, conversion and implementation | Amended by D073 |
| D071 | Projected run times of the long-horizon and Duolingo studies | Active |
| D072 | Conversion time of training part 1 and the revised projection | Active |
| D073 | Duolingo conversion: NaN values, repeated letters and summaries from other code | Active |
| D074 | Stop lines of the long-horizon and Duolingo runs | Active |
| D075 | Duolingo study: training precedes test | Active |
| D076 | DL2: a fit that does not converge is not read | Active |
| D077 | DL2: templates never compared | Active |
| D078 | Step of the numerical gradient in the delta method | Active |
| D079 | Long-horizon OPE: the run | Active |
| D080 | Duolingo study: the run | Active |
| D081 | Undefined resamples and coefficients stop the run | Amended by D098 |
| D082 | Repeatability of the LightGBM fits in the off-policy checks | Active |
| D083 | Contextual template policy: pilot on training days, pre-registered | Active |
| D084 | Contextual template policy pilot: the run | Active |
| D085 | Fine-ranker variants after C2, pre-registered | Active |
| D086 | Fine-ranker variants after C2: the run | Active |
| D087 | Version 0.2.0: the estimators on logs of your own | Active |
| D088 | Off-policy intervals need two clusters | Active |
| D089 | Off-policy difference from the current policy, and a warning under 50 clusters | Active |
| D090 | The estimators as a package of their own | Active |
| D091 | Large logs summed per cluster as they are read | Active |
| D092 | push-lab-ope on PyPI | Active |
| D093 | The GitHub release after the PyPI upload | Active; amended 2026-12-19 |
| D094 | A warning when the effective sample size is below 50 | Active; amended 2026-12-19 |
| D095 | One draw of resamples for both policies | Active |
| D096 | The outcome model's columns are optional | Active |
| D097 | Malformed arrays, too few resamples and repeated columns are refused | Active; amended 2026-12-20 |
| D098 | SNIPS without an interval when resamples lack it | Active |
| D099 | A verdict on the target against the current policy | Active |
| D100 | The mean weight of each policy, with its interval and no warning | Active; no level met the rule, so no warning, 2026-12-20 |
| D101 | Coverage with few clusters and a strong user effect | Active; 50 met the rule and stays, 2026-12-20 |

## D001 Python only, static report
- Date: 2026-11-08
- Rationale: the work is modeling and evaluation; a notebook and a static HTML report show it without a server

## D002 Offline only, with evidence tiers
- Date: 2026-11-08
- Rationale: there is no live traffic. Each result is labeled Tier A (randomized real data), B (validated off-policy estimate) or C (simulator with sensitivity sweep), as in SPEC Section 5. Published notification systems report small online effects (about 0.1% to 0.5% DAU in recent papers) and offline estimates that agree least on the longest-horizon metric (Prabhakar et al. 2022: offline-online r² 0.94 for volume, 0.68 for WAU), so the project does not report effect sizes as if they were real

## D003 Raw data is not committed
- Date: 2026-11-08
- Rationale: Criteo (CC BY-NC-SA 4.0) and Duolingo (CC BY-NC 4.0) are non-commercial; Hillstrom states no license. KuaiRand (CC BY-SA 4.0) and the Open Bandit Dataset (CC BY 4.0) allow redistribution with attribution, but one rule for all keeps the repository light. Only download scripts, checksums, synthetic fixtures, generated copy and aggregated results are committed; attributions are in `DATA_SOURCES.md`

## D004 Datasets
- Date: 2026-11-08
- KuaiRand-Pure for recall, ranking and the simulator: 47 MB, downloads non-interactively from Zenodo, and 1,186,059 of its rows are random exposures, enough to split by user between ranker evaluation and the simulator's response model
- Only `tab == 1`: `is_click` means a click in the two-column UI and a valid play in the single-column UI, and 99% of random exposures are tab 1
- Hillstrom for uplift in CI (4 MB). Contrast: women's e-mail against no e-mail
- Criteo Uplift v2.1 from Hugging Face; scikit-uplift's `fetch_criteo` mirror returned 404 on 2026-11-08, and v1 has a known leak. Train on a 10% sample, evaluate on the remaining rows: Diemert et al. (2021) found methods indistinguishable below about 1M test points. The sample is a boolean `train` column in the one Parquet file, drawn with seed 0
- Open Bandit Dataset small sample, Men's campaign, for OPE validation: two logging policies with known propensities
- Rejected: MIND (research-only license), X5 (no license, download may need login), KuaiRec (KuaiRand already provides random exposures)
- Limitation: no dataset links push sends with consumption (SPEC Section 12)

## D005 Python 3.14 without causalml
- Date: 2026-11-08
- Rationale: matches the other projects. causalml 0.18 ships wheels for CPython 3.11 and 3.12 only. torch 2.15, faiss-cpu 1.15.1, EconML 0.17 and its compiled dependencies, implicit, scipy, pyarrow and pandas 3.1 all have 3.14 wheels; LightGBM is a py3 wheel. Meta-learners are short to write on LightGBM, and EconML provides the causal forest
- scikit-learn is pinned below 1.10: scikit-uplift 0.5.1 (dev-only, for metric cross-checks) calls `stable_cumsum`, which 1.10 removes, and EconML already requires it. torch-rechub pins `pandas<3`, so FuxiCTR is the option for a deep CTR model

## D006 Own OPE estimators
- Date: 2026-11-08
- Rationale: Open Bandit Pipeline (obp 0.5.7, released 2023-04) has had no commit since 2022-11 and declares support up to Python 3.10. The estimators are about a hundred lines; obp is a reference and the results in Saito et al. (2021) a check

## D007 faiss-cpu for ANN
- Date: 2026-11-08
- Rationale: wheels for CPython 3.10 to 3.14, MIT. hnswlib 0.8.0 on PyPI is source-only and needs a compiler in CI. With 7.5k items exact search is cheap, so HNSW recall is measured against it; the index matters at KuaiRand-1K scale (optional)

## D008 LightGBM for fine ranking, two-tower score for coarse ranking
- Date: 2026-11-08
- Rationale: LightGBM is strong on tabular features, fast on CPU and MIT. The two-tower score is already computed for recall, so the coarse stage costs nothing extra. With 7.5k items the fine ranker can also score the full pool, which measures what truncation loses; at KuaiRand-1K scale it could not. A deep CTR model is optional and must beat LightGBM on the random-exposure half

## D009 Volume control is separate from ranking
- Date: 2026-11-08
- Rationale: following Zhao et al. (2018), the ranker picks what to send and the policy decides whether to send. Changing one does not confound evaluation of the other. The uplift gate threshold and the budget's Lagrange multiplier are the same dual variable; a single multiplier is optimal only when marginal gains fall with each extra send, which fatigue can break, and the brute-force test checks this

## D010 Duolingo data is optional
- Date: 2026-11-08
- Rationale: it is the only public data from a real recurring notification system, but it is about 9.35 GB compressed, non-commercial, has no user id or template text, and whether its logging propensities allow off-policy replication is not yet verified

## D011 Copy generated once with the Claude API and committed
- Date: 2026-11-08
- Model: a current Claude model, chosen for quality since the cost difference is negligible at six requests; the exact model is recorded in the manifest. The script takes the model as a command-line argument and does not hard-code it. Standard Messages API with structured output; the Batch API can take up to 24 hours, which buys nothing for six requests
- Cost: under 1 USD at 2026-11-08 prices
- Reproducibility: current models do not accept sampling parameters, so a rerun gives different text. The script, prompts and manifest (the model the API reports, effort, request ids, usage, date) are committed with the outputs, and the committed outputs are what the project uses. No key is needed to run anything else, and CI never calls the API
- Source of text: template families filled from fields KuaiRand has (SPEC Section 7). KuaiRec captions do not join KuaiRand ids, MIND is research-only and Duolingo has no template text

## D012 Statistics conventions
- Date: 2026-11-08
- Bootstrap over users, 1,000 resamples, 95% percentile intervals; Holm correction across policy comparisons; every random process takes an explicit seed
- Status: Amended by D029 for the policy comparisons: 10,000 resamples and a per-setting test level

## D013 Simulator uplift gate is learned inside the simulator
- Date: 2026-11-08
- Rationale: models trained on Hillstrom or Criteo cannot score KuaiRand users (different features, different treatments). The simulator runs an epsilon-greedy exploration policy over send or skip, slot and template; the gate is fitted on those logs, and the same logs give the OPE estimators overlap with the target policies. Tier A uplift results validate the methods; the gate's results are Tier C

## D014 Send-time policy does not read the simulator's profile
- Date: 2026-11-08
- Rationale: if one activity profile drove both the policy and the simulator, the policy would win by construction. The simulator uses profiles from 04-22 to 05-08, the policy estimates its own from 04-08 to 04-21, and the sweep adds a shift and noise on top
- Status: Amended by D025: the policy profile starts on 04-09

## D015 Data layout, sources and measured cost
- Date: 2026-11-08
- Layout: downloads in `data/raw/<dataset>/`, Parquet tables in `data/processed/<dataset>/`, both ignored by git; the quality report in `results/data_quality.json` is committed (D016)
- Checksums: KuaiRand-Pure md5 as published by Zenodo; Criteo sha256 is the Git LFS object id published by Hugging Face; Hillstrom and the four Open Bandit Dataset files have no published checksum, so their sha256 was computed on 2026-11-08, the OBD files from a commit of the Open Bandit Pipeline repository pinned in `sources.py`
- Hillstrom is fetched over plain HTTP: the host answers HTTPS with a self-signed default certificate. The pinned size and sha256 detect any change in transit or at the source, and the file is only read as CSV, so the risk is a failed download, not a silent one
- Zenodo ignores Range requests and sends the whole file again; the downloader detects this and restarts the file
- Criteo is converted in 16 MB CSV blocks: 64 MB blocks raised peak memory from 0.9 GB to 2.6 GB with no gain in speed. Blocks are buffered into row groups of about 1M rows, so a `train` filter can skip groups
- Measured on 2026-11-08 in a cloud container (4 vCPU, 15 GB RAM, Linux 6.18, Python 3.14.10), from empty directories; peak memory is the maximum resident set size from GNU time; download times depend on the network

| Step | Size | Time | Peak memory |
|---|---|---|---|
| Download KuaiRand-Pure | 47.4 MB | 36 s | 34 MB |
| Download Hillstrom | 4.0 MB | 0.5 s | 34 MB |
| Download Criteo | 311 MB | 12 s | 34 MB |
| Download OBD sample | 6.6 MB | 0.8 s | 36 MB |
| Prepare KuaiRand-Pure (extracted CSV 203 MB) | 42 MB Parquet | 2.0 s | 0.54 GB |
| Prepare Hillstrom | 0.3 MB Parquet | 0.5 s | 0.26 GB |
| Prepare Criteo | 252 MB Parquet, 13 row groups | 10 s | 0.93 GB |
| Prepare OBD sample | 0.5 MB Parquet | 0.6 s | 0.24 GB |
| Quality report (reads only the columns it checks) | | 0.6 s | 0.46 GB |
| Load KuaiRand random exposures, tab 1 (1,178,025 rows) | 170 MB in pandas | 0.1 s | 0.77 GB |
| Load Criteo, all rows | 1.35 GB in pandas | 0.7 s | 4.7 GB |
| Load Criteo, training sample (1,398,727 rows) | 134 MB in pandas | 0.5 s | 1.0 GB |

- Full Criteo scoring in M3 should read only the columns it needs or go in row batches; the whole table in pandas peaks at 4.7 GB

## D016 Data quality checks
- Date: 2026-11-08
- Errors (the command exits with status 1): a missing processed table; a Parquet schema that differs from the shared schema; a row count that differs from the published figure (KuaiRand-Pure logs 1,141,112, 295,497 and 1,186,059 rows, 27,285 users; Criteo 13,979,592 rows); `is_rand` not 1 on every random-exposure row or not 0 on every standard-log row; Criteo treatment share more than 0.005 from the published 0.85; Criteo training share more than 0.01 from 0.1; Hillstrom treatment share outside 0.45 to 0.55; an OBD propensity outside (0, 1], or a random-policy propensity that is not 1/34
- Reported without a threshold: missing shares per column (from Parquet statistics), KuaiRand click rate by tab, visit and conversion rates by arm, OBD click rates and propensity ranges
- The report goes to `results/data_quality.json` and is committed; it has no timestamp, so it changes only when the data or the checks do

## D017 CPU-only torch
- Date: 2026-11-08
- torch comes from the PyTorch CPU index (`[tool.uv.sources]` in `pyproject.toml`); the PyPI build pulls CUDA libraries on Linux, which a CPU-only project never uses. The lock resolves `2.15.0+cpu` on Linux and Windows and `2.15.0` on macOS, with no CUDA packages
- faiss-cpu 1.15.1 ships its own type information, so mypy checks it without an override

## D018 HNSW search breadth
- Date: 2026-11-08
- METHODS first set `efSearch = 128`. faiss HNSW keeps at most `efSearch` candidates while searching, so with K = 200 the result can only partly agree with exact search. Measured at cutoff 04-22 on the 13,500 evaluation users and 7,583 items:

| efSearch | Overlap@200 | Overlap@500 | Search time, 13,500 users, K = 200 |
|---|---|---|---|
| 128 | 0.869 | 0.784 | 0.3 s |
| 256 | 0.963 | 0.925 | 0.6 s |
| 512 | 0.994 | 0.985 | 0.9 s |
| 1024 | 1.000 | 0.999 | 2.1 s |

- `efSearch = 1024` meets the 0.99 requirement at both K. Ties do not explain the gap: 7,231 of the 7,583 item vectors are distinct and a tie-aware overlap gives the same numbers
- At this catalog size exact search is faster (0.2 s), and every reported retrieval number uses it, so results do not depend on HNSW's parallel graph construction. HNSW stays in the pipeline because it is what scales to KuaiRand-1K (optional); its overlap with exact search is reported as a diagnostic


## D019 Model-internal truncation measures on a user sample
- Date: 2026-11-08
- Top-1 agreement, score regret and latency need the fine ranker's score for every catalog item. For all 13,500 evaluation users that is about 102M feature rows, beyond the memory budget. They are computed for 1,000 evaluation users drawn with `numpy.random.default_rng(0)`; survival needs no fine scores and covers every evaluation user
- METHODS Section 4 says "per evaluation user"; this narrows the model-internal measures only, which carry no significance claims

## D020 Ranking evaluation cost and first results
- Date: 2026-11-08
- Measured in the same container as D015: the whole evaluation (`python -m push_lab.rank.evaluate`) takes about 100 s with a peak of 3.3 GB when run alone; a concurrent 4-thread job oversubscribes the 4 cores and slowed one tower fit from 22 s to 15 minutes. Two-tower fits take 22 s (cutoff 04-22, 442k clicked pairs) and 15 s (04-15); the fine ranker 3.6 s (both heads stop early at 70 rounds); fine scoring of the whole catalog for 1,000 users 25 s
- Pre-registered results (METHODS Section 6), reported as they came out:
  - C1: two-tower Recall@200 exceeds popularity by 0.47 points (95% CI 0.24 to 0.70; 4.7% against 4.2%); rejected under Holm
  - C2: the fused fine ranker's click GAUC is 5.3 points *below* the two-tower score's (0.545 against 0.598; CI -5.8 to -4.9); rejected under Holm, in the direction opposite to the expected one
- Why C2 reversed. Checks ruled out a misalignment between training and evaluation (same columns, types, categories and feature order at both cutoffs; per-user AUC and NDCG match an independent implementation). The fine ranker beats the two-tower score on its own validation rows (0.567 against 0.515, standard logs, optimistic because the same rows drive early stopping), so the reversal comes with the move from the production recommender's impressions to random exposures. Scored alone on the random exposures, the smoothed rates the ranker relies on carry little within-user signal (item click rate 0.524, user-author 0.500, user-tag 0.518), while plain exposure counts carry more (item impressions per day 0.570, popularity rank 0.573) and the two-tower score most (0.598). The rates are learned on impressions with a 53% click rate against 17.7% on random exposures; the ranker gives them about ten times the gain of the counts. In refits made during review (not part of the committed results), dropping the user-level features (0.541) or the tower score (0.544) did not change the result, so neither is the cause
- The tower score is also on a different scale at the two cutoffs: on the same standard-log rows its median is -0.03 with the 04-15 tower and -0.40 with the 04-22 tower, so at evaluation it lies outside the range the ranker was trained on. Count features are rescaled per day; scores are not. A per-cutoff normalization is a candidate variant, not run
- Lesson for the simulator: a ranker fitted on logged impressions can rank random candidates worse than the retrieval score it was meant to refine. Hyperparameters stay as pre-registered; any change to the fine ranker is a new, separately reported variant

## D021 Uplift evaluation cost and first results
- Date: 2026-11-08
- Measured in the same container as D015, run alone: `python -m push_lab.uplift.evaluate` takes 564 s with a peak of 4.1 GB. On Criteo each LightGBM learner fits in 6 to 8 s on 1.4M rows and the causal forest in 18 to 20 s on 200k rows; one pass over the 12.6M test rows scores all ten models in 398 s; the cell bootstrap for both Criteo outcomes, U4 and the decile diagnostic takes 40 s. Hillstrom takes seconds
- The Hillstrom Qini coefficients and AUUC of every method and outcome equal scikit-uplift's to the last bit (largest absolute difference 0)
- Criteo bins on visits: tied scores leave 193 of 200 bins for the S-learner, 195 for the response model and 98 for the X-learner, whose 95th-percentile bin holds 46,188 control rows, about five times an even bin, so large groups of rows share one X-learner score. The smallest bin of any method holds 350 control rows and no bin lacks control rows; on conversion the X-learner has 76 bins and the smallest bin holds 869 control rows
- Pre-registered results (METHODS Section 10), Qini coefficient on visits, reported as they came out. A p-value of 0 means below the resolution 2/1,000:
  - U1: the T-learner beats random targeting on Hillstrom, 0.041 (95% CI 0.017 to 0.064, p = 0.002); rejected under Holm
  - U2: the T-learner does not differ detectably from the response model on Hillstrom, difference 0.003 (CI -0.019 to 0.023, p = 0.82); not rejected
  - U3: the T-learner beats random targeting on Criteo, 0.076 (CI 0.073 to 0.079, p < 0.002); rejected under Holm
  - U4: the T-learner is *below* the response model on Criteo, difference -0.008 (CI -0.011 to -0.005, p < 0.002); rejected under Holm, in the direction opposite to the expected one
- Secondary, untested (Criteo visits, Qini coefficient): S-learner 0.087 (CI 0.084 to 0.090), response model 0.084 (0.081 to 0.087), X-learner 0.079 (0.076 to 0.082), T-learner 0.076 (0.073 to 0.079), causal forest 0.069 (0.065 to 0.072, fitted on 200k rows)
- Reading U4, with the post hoc decile diagnostic (D022). By response-score decile, uplift falls steadily from 51.2 visits per 1,000 (CI 48.7 to 53.6) in the top decile to 0.1 (-0.1 to 0.2) in the bottom one, so on this trial predicted visits order uplift well. By T-learner decile the top decile is higher, 56.6 (54.4 to 58.7), but the bottom decile has 8.0 (6.6 to 9.5), more than any of deciles 3 to 9, and a control visit rate of 88.4 per 1,000 (87.2 to 89.7): the T-learner ranks last a group of frequent visitors who do respond to the ads. In the budget table this shows as a lead at 10% (5.7 visits per 1,000, CI 5.5 to 5.9, against 5.1, CI 4.9 to 5.4) and a deficit at 50% (9.1, CI 8.9 to 9.4, against 9.8, CI 9.5 to 10.1); these are separate intervals, not a paired test. The T-learner's control model sees only the 15% control share of the training rows (210k), so its difference of two models is noisier than one response model; this cause is consistent with the numbers but not tested
- Lesson for the delivery policies: where uplift grows with the baseline response, a response-score threshold is a strong baseline, and the uplift gate (M5) has to beat it, not only random sending
- Status: Amended by D022: Criteo rows read with the scores, causal forest threads, METHODS wording; the first results were not affected

## D022 Changes to the uplift evaluation after review
- Date: 2026-11-08
- Criteo treatment and outcomes are now read from the same batches that are scored. Before, they came from a second filtered read whose row order matched the scoring pass only because pyarrow keeps it; the review confirmed all 12,580,865 rows matched, so the first results were not affected
- The causal forest now predicts with one thread per forest, and rows are split across threads instead. EconML summed tree outputs across threads in completion order, so the last bit of an effect changed between runs, which moved a few Criteo rows across bin edges and changed the bootstrap draws: the forest's Criteo intervals moved by up to 0.0007 between runs, with identical point estimates. Every other number was unchanged. Rounding the effects was tried first and failed in CI, since a value near a rounding boundary still flipped. Two consecutive full runs now give the same `results/uplift.json` apart from timings
- METHODS Section 9 now describes the bootstrap as implemented: multinomial draws over (score group, $t$, $y$) cells on both datasets, which equals row resampling, with Criteo bin edges fixed at their full-sample values. Section 10 describes the budget boundary as $U(bn)$ with linear interpolation instead of the top $\lceil bn \rceil$ rows
- Added so that every reported number has an interval: 95% bands for the Qini curves, and the budget share left out when the treat-everyone effect's interval contains 0
- Added after U4 was known, and labeled post hoc in the results: response rates and uplift per score decile of the T-learner and the response model on Criteo visits. It explains U4 and is not a pre-registered comparison
- Status: Amended by D055 (one treat-everyone interval per dataset and outcome decides the budget shares)

## D023 Simulator components added or changed against SPEC Section 6
- Date: 2026-11-08
- Annoyance: recent push volume lowers organic visits, with elasticity $\epsilon_v \in [0, 0.1]$ at one push a day (METHODS Section 11.4). Without it no volume can lower activity below the organic level, so losses could come only from opt-outs. Evidence goes both ways (LinkedIn WAU fell with more volume, Twitter DAU rose), so zero is in the range and M5 reports its conclusions at $\epsilon_v = 0$ as well as over the full sweep (Note 2026-11-14: the LinkedIn fall compares two policies as well as two volumes; METHODS 11.4.)
- Active hours come from `time_ms` in UTC+8 instead of `hourmin`, which is a whole-hour bucket off by up to an hour; the time zone is an assumption checked by the overnight low in activity
- Send slots are fixed at 08:00, 12:00, 17:00 and 21:00, each with a three-hour response window; activity outside the windows does not enter the profiles

## D024 Simulator inputs: cost and checks
- Date: 2026-11-08
- Measured in the same container as D015, run alone: `python -m push_lab.sim.build` takes 136 s with a peak of 2.0 GB, of which the two towers take 45 s, the fine ranker 4 s, the response model 5 s and both candidate lists for 27,285 users 49 s. One 28-day run of the exploration policy over all users takes 0.3 s, so the M5 sweep is bounded by policy fitting, not by the simulator
- Response model, on the 20% of simulator-half users held out from fitting (118,405 rows, 2,700 users; they also drove early stopping, which chose 51 rounds; Tier A): AUC 0.694 (95% CI 0.682 to 0.705), GAUC 0.635 (0.628 to 0.643), log loss 0.424 (0.411 to 0.436); mean prediction 0.168 (0.162 to 0.174) against a click rate of 0.171 (0.163 to 0.179). By decile of prediction, the mean prediction lies inside the interval of the observed rate in 6 of 10 deciles; it is too high in the lowest two (0.053 against 0.036, CI 0.030 to 0.042; 0.070 against 0.063, CI 0.056 to 0.069) and too low in deciles 5 and 7 (0.137 against 0.149, CI 0.137 to 0.164; 0.192 against 0.208, CI 0.198 to 0.220)
- The largest shares of the response model's gain are user attributes and rates (`onehot_feat3` 26%, user click rate 21%, `onehot_feat8` 17%, user long-view rate 13%), then the first tag (9%) and the two-tower score (6%). The truth therefore leans partly on the tower score, which also orders the two-tower candidate list; M5 must state this when it pre-registers which list the policies use
- The response model's GAUC (0.635) is higher than the fine ranker's on the evaluation half (0.545, D020). This is consistent with learning from random exposures rather than the recommender's impressions, but the two numbers come from different users, models and training periods and are not a paired comparison
- Organic visit rate: median 0.59 (5th to 95th percentile 0.27 to 0.90)
- Time zone: the `date` field equals the calendar date of `time_ms` for 99.25% of rows in UTC+8, against 95.95% in UTC+7 and 95.63% in UTC+9, and activity is lowest at 04:00 UTC+8
- The best slot under the policy profile (04-09 to 04-21) equals the best slot under the simulator profile (04-22 to 05-08) for 38.8% of users (CI 38.3 to 39.4), against 29.4% if the two were independent with the same skew toward 21:00. This describes logs, not outcomes. 2,795 users have no policy-period rows in any window; their policy profile is the prior and their best slot 21:00
- Timing exponents: $\eta$ = 0.033, 0.164 and 0.399 for timing lifts of 0.02, 0.10 and 0.25
- Exploration: $K = 60$ templates until M6, send probability 0.775 at the best slot and 0.075 elsewhere, smallest propensity 0.00125
- Not reported: $p_0$ of the two candidate lists side by side. With every other factor shared, their ratio is the simulated comparison of the two item policies, which M5 pre-registers first

## D025 Simulator data choices after review
- Date: 2026-11-08
- Organic visit rates and the simulator profile use the timestamps of all random exposures, including the evaluation half's (597,219 of 1,178,025 rows), because random exposures mark activity for every user and leaving out half of them would make the two halves' users look unequally active. Only `user_id`, `date` and `time_ms` are read from those rows; no click or other outcome of the evaluation half enters the simulator, and the response model uses the simulator half only
- The opt-out evidence is Zhang et al. (2023) instead of Zhao et al. (2018) named in SPEC Section 6: the full text of Zhao et al. could not be obtained
- The policy profile starts on 04-09 (METHODS Section 1), where SPEC Section 6 and D014 say 04-08: the KuaiRand-Pure standard log has no tab-1 rows on 04-08, so nothing changes

## D026 Delivery policies push from the cascade list
- Date: 2026-11-08
- The cascade (fine-ranker top items) is the pipeline SPEC Section 4 describes, and the exploration logs of METHODS 11.7, which M7 reuses, follow it. The response model gives 6% of its gain to the two-tower score (D024), which orders the two-tower list, so in the simulator that list is favored by construction. Its comparison with the cascade list (L1) is secondary and carries this caveat; every delivery comparison holds the list fixed, so the choice moves the shared level of $p_0$, not which policy wins

## D027 What policies observe
- Date: 2026-11-08
- `Observation` gains the opens and daily visits of earlier days, so policies can use feedback; outcomes of the current day stay hidden. Two policy-side inputs are added to the cached simulator inputs: hourly standard-log counts per user from 04-09 to 04-21, from which the misspecified profile is rebuilt (METHODS 12.5), and a visit rate over the same period. Neither reads the simulator period
- The environment can also return each user's open probability at every slot and the organic visit probability of every day. Only the score diagnostics read them (METHODS 12.3); no policy does
- Templates are drawn from a stream keyed by (run seed, day, slot) that every policy shares, because `Draws` holds no template draws and template effects would otherwise be unpaired

## D028 Per-day budget in the primary analysis
- Date: 2026-11-08
- SPEC Section 4 named a single Lagrange multiplier for the global budget. A multiplier set from the exploration logs does not hold volume at the budget once the policy's own histories differ from the logs, and with a floor at zero only the uplift gate stops sending, so the response threshold and the gate would compare unequal volumes. The primary analysis therefore sends each day to the $\lfloor b n \rfloor$ eligible users with the highest scores, which is the allocator with one multiplier per day; the single multiplier is a secondary variant reported with its realized volume and the days the cap binds. The allocator is still tested against brute force. SPEC Section 4 is updated
- METHODS 12.4 first defined the allocator with the largest maximizer only; with it the smallest feasible multiplier need not exist at a breakpoint, so the definition now uses the smallest maximizer and fills ties up to the largest. Only the allocator's tests use it

## D029 Statistics for the policy comparisons
- Date: 2026-11-08
- 10,000 bootstrap resamples instead of the 1,000 of D012: at 1,000 the first Holm step rests on a handful of tail draws
- Per setting, each of the four primary comparisons is tested at 0.0125 (Bonferroni) instead of Holm, so one comparison's verdict does not depend on another's p-value
- The sweep average is bootstrapped over settings as well as users, so its interval covers the choice of the 64 settings and their fit and world randomness; per-setting intervals are conditional on the setting's fitted models
- Holm runs across the eight sweep-level tests (four comparisons in the main and the annoyance-free sweep). Claim labels are in METHODS 12.7

## D030 Design choices made after a synthetic replica
- Date: 2026-11-08
- Before this pre-registration, the simulator was run on synthetic inputs, with visit rates and the mean $p_0$ of pushed items matched to D024. It used no KuaiRand evaluation user and no real policy run. What it showed:
  - Score quality against the true same-day uplift (Spearman): T-learner $\hat\tau$ 0.07, predicted open probability 0.57, the decomposed score $\hat p (1 - \hat\mu_0)$ 0.77. $\hat\tau$ had an SD of 0.021 against a true 0.0045, and the T-learner picked the true best slot on 26% of user-days (open probability 38%, chance 25%)
  - In a 64-point hypercube, one push a day lowered active days below no pushes in 56% of settings; its lift fell inside the 0.07% to 0.5% band in 6%, below in 58% and above in 36%, and inside in none with $\epsilon_v = 0$. Annoyance at one push a day costs about $(1 - e^{-\epsilon_v})\bar v$ of daily active share, 2.8 points at the reference, against about 0.5 points from opens
  - Per-setting standard errors of 0.0014 to 0.012 active days, so differences below about 0.04 days are not detectable per setting with 5,000 users
- Design changed because of it: the decomposed gate G2 became a primary comparison (H2); S, G and G2 choose the slot by predicted open probability and differ only in which user-days they send; the per-day budget (D028); 10,000 resamples and the per-setting levels (D029); the T½ split of H3 and the comparisons against no pushes as secondary results; the band is read by interval
- Not changed: the M4 parameter ranges. H1 and H2 compare equal volumes, so annoyance acts on both sides; the comparisons it moves most (H3, H4 and those against no pushes) are also reported on the annoyance-free sweep and the one-at-a-time grid, which gives the annoyance elasticity at which a daily push breaks even

## D031 Sweep design, users and cost
- Date: 2026-11-08
- Users: 5,000 for evaluation (the quick sample), 10,000 of the others for fitting the policies' models, 2,000 more for score diagnostics; disjoint
- Settings: 64 main (Latin hypercube over 13 parameters), the same 64 with $\epsilon_v = 0$, the same 64 with the opt-out stress value, 61 one-at-a-time points and 10 refits at the reference, 263 in all. Three evaluation run seeds per setting
- Cost measured on synthetic inputs of full size, 4 processes with one thread each: fitting the three LightGBM models takes about 20 s per setting and one model predicts 28 days for 5,000 users in about 3.5 s, so the sweep takes about 2 to 3 hours (3 to 4 with five seeds). This replaces the 40-minute estimate in SPEC Section 10, which assumed no fitted policies
- Design points and seeds are frozen in `results/policy_design.json` and pushed before any policy runs on evaluation users. A later change needs a new decision with its reason, and results before and after the change are both reported
- Status: Amended by D033 before the design was frozen: run seeds and the dropped budget

## D032 Random streams keyed by purpose
- Date: 2026-11-08
- NumPy's seed sequence ignores trailing zeros: `default_rng([s, 0, 0])` gives the same numbers as `default_rng(s)`. The exploration policy keyed its coins by `[seed, day, slot]`, so at day 0, slot 0 they were the open draws of `env.draws(seed)` whenever the two seeds were equal. Found while testing the M5 policies, where it raised the open rate of the first slot from 0.13 to 0.38 in a synthetic run. In M4 only the timing run of `sim.build` used equal seeds, and no outcome of it was reported
- Every keyed stream is now `default_rng([purpose, *key, 1])` (`world.stream`): the leading purpose separates uses and the closing 1 keeps trailing zeros from being dropped. Integer seeds used in one run (world copy effects and draws) are kept distinct by the sweep design; profile noise uses a keyed stream. A test checks that the exploration, template, coin, half-day and noise streams and the open, opt-out and visit draws of one seed are uncorrelated at day 0, slot 0
- Checked: rerunning `sim.build` after the fix reproduces `data/processed/sim/inputs.npz` bit for bit and changes only the timings in `results/simulator.json`, so the committed M4 results are not affected

## D033 Changes to the design before it was frozen
- Date: 2026-11-08
- Made before `results/policy_design.json` was committed or any policy ran on evaluation users
- Evaluation run seeds are 101 to 103 instead of the 1 to R written in METHODS 12.6: seeds 1 and 2 already select the fit and diagnostic users. Within one simulation run no integer seed now drives two random processes (D032); seeds 0 to 2 also serve the user samples, the hypercube and the analysis bootstrap, which run no simulation
- The secondary budget $b = 1$ is dropped: with one push a day allowed to every eligible user, S, G and G2 send to the same users at the same slot and are one policy
- F's slot is the largest share of the perturbed profile averaged over users, as implemented; METHODS 12.2 now says so instead of "population share", which 11.1 uses for pooled counts
- Every setting records the code commit it ran with; the runner refuses a modified working tree and any setting on disk from another commit, with or without `--ids`, and the comparison refuses settings from more than one commit and records the commit in `results/policy.json`. `results/policy.json` gets labels and Holm decisions only when all main and annoyance-free settings are present

## D034 Policy sweep: cost and results
- Date: 2026-11-08
- Run alone at commit 7490c2a with the frozen design: 263 settings in 6,097 s on 4 processes (main-sweep settings about 130 s, others about 80 s), peak resident memory 2.2 GB per worker
- Pre-registered results (METHODS 12.7), Tier C, reported as they came out. Differences are in active days per user over 28 days (about 16.2 without pushes); sweep averages with two-level 95% intervals; wins, losses and neither of 64 settings at level 0.0125; Holm across the eight sweep tests rejects all but main H4. A p-value of 0 means below the resolution 0.0002

| Id | Sweep | Label | Sweep average (95% CI) | Wins / losses / neither |
|---|---|---|---|---|
| H1 G vs S | main | worse on average | -0.015 (-0.021 to -0.009) | 1 / 29 / 34, per-setting verdicts understate fit noise |
| H1 G vs S | annoyance-free | loses in most sampled settings | -0.022 (-0.027 to -0.018) | 0 / 56 / 8, per-setting verdicts understate fit noise |
| H2 G2 vs S | main | beats in most sampled settings | 0.056 (0.048 to 0.064) | 64 / 0 / 0 |
| H2 G2 vs S | annoyance-free | beats in most sampled settings | 0.022 (0.017 to 0.026) | 58 / 0 / 6 |
| H3 G (half volume) vs T | main | depends on the setting | 0.093 (0.052 to 0.136) | 43 / 19 / 2, per-setting verdicts understate fit noise |
| H3 G (half volume) vs T | annoyance-free | loses in most sampled settings | -0.161 (-0.179 to -0.143) | 0 / 64 / 0, per-setting verdicts understate fit noise |
| H4 T vs F | main | no detectable difference | 0.000 (-0.004 to 0.005); median per-setting half-width 0.011 | 6 / 0 / 58 |
| H4 T vs F | annoyance-free | worse on average | -0.005 (-0.010 to -0.001), p = 0.019 against a Holm step of 0.025 | 0 / 6 / 58 |

- H2: G2 assumes an open and an organic visit are independent given the features; this holds in the simulator by construction, so part of any H2 win comes from the simulator's structure
- Stress sweep (opt-out 0.005, outside the evidence), wins / losses / neither: H1 2 / 27 / 35, H2 64 / 0 / 0, H3 42 / 19 / 3, H4 5 / 1 / 58
- Descriptive, one-at-a-time grid with the other parameters at reference values: one push a day (F) gains active days over no pushes only below an annoyance elasticity of 0.016 (95% CI 0.015 to 0.017); at the reference elasticity 0.05 it gains only above a base-rate factor of 0.18 (0.17 to 0.19). The half-volume gate beats T above an annoyance elasticity of 0.013 (0.012 to 0.015). Every other crossing of H1 to H4 is not resolved. Crossings are located by linear interpolation between adjacent grid points (0 and 0.025 for the elasticity, 0.1575 and 0.2 for the base rate); their intervals cover user sampling with the grid's seeds fixed, not the interpolation or model-fit randomness
- Plausibility band, lift of F over N in daily active share across the 64 main settings: 37 below 0.07%, 2 inside, 21 above 0.5%, 4 straddling. At the reference setting the lift is -2.3% (-2.4% to -2.2%). Under the registered reading, one push a day adds less activity than the smallest reported program change in most settings, and conclusions that rely on push benefits are weaker for it
- Secondary, main sweep medians over settings: H3 splits into G minus T½ +0.026 (43 positive, none negative) and T½ minus T +0.052 (38 positive, 22 negative); in the annoyance-free sweep T½ minus T is negative in all 64 (median -0.168). L1: T on the cascade list is below T on the two-tower list in all 64 settings (median -0.012), which the two-tower list's share in the response model favors by construction (D026). Opt-out by day 28: 0.8% to 0.9% under a daily push, 0.3% under the scored policies at half volume
- Score diagnostics, main-sweep medians: Spearman correlation with the true same-day uplift 0.51 for the open model, 0.21 for the T-learner and 0.75 for the decomposed score; the slot of highest predicted open probability is the true best slot on 27% of user-days (chance 25%; the truth includes the template drawn for each slot)
- Fit variability at the reference setting over 10 refits: SD of H1 0.017 against a mean bootstrap SE of 0.005, H2 0.005 against 0.004, H3 0.013 against 0.006 (H4 does not use the models). Per-setting H1 and H3 verdicts are conditional on one fit and understate their uncertainty, so the win and loss counts behind their labels are less certain than their intervals suggest; the sweep averages include fit randomness
- One multiplier (secondary, budget 0.5): S and G2 hit the daily cap on nearly every day (median 28 and 27 of 28); G delivered a median 12.6 pushes per user against the budget of 14, with the cap binding on a median 10 days

## D035 Copy language and placeholders
- Date: 2026-11-08
- Copy is English. KuaiRand comes from a Chinese app, but the repository is English and the simulator does not read the text, so the language changes no result; English filters and copy are also easier for readers of the repository to check
- Placeholders are filled at send time from data before the cutoff $c_2$ or from the simulated history a policy observes (METHODS 13.1), like every other simulator input; fill values are never committed, the committed copy holds placeholders only, and rendered examples in tests and the report use synthetic values
- Popular now uses the item's rank in the trending list at $c_2$ (METHODS Section 2) instead of `video_features_statistic`, which METHODS Section 1 excludes because its window overlaps the evaluation period. Creator update may not claim that a video is new: upload times are not tied to simulated days

## D036 Eligible templates and template numbering
- Date: 2026-11-08
- Creator update, Popular now and Welcome back are eligible only where their placeholder can be filled (METHODS 13.1), so the template bandit faces arms that sleep, as in Yancey and Settles (2020). Eligibility is confounded with the open probability (author affinity is a feature of the response model), which is what the difference score is designed to remove; the secondary policy RAW shows the effect of ignoring it. The eligibility attributes are added to the cached simulator inputs, computed from data before $c_2$
- Each family is asked for 16 variants and the first 10 that pass the filters are kept, in the order returned. Template $k = 6j + f$ is the $j$-th kept variant of family $f$, so $\text{family}(k) = k \bmod 6$ as the simulator has assumed since M4: with 60 templates the copy effects of every world are unchanged and the M5 results stay reproducible. Nothing is regenerated; the template sweep requires 10 per family, which held (D038)
- The M5 policies keep drawing templates uniformly over all $K$ without eligibility; the simulator does not read the text, so this changes none of their results

## D037 Template bandit design
- Date: 2026-11-08
- The recovering difference softmax of Yancey and Settles (2020, Eq. 1 to 4) with their production recency penalty ($\gamma_b = 0.017$, $h_b = 15$ days) and probability threshold ($\theta = 0.005$). The bandit does not know the simulator's novelty parameters, which the sweep varies
- Reward: whether the push was opened, observed after the day ends; scores are updated once a day from all earlier rounds of the run, pooled over users, as in the paper's daily batch job
- Departures from the paper: the prior strength is set each day by the method of moments, since no arm here has the large sample the paper estimated it from; the softmax temperature is 0.005 instead of 0.0025, because each arm sees tens of thousands of rounds instead of millions; arm histories are not truncated, since the 28-day run is shorter than the paper's one to five weeks of history. All three are fixed before any run
- Status: Results in D040

## D038 Generated copy
- Date: 2026-11-08
- Six requests, one per family, all ended normally; 5,667 input and 12,898 output tokens in total (about 0.28 USD at the model's list price). The model, request ids and usage are in `data/creative/manifest.json`; the catalog, manifest and `results/copy.json` rebuild byte for byte from the committed responses
- All 96 variants passed all six filters, so the first 10 of each family form the catalog: $K = 60$ in 6 families, and the M5 copy draws are unchanged (D036)
- Read after generation, with the filters left as fixed beforehand, kept templates make claims the data cannot back that the family rules did not cover: the video is short or quick (20, 28 and 50, where nothing is known about its length), new or fresh (8, 16, 22, 26, 35 and 41), and Popular now says most watched "lately" or "recently" (1, 7, 13, 19, 37, 43 and 55) although the rank is fixed at $c_2$ and simulated days are not calendar days; the family brief in the prompt itself says "recently". They stay in the catalog; the blind rating counts how often kept copy reads as misleading
- Single banned words first matched only in the singular, so "rewards" or "prizes" would have passed; plurals are now banned too. No generated variant contains one, and the catalog, manifest and counts are unchanged
- Addendum 2026-11-14: braces opened in the title and closed in the body passed the placeholder rule as one placeholder, and plurals in -es (bonuses, cashes) passed the banned list. Placeholders are now checked and removed in title and body separately, and words ending in s, sh, ch, x or z are banned with -es; both cases joined `filters.VIOLATIONS`. Rebuilt from the committed responses, the catalog and manifest are unchanged, so no variant's verdict changed, and in `results/copy.json` only the self-check changes, from 8 to 10 cases
- With no rejected variant, the 20 extra items of the rating are drawn from the 36 that passed but were not kept (METHODS 13.3)

## D039 Template comparisons, pre-registered
- Date: 2026-11-08
- Comparisons, metric, decision rule and labels as in METHODS 13.5: B1 (RD against U) and B2 (RD against D0) on opens per user over 28 days, each at 0.025 per setting, Holm across the two sweep averages of the main sweep at 0.05, the labels of 12.7. Secondary results carry intervals and no tests. Results are reported as they come out
- Design: 94 settings frozen in `results/template_design.json`, generated from `results/policy_design.json` (its sha256 is recorded): the 64 main points with their world and perturbation seeds and run seeds 101 to 103; 20 one-at-a-time points for base rate, copy spread, novelty penalty and novelty half-life, the reference among them; the reference with 10 more run-seed triples (201 to 230). METHODS 13.5 first said 17 grid points; the frozen grid has 20, since only copy spread has the reference on its grid
- All 27,285 users, every setting; 10,000 bootstrap resamples of users (seed 0), settings resampled with seed 1, as in M5
- Before this pre-registration, the template policies were run on synthetic inputs of full size (27,000 users, open rate near 1.7%), with no KuaiRand user and no setting of the design. Opens of RD over U: +0.2% at $\sigma = 0$ and +31% at $\sigma = 0.2$ (myopic oracle +0.3% and +39%), averaged over two worlds. On 2,000 users the daily method-of-moments prior followed noise in the first days and RD locked onto weak templates (below U at $\sigma = 0.05$), which is why every setting uses all users. A fixed prior strength was tried and was worse at $\sigma = 0$ (−0.9% against U); the design of D037 is unchanged
- Cost on synthetic inputs of full size: about 43 s per setting on one process, so about 17 minutes on 4 processes; the comparison holds 1.1 GB of bootstrap weights, about 2 s per setting, peak memory 2.5 GB
- The comparisons are equal-volume: every policy sends one push a day at the same slot, so annoyance and opt-out act alike on both sides. The report states the M5 background with them: at the reference setting one push a day lowers active days by 2.3% against no pushes, and a daily push has a net loss above an annoyance elasticity of about 0.016 (D034)
- Blind rating by one rater (METHODS 13.3), counts in `results/copy.json`: of the 60 kept templates, 60 were rated clear, 54 fitting for a short-video push and none misleading; of the 20 that passed but were not kept, 19, 15 and none. None of the templates listed above as making unbackable claims was rated misleading; one rater cannot show that such claims do not mislead readers. The rater may have seen the catalog before rating, so the rating may not have been blind to which items were kept
- Status: Results in D040

## D040 Template comparisons: cost and results
- Date: 2026-11-08
- Run alone at commit 365f040 with the frozen design: 94 settings in 1,075 s on 4 processes (about 43 s each), 1,178 s with the comparison; peak resident memory 2.2 GB. Intervals for the secondary summaries were added after the first report by rerunning the comparison on the same runs; every pre-registered number is unchanged
- Pre-registered results (METHODS 13.5), Tier C, reported as they came out. Differences are in opens per user over 28 days (uniform templates: a mean 0.73 over the main settings, 0.37 at the reference); sweep averages over the 64 main settings with two-level 95% intervals; wins, losses and neither at level 0.025; Holm across the two sweep tests rejects B1 only. A p-value of 0 means below the resolution 0.0002. The win and loss counts rest on per-setting intervals that cover user sampling only: at the reference, the SD over 10 seed triples is 17.7 times the mean bootstrap SE for B1 and 19.2 times for B2

| Id | Label | Sweep average (95% CI) | Wins / losses / neither | Seed SD over bootstrap SE |
|---|---|---|---|---|
| B1 RD vs U | beats in most sampled settings | 0.079 (0.053 to 0.109), p = 0 | 57 / 7 / 0 | 17.7 |
| B2 RD vs D0 | depends on the setting | 0.001 (−0.002 to 0.005), p = 0.45 | 28 / 28 / 8 | 19.2 |

- Seed variability (registered secondary): at the reference the SD over 10 seed triples is 0.0080 for B1 against a mean bootstrap SE of 0.00045, and 0.0073 for B2 against 0.00038. The win and loss counts and every grid crossing rest on one seed triple per setting and are far less certain than their intervals show; the sweep averages resample settings with different seeds and include this randomness
- At the reference setting, whose base rate comes from published open rates, there is no detectable gain: B1 averages 0.0015 over the 10 triples (t interval −0.0042 to 0.0072; 4 of 10 negative), 0.4% of U's opens against 8% for the oracle. B2 averages −0.0052 (−0.0104 to 0.0001; 7 of 10 negative), about −1.4% of U's opens: at the reference the evidence leans toward the recency penalty costing opens, without reaching significance
- B2 over the sweep: the penalty changes a choice only where learned scores lie within about $\gamma_b = 0.017$ of each other. Repeat rates over the main sweep (ratio of averages) are 0.78 (0.74 to 0.81) for RD and 0.81 (0.79 to 0.84) for D0, against 0.24 for U and 0.82 for the oracle, so the penalty rotates templates only a little at the scores learned here. The registered rule labels B2 "depends on the setting"; with a 28 to 28 split and the seed variability above, the sweep shows no detectable effect of the recency penalty on average
- Secondary, main sweep (two-level intervals): D0 − U 0.078 (0.052 to 0.108), so nearly all of B1 comes from the learned scores; RAW − RD −0.001 (−0.005 to 0.003), so ignoring eligibility cost nothing detectable; O − U 0.139 (0.107 to 0.174). Relative to U's average opens, RD gains 10.9% (7.6% to 14.5%) and the oracle 19.1% (15.2% to 23.2%); RD reaches 57% (48% to 64%) of the oracle's gain as a ratio of averages (the median of per-setting shares is 41%). Active days follow opens: B1 0.045 days per user (0.030 to 0.062). At day 28 the learned scores have a median Spearman correlation over the main settings of 0.33 (0.28 to 0.38) with the log of the drawn effects (D0 0.34, RAW 0.32) and share a median 3.3 (3.0 to 3.7) of their top 10 templates with the true top 10
- Grid, one seed triple per point: on the copy-spread grid B1 is −0.002 at $\sigma = 0$ and +0.076 at $\sigma = 0.2$, and it grows along the base-rate grid. The registered rule marks crossings of B1 on the copy-spread grid (at 0.017) and of B2 on the base-rate and copy-spread grids as resolved; their intervals cover user sampling only, so given the seed variability they are not read as thresholds. Along the novelty-penalty grid B1 falls steadily, 0.008, 0.006, 0.002, −0.000 and −0.003 as $\gamma$ goes from 0 to 0.05, while B2 stays near −0.010; the points share world and run seeds, so this is a paired trend. A reading added after the results (post hoc): RD repeats templates far more often than U, so the simulator's novelty penalty takes back part of its gain, and from $\gamma \approx 0.04$ RD falls below U at the reference. The half-life moves B1 and B2 by less than 0.001
- Added after the results (post hoc, descriptive): across the main settings B1's gain relative to U correlates with copy spread at 0.76 (0.71 to 0.87, settings resampled), and all 7 settings where RD loses have $\sigma \le 0.03$. Under U the share of pushes per family (median over main settings) is 1.1% Creator update, 6.0% Popular now, 4.7% Welcome back and 29.4% for each always-eligible family
- What this supports: in the simulator, a bandit that learns from opens finds templates with larger drawn effects when templates differ by about 10% or more, or by less when base rates are well above the reference; at the reference setting it gains nothing detectable, and whether the recency penalty helps is not detectable, with the reference leaning toward a small cost. The simulator never reads the text, so nothing here says the generated copy is good or which wording works for real users. The comparisons are equal-volume; the M5 background holds: at the reference one push a day lowers active days by 2.3% against no pushes (D034)

## D041 Off-policy evaluation: tiers and units
- Date: 2026-11-08
- Tier B needs real logs and an estimator first checked against a known answer on real data (SPEC Section 5). The only such logs here are the Open Bandit Dataset, so the project's one Tier B result is the BTS policy value estimated from OBD's random logs. Every estimate on simulator logs and every check against simulator truth is Tier C and is reported apart from it
- The BTS target probabilities follow the Open Bandit Pipeline at the commit pinned for the data (`sources.py`): Monte Carlo draws from the production Beta prior of the Men's campaign, top three items in order. The pipeline itself is not a dependency (D006)
- In the simulator a round is a user-day and its action the vector of four slot send decisions; templates are uniform in the logs and in every target, so their probabilities cancel. The smallest propensity of one slot-and-template action (0.00125) therefore does not bound the weights; the largest weight of any target is 123
- No clipping or switching: every weight is used, and each estimate reports its effective sample size and largest weight
- Status: Superseded in part by D046: OBD gives no Tier B result

## D042 Off-policy checks, pre-registered
- Date: 2026-11-08
- Full Open Bandit Dataset: the archive is 412,931,917 bytes (sha256 pinned in `sources.py`); the Men's campaign files are 63 MB of it compressed and 1.48 GB extracted, with 27 GB of disk free, so it is used as the secondary OBD check of METHODS 14.2 under the same rule. It is downloaded and prepared only when named (`download --only obd_full`, `prepare --only obd_full`) and never in CI; conversion reads the two Men's files from the archive without extracting the others and takes 10 s with a peak of 4.1 GB. The campaign has 452,949 random impressions with 2,321 clicks and 4,077,727 BTS impressions with 27,495 clicks, against 46 and 69 clicks in the small sample
- Decision rules, estimators, targets and rewards as in METHODS 14.1 to 14.4: on OBD, an estimator is validated if its 95% interval contains the BTS click rate and its median relative error is below 0.5, on the small sample (primary) and the full campaign (secondary); in the simulator, a (setting, target, estimator) is validated if the Wilson interval of coverage over 50 log seeds contains 0.95 and the bias interval contains 0. The primary results are DR and IPS at the reference setting, reported after the no-carryover control; if DR or IPS fails the control for T, T½ or N, the simulator results count as an implementation failure. Every verdict is reported
- Design, fixed in `ope/simulator.py` at the commit that runs it: the 5,000 evaluation users of M5, world seed 10,100, log seeds 1,001 to 1,050, truth run seeds 2,001 to 2,020, the control and reference settings, the policy profile without perturbation; 1,000 bootstrap resamples per estimate (seed equal to the log seed); BTS probabilities from $10^6$ prior draws with seed 0
- Cost on synthetic inputs of full size: about 51 s per log on one process (two outcome models with 2-fold cross-fitting dominate), so about 22 minutes on 4 processes; 0.4 s for the six truth runs of one seed; peak memory 0.6 GB per process
- Status: Amended by D044 (how the truth is computed) and D046 (OBD resampling unit and tiers); results in D043, D045 and D046

## D043 Off-policy checks: cost and results
- Date: 2026-11-08
- Run alone at commit 2d120df: the OBD checks in 146 s (peak 4.2 GB, the full campaign's outcome model dominating), the simulator check in 1,330 s on 4 processes
- Pre-registered results (METHODS 14.4), reported as they came out
- OBD, BTS click rate estimated from the random logs of the Men's campaign (on-policy value with a 95% interval; estimate with its 95% interval; median relative error over paired resamples):

| Sample | On-policy | DM | IPS | SNIPS | DR |
|---|---|---|---|---|---|
| Small: 10,000 random (46 clicks), 10,000 BTS (69 clicks) | 0.0069 (0.0053 to 0.0085) | 0.0045 (0.0044 to 0.0046), 0.36, not validated | 0.0045 (0.0025 to 0.0069), 0.37, validated | 0.0046 (0.0025 to 0.0069), 0.35, not validated | 0.0047 (0.0026 to 0.0071), 0.34, validated |
| Full: 452,949 random (2,321 clicks), 4,077,727 BTS (27,495 clicks) | 0.00674 (0.00667 to 0.00682) | 0.00593 (0.00591 to 0.00595), 0.12, not validated | 0.00601 (0.00552 to 0.00648), 0.11, not validated | 0.00612 (0.00563 to 0.00662), 0.09, not validated | 0.00608 (0.00560 to 0.00655), 0.10, not validated |

- Reading of OBD: on the small sample IPS and DR pass the registered rule, so their estimates are the Tier B results, but their intervals only just reach the on-policy value and SNIPS misses it by 0.00001. With 50 times the clicks, every estimator underestimates the BTS click rate by about 10% and none is validated. The small-sample pass reflects low power; the Tier B estimates carry this about 10% underestimate as a known limitation
- Simulator, registered verdicts. In the no-carryover control, IPS, SNIPS and DR are validated for T, R, F and T2 and not validated for T½ and N, with positive biases of 0.0009 to 0.0016 in active-day share and coverage of 0.96 to 1.00; DM is biased for every target, as expected. By the registered rule, the failure of IPS and DR on T½ and N in the control makes the simulator results an implementation failure, and the reference results are not interpreted
- Reference results, not interpreted under the rule (bias of DR in active-day share; truth in brackets): T +0.0007 (0.564), T½ −0.0088 (0.571), R +0.0004 (0.564), N −0.0177 (0.577), F +0.0008 (0.564), T2 +0.0189 (0.549); IPS, SNIPS and DR agree within 0.001 for every target
- Added after the results (post hoc). In the control every day is independent and templates are uniform, so each target's value can be computed exactly from the simulator's inputs. All six simulated truths lie 0.0004 to 0.0005 below their exact values (1.6 to 1.9 truth SE each). The registered interval did include each target's own truth SE; because every target's truth came from the same 20 run seeds, the six truth errors were one event rather than six, and that event fell low. Against the exact values, the control biases of IPS, SNIPS and DR contain 0 for all six targets (N: IPS +0.0012, −0.0002 to 0.0025; DR +0.0006, −0.0001 to 0.0014), and DM stays biased. The failure of IPS and DR on T½ and N is consistent with a chance false alarm among the 12 unadjusted tests of the implementation check (two estimators, three targets, bias and coverage), helped by that low truth draw and a small positive deviation of the estimates. Coverage against the exact values cannot be recomputed, since per-seed intervals were not saved
- Post hoc reading of the reference, given that diagnosis: per-day OPE does not see carryover, and its bias is 22 to 37 times its standard error for the targets whose volume differs most from the logs. It underestimates no pushes by 3.1% and overestimates two pushes a day by 3.4% at the reference setting; D046 narrows this reading
- Two readings of the Tier B result, both kept. Registered: the small-sample IPS and DR estimates of the BTS value are the Tier B results, since they pass the rule. Stronger: on the full campaign, a check on real logs against a known answer, IPS and DR estimate the BTS click rate at 0.89 and 0.90 of its on-policy value with intervals that exclude it, a shortfall the small sample has too little power to show. They do not conflict: the registered definition names the estimate, and the second states how accurate such an estimate was found to be. The evidence matrix lists the shortfall first and each small-sample estimate under it with its outcome on both samples
- Post hoc on OBD: the deployed BTS was not the fixed prior (its logged propensities vary from 0.0002 to 0.73 across rows of the small sample and from 0.000001 to 0.73 in the full campaign). Using the empirical (item, position) frequencies of the BTS logs as the target moves the full-campaign IPS estimate from 0.89 to 0.92 (0.85 to 0.99) of the on-policy value, with the interval still excluding 1. The paired change has an interval that includes 0 (D046), and those frequencies cover the whole logging period, so they also carry what the policy learned from clicks; these data do not show where the underestimate comes from
- Status: Superseded in part by D046: the OBD numbers above come from the row-level run, and the OBD tier readings are replaced. The registered simulator verdict stands, with the amended run in D045. The post hoc reading of the reference is superseded by the amended run in D045 and narrowed by D046 and D048. "Paired resamples" of the two OBD logs is corrected by D060

## D044 Amended simulator check, pre-registered
- Date: 2026-11-08
- Made after the first results (D043). The first run's registered verdict, an implementation failure, stands and is reported with the amended one; neither replaces the other
- Changed: how the truth is computed and what is recorded. In the control, every target's truth is its exact value (METHODS 14.3), computed from the simulator's inputs; at the reference, each target's truth averages 200 online runs whose seeds no other target shares ($100{,}000 + 1{,}000\,i + k$). Each log's estimates and intervals are saved under `results/runs/ope/` (not committed), so coverage can be recomputed against any truth. Results go to `results/ope_simulator_amended.json`; `results/ope_simulator.json` keeps the first run
- Unchanged: the estimators, outcome models, targets, rewards, users, world seed, log seeds 1,001 to 1,050, bootstrap, settings and the decision rule of METHODS 14.4, including that a failure of DR or IPS in the control for T, T½ or N makes the run an implementation failure
- The OBD check is rerun only to add each estimate's ratio to the on-policy value with its paired-resample interval; every other OBD number must come out unchanged, which the rerun checks
- Cost: about 22 minutes for the logs as before, plus about 1 minute for the 1,200 truth runs
- Status: Results in D045. "Paired-resample interval" is corrected by D060

## D045 Amended simulator check: results
- Date: 2026-11-08
- Run alone at commit 553fad2 with the design of D044: 1,427 s on 4 processes, peak 4.3 GB. The OBD rerun before it reproduced every earlier OBD number and added each estimate's ratio to the on-policy value: on the full campaign IPS 0.891 (0.817 to 0.964) and DR 0.901 (0.828 to 0.973), on the small sample IPS 0.66 (0.34 to 1.08) and DR 0.68 (0.36 to 1.10)
- Pre-registered results (METHODS 14.4, D044), Tier C, reported as they came out; bias of DR in active-day share with its 95% interval, coverage over 50 log seeds:

| Target | Control (exact truth) | Reference (200 independent truth runs) |
|---|---|---|
| T | +0.0002 (−0.0003 to 0.0006), 1.00, validated | +0.0003 (−0.0002 to 0.0008), 1.00, validated |
| T½ | +0.0004 (−0.0001 to 0.0009), 1.00, validated | −0.0091 (−0.0096 to −0.0086), 0.04, not validated |
| R | −0.0000 (−0.0011 to 0.0010), 1.00, validated | −0.0001 (−0.0011 to 0.0008), 1.00, validated |
| N | +0.0006 (−0.0001 to 0.0014), 1.00, validated | −0.0181 (−0.0189 to −0.0173), 0.00, not validated |
| F | −0.0003 (−0.0022 to 0.0015), 0.98, validated | +0.0003 (−0.0017 to 0.0023), 0.98, validated |
| T2 | −0.0015 (−0.0031 to 0.0001), 0.96, validated | +0.0182 (0.0166 to 0.0199), 0.18, not validated |

- In the control, IPS, SNIPS and DR are validated for all six targets and DM for none, so the implementation check passes. The amended run reused log seeds 1,001 to 1,050, so every mean estimate equals the first run's, and the bias half of this check had already been computed against the exact values in D043 before D044 was written; only coverage was new. This pass is therefore weak confirmation; fresh log seeds would be needed for a real one. At the reference, IPS and DR give the same verdicts as each other for every target: validated for T, R and F, not validated for T½, N and T2 (bias and under-coverage). SNIPS agrees; DM is biased everywhere except F
- Reading, at the reference setting only: per-day OPE is accurate for the targets that send about one push a day, as the logs do (T, R, F, even with weights up to 123), and biased for those whose volume differs. DR underestimates half the volume by 1.60% (1.51% to 1.69%) and no pushes by 3.13% (2.99% to 3.27%), and overestimates two pushes a day by 3.32% (3.02% to 3.61%); IPS is within 0.1 points. The expectation stated before the run named N and T2 as biased and T and T½ as close; T½ is biased too. The direction of the bias depends on which carryover dominates and is not a general property of per-day OPE (D046)
- Secondary reward, opens per user-day at the reference: DR is validated for T, R, N and F and not for T½ and T2 (bias +0.0057 opens per user-day for T2)
- Both runs are reported: the first run's registered verdict (D043), an implementation failure caused by a truth estimate shared across targets, stands; the amended run passes its implementation check and gives the results above
- Status: Superseded in part by D046: the OBD ratios above come from the row-level run. The reading of the bias direction is narrowed by D046 and replaced by D048

## D046 Corrections after the M7 results
- Date: 2026-11-08
- Simulator results are never shown without the sensitivity sweep (CLAUDE.md). The simulator OPE check ran at two settings only, so its results are not yet conclusions: the evidence matrix marks them as awaiting a sweep, and D045's reading is limited to the reference setting
- The direction of the reference bias comes mainly from annoyance: per-day weights do not see that recent volume lowers organic visits, so fewer pushes look worse and more pushes look better. Return carryover acts the other way (an extra open raises later organic visits, which per-day weights also miss). An uncommitted check outside the registered runs, with one truth seed set shared across targets, pointed the same way; its numbers are not reported. D048 replaces it with the sweep
- OBD resampling: the rows of OBD are the positions of one impression (the full random logs have 452,949 rows, about 151,000 impressions of three positions), and METHODS 14.1 names impressions as the resampling unit. The code first resampled rows and split folds by row; it now groups rows into resampling units (consecutive rows with the same user features less than a second apart; 147,487 units in the full random logs, 3,897 of them holding more than three rows, which only coarsens them) for folds, bootstrap and the on-policy interval. Rerun at commit 4bf80eb: the small-sample intervals widen and SNIPS now also passes (IPS, SNIPS and DR pass, DM fails); on the full campaign no estimator passes, with IPS at 0.891 (0.815 to 0.966) and DR at 0.897 (0.824 to 0.975) of the on-policy value. The OBD numbers in D043 and D045 are those of the row-level run; `results/ope_obd.json` now holds the impression-level run and records its commit
- Estimates whose intervals do not overlap are now flagged inconclusive (SPEC Section 5); no OBD estimate is
- Tiers on OBD, replacing the readings of D043: the full-campaign ratios (IPS 0.891, DR 0.897 of the on-policy value) use randomized real data to measure the estimators themselves, so they are Tier A results about the estimators, not policy values. The target is BTS with its fixed production prior, and the deployed BTS was not that, so a shortfall may come from the estimator or from this mismatch. Post hoc, re-weighting to the BTS logs' own frequencies moves IPS to 0.92 (0.85 to 0.99; `full.post_hoc` in `results/ope_obd.json`), a paired change of +0.026 (−0.004 to 0.059) over the same resamples. Its interval includes 0, so these data do not show where the shortfall comes from. No estimator passed on the full campaign, so the small-sample passes are kept only as the record of a registered verdict, and the project has no Tier B result
- Corrected, 2026-11-10: the impression-level runs before this date (commit 3f26e5d, and 5b2e5de for the post hoc check) joined rows of a user up to 1,000 seconds apart, because they divided timestamps already in microseconds by 1,000. They had 136,474 units in the full random logs and gave IPS 0.891 (0.810 to 0.969), DR 0.896 (0.816 to 0.968) and the post hoc IPS 0.92 (0.84 to 0.98), the interval D043 also quoted. The numbers above are those of the rerun with the one-second gap; no verdict changed on either sample
- Addendum 2026-11-14: the inconclusive flag was not applied to the simulator checks. The amended run (D045, commit 553fad2) predates it; the carryover sweep (D048) computed it for each log but its summary dropped it, and the per-log files are not committed. These checks judge each estimator against the simulator truth, so their verdicts do not rest on agreement between estimators. One case is certain from `results/ope_simulator_amended.json`: no pushes on the opens reward, in the control and at the reference, would be flagged in all 50 logs, since IPS and SNIPS are exactly 0 there while every DM interval excludes 0; DM's bias sets it off, not a disagreement of IPS and DR. The D045 opens verdicts for N stand as verdicts against the truth
- Status: Superseded in part by D048: in the sweep, annoyance alone sets the direction of the bias, and the evidence matrix reports the simulator OPE results with the sweep; post hoc block intervals in D063

## D047 Carryover sweep of the simulator check, pre-registered
- Date: 2026-11-08
- Made after the results of D043 and D045, to meet the rule that simulator results are shown only with a sweep and to find where the direction of the per-day bias changes. Design, measures and reading as in METHODS 14.6: 24 settings on one-at-a-time grids of annoyance, fatigue, opt-out, return and novelty; 10 fresh log seeds per setting; 100 independent truth runs per target; flips of the DR and IPS bias of T½, N and T2 by the rule of 12.7
- Estimators, outcome models, targets, users and world seed as in 14.3. Until these results exist, the simulator OPE results of D043 and D045 stay out of the conclusions; afterwards, statements about the direction of the bias are made only with the ranges where the sweep shows it
- Cost: 240 logs at about 51 s each and 144 truth jobs of 100 runs, about 55 minutes on 4 processes
- Status: Results in D048

## D048 Carryover sweep: results
- Date: 2026-11-08
- Run alone at commit 0b454e6 with the design of D047: 3,529 s on 4 processes, peak 594 MB per process
- The first summary drew bias resamples independently for each setting, although every setting shares the log and truth seeds and the rule of 12.7 asks for one resample set. The summary was recomputed at commit d49cc0f with paired resamples, from the saved log estimates and rerun truth runs, which reproduced the earlier truths exactly. Point values, verdicts and flip results are unchanged; the crossing intervals widen (T½ from 0.0017–0.0092 to 0.0014–0.0106, N from 0.0043–0.0101 to 0.0037–0.0113). The numbers below are from the paired summary
- Pre-registered results (METHODS 14.6), Tier C, reported as they came out. Verdicts of 14.4 over the 24 settings: IPS and DR are validated for T, R and F at all 24. For T½, N and T2 they are not validated at 23; the exception is annoyance 0, where IPS is validated for all three and DR for T2 only
- DR bias in active-day share along the annoyance grid, other parameters at the reference, with resample intervals:

| Annoyance | T½ | N | T2 |
|---|---|---|---|
| 0 | +0.0011 (0.0003 to 0.0021) | +0.0030 (0.0015 to 0.0044) | +0.0017 (−0.0013 to 0.0044) |
| 0.025 | −0.0038 (−0.0048 to −0.0028) | −0.0071 (−0.0087 to −0.0054) | +0.0108 (0.0080 to 0.0133) |
| 0.05 | −0.0087 (−0.0097 to −0.0078) | −0.0171 (−0.0189 to −0.0155) | +0.0194 (0.0167 to 0.0216) |
| 0.075 | −0.0134 (−0.0144 to −0.0124) | −0.0266 (−0.0284 to −0.0249) | +0.0273 (0.0246 to 0.0297) |
| 0.1 | −0.0179 (−0.0190 to −0.0169) | −0.0361 (−0.0380 to −0.0343) | +0.0354 (0.0330 to 0.0378) |

- Flips by the rule of 12.7: the DR bias of T½ and N changes sign along annoyance, at 0.0058 (0.0014 to 0.0106) and 0.0074 (0.0037 to 0.0113). For IPS the signs change at the same place but the crossing is not resolved, since its intervals at annoyance 0 contain 0. T2 has no flip: the bias is positive at every point, and its interval contains 0 only at annoyance 0 for DR. IPS at annoyance 0 is +0.0052; its resample interval (0.0003 to 0.0102) excludes 0 and the interval of 14.4 (−0.0001 to 0.0105) does not. Fatigue, opt-out, return and novelty give no flip
- Change of the DR bias from the first to the last point of each grid, paired resamples: annoyance (0 to 0.1) T½ −0.0190 (−0.0194 to −0.0187), N −0.0391 (−0.0397 to −0.0384), T2 +0.0337 (0.0322 to 0.0352); fatigue (0 to 0.8) T½ −0.0009 (−0.0010 to −0.0008), N −0.0004 (−0.0005 to −0.0003), T2 +0.0039 (0.0032 to 0.0045); return (0 to 0.1) T½ +0.0011 (0.0009 to 0.0012), N +0.0024 (0.0021 to 0.0026), T2 −0.0013 (−0.0015 to −0.0010); opt-out and novelty move each bias by at most 0.0005
- Expectation stated before the run: the T2 bias grows with annoyance and fatigue and falls with return boost. All three held; the fatigue and return changes are about a tenth of the annoyance change or less
- Reading, within the swept ranges and one parameter at a time: per-day OPE is accurate for the targets that send about one push a day (T, R, F) at every setting. From an annoyance elasticity of 0.025 upward it underestimates half the volume and no pushes and overestimates two pushes a day, and each bias grows about linearly with annoyance; below 0.0058 (T½) and 0.0074 (N) the DR biases of the first two turn slightly positive. Fatigue, opt-out, return and novelty do not change any direction. This replaces the general wording of D046: in this sweep annoyance alone sets the direction
- Post hoc, after the results above: does the bias change which target looks better? For the differences N − T, T½ − T and T2 − T, the per-day estimate (mean over the 10 log seeds, t interval) is compared with the true difference (`post_hoc` in `results/ope_carryover.json`, `python -m push_lab.ope.carryover --post-hoc`). The estimates barely move along the annoyance grid (DR: N − T −0.0036 to −0.0049, T2 − T +0.0042 to +0.0049), while the truths change sign between 0 and 0.025 (N − T from −0.0065 to +0.0315, T2 − T from +0.0032 to −0.0307). At the reference, DR estimates N − T at −0.0044 (−0.0065 to −0.0023) against a truth of +0.0129 (0.0125 to 0.0133). An ordering counts as reversed where both intervals exclude 0 with opposite signs. DR reverses N − T and T½ − T at 23 of the 24 settings, all but annoyance 0, and T2 − T at 22 (its interval also contains 0 at fatigue 0.8); IPS reverses T2 − T at 23 and the other two at 21 (not at annoyance 0 or fatigue 0.6 and 0.8). In this simulator, per-day OPE barely responds to annoyance, so it ranks push volumes almost the same way whatever annoyance is
- With the sweep in place, the evidence matrix reports the simulator OPE results of D045 with, for the reference setting, the number of sweep settings where the same estimator is validated for the same target, the two annoyance crossings, and the post hoc orderings at the reference

## D049 Report and README are generated from the results
- Date: 2026-11-08
- `python -m push_lab.report.build` reads `results/*.json` and writes the static report to `site/index.html` (not committed) and the numbers in the README, which sit between generated markers. Every number goes through one lookup by file and key path and one formatter; the prose templates hold no digits, which a test checks. `--check` fails if the README blocks differ from what the results give, and CI runs it
- Standard library only: inline SVG charts and inline CSS, no scripts, so the report adds no dependency and renders the same offline
- The report is deployed to GitHub Pages by a workflow that runs only after CI passes on the same commit of main, so a commit whose tests fail or whose README is out of date with the results is never published
- Simulator results appear only next to their sweep; post hoc results carry the label; the page states that there is no Tier B result (D046)

## D050 Scope of the reproduce workflow
- Date: 2026-11-08
- A full reproduction takes about four hours on 4 processes, mostly the three sweeps (D034, D040, D048), against the one hour SPEC Section 10 set as a target before the sweeps were designed (D031). The `reproduce` workflow runs on manual dispatch only, in two modes:
  - `synthetic`: every pipeline step on synthetic fixtures in a temporary root, with the OPE simulator steps in a smoke mode of fewer log seeds and truth runs. It checks that each step exits cleanly, that each result file has the keys of the committed one and that the report builds; it checks no number
  - `sample`: downloads KuaiRand-Pure, Hillstrom and the OBD small sample with their checksums (no Criteo, no full OBD), reruns ranking, the simulator inputs, the Hillstrom half of the uplift evaluation and one main-sweep setting, and compares their numbers with the committed results, ignoring timings and commits. The first comparison is exact; any difference across machines is recorded in a new decision before a tolerance is set
- `uplift.evaluate --only hillstrom` skips Criteo and reports no Holm decisions, which need all four comparisons; the OPE simulator modules gain `--smoke`. Without the flags both produce what they did before, which tests check
- Status: Amended by D052

## D051 The notebook is checked against its committed outputs
- Date: 2026-11-08
- `notebooks/demo.ipynb` reads only `results/*.json`, recomputes some summary numbers from per-setting values and asserts they equal the recorded ones, and is committed with its outputs so it reads on GitHub. A test reruns it with nbclient and compares every code cell's text and SVG outputs with the committed ones, ignoring execution counts and metadata; it runs on Linux only, since line endings and paths differ on Windows

## D052 Reproduce workflow as built, and its first runs
- Date: 2026-11-08
- Narrows D050. The synthetic mode writes fixtures into `data/processed` and results into `results/` of the checkout it runs in, so it belongs in a fresh checkout, never next to real data. It runs data quality, ranking, uplift, the simulator inputs, the OBD check, both OPE simulator checks with two log seeds (truth runs unchanged) and the evidence matrix, and checks each result file's top-level keys against the committed one; deeper keys depend on the data. The policy and template sweeps are left out: their frozen designs need 17,000 and 27,285 users, far more than the fixtures hold, and their logic runs on synthetic inputs in the test suite. The report is not built in this mode, since it needs the full OBD campaign; CI builds it from the committed results
- The sample mode reruns ranking, the Hillstrom half of the uplift evaluation, the simulator inputs and main-sweep setting 0 of the policy sweep, and compares them with the committed results, ignoring timings and commits. It downloads KuaiRand-Pure and Hillstrom
- No test runs the default path of the OPE modules end to end; their only change on that path is that the carryover summary sorts the log seeds it is given, which equals the registered order, and a unit test covers it
- First runs at commit f51595f in the container of D015, sharing the cores with other jobs: sample mode in 483 s, with every compared number identical to the committed results; synthetic mode in 119 s with every key check passing. Before this, a full default rerun of the uplift evaluation on Hillstrom and Criteo reproduced `results/uplift.json` apart from timings

## D053 Results differ across machines
- Date: 2026-11-08
- The sample mode on a GitHub runner (ubuntu-latest, the same locked packages: CPython 3.14.10, torch 2.15.0+cpu, LightGBM 4.7.0, faiss-cpu 1.15.1) reproduced the Hillstrom part of the uplift evaluation exactly, and differed from the committed results in ranking, the simulator inputs and policy setting 0. The simulator's response model stopped early at 68 rounds against 51, so its outputs and every simulated policy downstream move; its held-out AUC was 0.693 against 0.694. In the container of D015 the same mode reproduced all four exactly (D052)
- The committed results are those of the container of D015. No tolerance is set: the runner's numbers differ beyond rounding in fitted models and their downstream, so a tolerance would need its own study. The sample mode therefore exits with an error on GitHub runners, and its report of differences is the record of how far a rerun on another machine moves
- Status: Qualified by D062: on one machine, a rare last-bit deviation in the two-tower fit moves a few numbers that follow from it

## D054 Mean open probability of pushed items, measured after the fact
- Date: 2026-11-08
- METHODS 11.5 cites a mean $p_0$ of about 0.28 for the items the policies push and attributes it to D024, which does not report it. Measured post hoc from the simulator inputs that `sim.build` writes (`data/processed/sim`), over all 27,285 users and the 112 day-slots: 0.277 for the cascade list the policies push and 0.277 for the two-tower list. The value agrees with the 0.28 the base-rate range was set from, so the range stands
- Command: `uv run python -c "from pathlib import Path; from push_lab.data import paths; from push_lab.sim import inputs; i = inputs.Inputs.load(paths.processed_dir(Path('.'), 'sim') / inputs.CACHE); print({k: float(v.p0.mean()) for k, v in i.lists.items()})"`

## D055 One treat-everyone interval decides the budget shares
- Date: 2026-11-09
- Fixes D022. `uplift/evaluate.py` wrote `treat_everyone_per_1000` once per dataset and outcome inside the loop over methods, so `results/uplift.json` kept only the last method's interval (random), while each method kept or left out its budget shares by its own interval. A first fix recorded the interval per method (git history)
- Decided: the treat-everyone effect is the same quantity for every method, and per-method bootstraps differ only by Monte Carlo noise, so on small data the methods disagreed on the shares; on the synthetic test fixture only the causal forest showed shares for Hillstrom conversions. Now one bootstrap over the (t, y) cells per dataset and outcome, 1,000 resamples (D012) with seed 0 as in METHODS Section 9, gives the interval in `treat_everyone_per_1000` at that level, and it decides the shares of every method as METHODS Section 10 states. Each share's own interval still comes from its method's resamples. On the fixture the shared interval for Hillstrom conversions contains 0, so no method shows shares there
- Rerun: against the file before this decision, the per-method keys of the first fix are gone and only the four dataset-level intervals change, Hillstrom visit 36.39 to 53.94 (was 36.44 to 53.88), Hillstrom conversion 1.44 to 6.11 (1.17 to 6.12), Criteo visit 9.98 to 10.56 (9.97 to 10.58), Criteo conversion 1.081 to 1.218 (1.082 to 1.218), all per 1,000 rows. All exclude 0, as before, so every budget share is reported as before and no other result, the evidence matrix, report or README changes
- Not guarded, and unchanged by this decision: a method's share interval comes from its own resamples, where a resample with $U(n) \le 0$ gives a sign-flipped or unbounded share. Counted on the committed Hillstrom data: no resample of visits, and for conversions 2 of 1,000 for the T-learner, 1 for the response model and 2 for random (0 in the shared bootstrap, whose smallest value is 0.04). Each such value moves the 2.5% or 97.5% order statistic of a share interval by at most one rank. Criteo was not counted; its intervals lie at least 30 standard errors above 0
- Measured post hoc, 2026-11-09: leaving out the resamples with $U(n) \le 0$ moves the endpoints of the Hillstrom conversion share intervals by at most 0.0066 for the T-learner, 0.0063 for the response model and 0.0164 for random, and no endpoint changes sign. The intervals are kept as computed

## D056 Implementation notes against METHODS
- Date: 2026-11-09
- Where the code differs from the wording of METHODS. Each sentence concerned ends with a pointer here; the METHODS text is otherwise unchanged. None of these changes a committed number, except where stated
- Section 9, cross-check: the scikit-uplift difference is recorded, not enforced; `uplift.evaluate` writes it and does not fail above $10^{-9}$. The unit test asserts the bound on synthetic data, and the committed value is 0.0. No effect on results
- Section 4, latency: `rank/evaluate.py` times feature building and prediction together, for 200 users in one call divided by 200, as the `latency_note` in `results/ranking.json` says; it is neither fine scoring alone nor a per-request latency. The truncation study itself is in `rank/truncation.py`, which uses `rank/cascade.py`. No effect on any other number
- Section 14.1: for the `opens` reward, a count per user-day, $\hat q$ is a LightGBM regressor (L2 objective); it is a binary classifier for `visit` (`OBJECTIVE` in `ope/simulator.py`). The committed results come from this code. No effect on results
- Section 14.3: intervals that involve the truth over run seeds use the normal quantile $z = 1.959964$, not a t quantile: the bias interval, which adds the truth's variance (`validate` in `ope/simulator.py`), and the truth's interval in the carryover post hoc ordering (`_interval` in `ope/carryover.py`); the per-day estimates of that ordering use a t quantile. With 200 truth seeds $t_{0.975,199} = 1.972$, 0.6% wider. Recomputed from the committed results without rerunning anything, with $t$ at the smaller of the degrees of freedom of the log seeds and of the truth runs: in `ope_simulator_amended.json` (96 verdicts, 50 log seeds, $t_{0.975,49} = 2.010$) and `ope_carryover.json` (288 verdicts, 10 log seeds, $t_{0.975,9} = 2.262$) no bias verdict changes; the smallest $|\text{bias}|/\text{se}$ among verdicts with a bias is 2.234 and 2.413. In the first run, `ope_simulator.json` (96 verdicts, truth from 20 shared run seeds, $t_{0.975,19} = 2.093$), two reference verdicts lose their only reason, bias, and would read validated: SNIPS and DR for T on visits (2.034 and 2.065); the control verdicts, the smallest at 2.108, do not change, and the amended run supersedes these (D044, D045). None of the 150 reversal flags of the carryover post hoc ordering changes with the truth interval at $t_{0.975,99} = 1.984$ for its 100 truth runs
- Section 14.4: besides under-coverage and bias, `validate` gives over-coverage as a reason when the Wilson interval of coverage lies above 0.95. It cannot occur in these runs: with every log covered the Wilson lower bound is $n/(n + z^2)$, above 0.95 only from $n = 73$ log seeds, and the runs use 50 or 10. No committed verdict has that reason. The amended run (D044) writes `results/ope_simulator_amended.json`; `results/ope_simulator.json` holds the first run (D043)
- Section 12.7: the secondary "active days per delivered push" is computed as $(\text{active}_p - \text{active}_N)/\text{delivered}_p$, the active days a policy adds over no pushes per push it delivers (`active_days_per_push_over_N` in `results/policy.json`, for R, F, T, S, G and G2). Only that file reports it
- Section 13.5: active days are reported as differences for every pair, and opens per delivered push (with the repeat rate) for every policy, not for every pair. The mean over the 10 seed triples carries a Student t interval (`T975` in `policy/template_compare.py`), which D040 reports and 13.5 does not mention. No effect on results
- Section 13.4: `prior_strength` in `policy/templates.py` returns an infinite $m$, so every $\hat s_a = 0$, also when no arm has $n_a^+ > 0$ or the base rate is not in $(0, 1)$, and clips a negative $m$ to 0, where the formula has no meaning. Whether the clip occurred in the sweeps was not recorded
- Section 5: the user categorical features of the fine ranker are those of Section 3 without the user id (`USER_CATEGORICAL` in `rank/features.py`); the user enters through its rates and the two-tower score. No effect on results
- Section 1: the snapshot user fields were listed in part, and the claim that they leave per-user AUC and NDCG unaffected did not hold for the models used; corrected in METHODS with the measurement of D058
- Section 11.1: the reported validation users also set the stopping round; stated in METHODS and in the evidence claim R1 (D058)
- Section 11.2: $\eta$ is solved on the simulated users, so it differs slightly between the fit and evaluation users of a setting (D058)
- Section 14.1 and D032: one integer seed feeds the draws, the folds and the bootstrap in the simulator check, and the folds and the bootstrap on OBD (D059)
- Section 11.5: the report quoted the first refit as the reference setting; it now quotes the registered grid point, which moved the gate's week-one opens from 0.054 to 0.056
- Section 13.5: the report described B2 as showing no detectable effect next to its registered label "depends on the setting"; it now gives both

## D057 Sweep labels with refit and seed spread, post hoc
- Date: 2026-11-09
- Post hoc, after every registered result. The per-setting verdicts behind the labels of METHODS 12.7 and 13.5 rest on intervals that cover user sampling only, conditional on one model fit and one seed triple. At the reference the SD over the 10 refits is 3.3, 1.2 and 2.2 times the mean bootstrap SE for H1, H2 and H3 (D034), and the SD over the 10 seed triples is 17.7 times for B1 and 19.2 for B2 (D040)
- Sensitivity: each main-sweep setting's SE (its interval half-width over 1.96) is combined with that SD, $\sqrt{SE_j^2 + SD^2}$, and the verdicts are recounted at the registered levels (0.0125 for H1 to H4, 0.025 for B1 and B2). Wins / losses / neither, registered then with the spread:

| Id | Registered | With spread | Label then |
|---|---|---|---|
| B1 | 57 / 7 / 0, beats in most sampled settings | 44 / 0 / 20 | better on average |
| H2-af | 58 / 0 / 6, beats in most sampled settings | 37 / 0 / 27 | better on average |
| H1-af | 0 / 56 / 8, loses in most sampled settings | 0 / 5 / 59 | worse on average |
| H2 | 64 / 0 / 0, beats in most sampled settings | 62 / 0 / 2 | unchanged |
| H3 | 43 / 19 / 2, depends on the setting | 39 / 18 / 7 | unchanged |
| H3-af | 0 / 64 / 0, loses in most sampled settings | 0 / 64 / 0 | unchanged |
| H1 | 1 / 29 / 34, worse on average | 0 / 3 / 61 | unchanged |
| B2 | 28 / 28 / 8, depends on the setting | 10 / 5 / 49 | unchanged |

- Limits: the spread was measured at the reference setting only and may differ elsewhere; the policy refits vary the exploration seed, not the world or evaluation seeds. The sweep averages resample settings with their own seeds, so their intervals and the Holm decisions are unaffected; only the "in most sampled settings" part of three labels depends on this
- Kept: the registered labels and every results file. The report shows the reading beside the label of B1, H1-af and H2-af (`SENSITIVITY` in `report/facts.py`), and `check_readings` fails the build if one of those registered labels changes

## D058 Measurements behind three METHODS corrections, post hoc
- Date: 2026-11-09
- Undated user attributes (METHODS 1): the snapshot fields can reorder items within a user, since both models let them interact with item features; METHODS said they could not. Refitting the fine ranker without the 27 user snapshot columns (`USER_CATEGORICAL`, the three log counts and `register_days`), everything else as in M2, raises fused GAUC (click) on the evaluation half from 0.545 (0.541 to 0.548) to 0.554 (0.551 to 0.558); paired difference with them minus without −0.009 (−0.011 to −0.008), 1,000 user resamples. So they do not inflate the fine ranker's number, and C2 keeps its direction (two-tower 0.598). The two-tower score still uses them; that part was not measured
- Response-model validation (METHODS 11.1): the 20% of simulator-half users that give the reported AUC also choose the stopping round. Splitting them in two, stopping on one half and scoring the other: the committed model (51 rounds) scores AUC 0.6863 on that half, a model stopped on the first half (69 rounds) 0.6854. The optimism is about 0.001, inside the reported interval (0.682 to 0.705); no number changes
- Timing exponent (METHODS 11.2): $\eta$ is solved on the users being simulated. At the reference lift 0.10 it is 0.1637 for the fit users and 0.1639 for the evaluation users; with the fit users' $\eta$ the evaluation users' lift is 0.0999. The difference is negligible and the code is kept
- Commands: one-off scripts against the prepared data and `data/processed/sim/inputs.npz`, not committed

## D059 One integer seed shared by draws, folds and bootstrap in the off-policy checks
- Date: 2026-11-09
- Breaks the rule of D032 that integer seeds used in one run stay distinct: `default_rng(s)` with the same `s` gives the same numbers. In the simulator check one log seed feeds the simulator's draws (`env.draws` in `estimate_log`, `ope/simulator.py`), the cross-fitting folds (`outcome_models`) and the estimators' bootstrap (`est.evaluate` in `estimate_log`, into `bootstrap` in `ope/estimators.py`); the carryover sweep passes its log seeds the same way (`_work` in `ope/carryover.py`). On OBD the fold seed and the bootstrap seed are both 0 (`FOLD_SEED` and `BOOT_SEED` in `ope/obd.py`, used in `outcome_model` and `validate`). In the first bootstrap resample of log seed 1001, every second resampled user index equals the open draw of day 0, slot 0 for one user times 5,000, rounded down
- Effect: a user's count in a resample is set by other users' draws and matches the user's own draw only with probability about 1/5,000, so the resamples carry no information about the user's own outcome and no bias follows. Measured post hoc on the control setting, log seeds 1,001 to 1,010, against folds and bootstrap from keyed streams on the same logs: IPS estimates are identical (they use neither); DR means differ by at most 0.00012 per target; mean interval widths differ by up to about 3% in either direction; of the 18 coverage counts (six targets, IPS, DR and DM) all agree except F with DR (10 against 9), R with DM (8 against 9) and N with DM (3 against 4)
- Not rerun: the registered results are kept as frozen. The analysis and the measurement show no bias, and a rerun with new streams would move borderline verdicts by Monte Carlo noise only, which would be a change of method after seeing the results
- Rule from now on: new code draws every random stream from `world.stream(purpose, *key)` with its own purpose, or from a seed sequence spawned for that use; an integer seed is passed to `default_rng` for one use in a run only. The uses listed here and the shared seed 0 of the evaluation sample and the policy bootstrap (`world.quick_sample`, `design.BOOTSTRAP_SEED`, D033) stay as they are
- Addendum 2026-11-10: also outside the list above, and kept: `uplift/evaluate.py` passes `SEED = 0` to `default_rng` for the bootstrap weights, for the random-score baseline of each trial and, on Criteo, for the rows sampled for the causal forest, and uses it as the `random_state` of the train and test split. Its effect was not measured. The code pointers in this entry name functions since this date; they were line numbers

## D060 "Paired" in the OBD check, corrected
- Date: 2026-11-10
- Wording only. `results/ope_obd.json`, the evidence matrix and the report are unchanged to the byte, and no code that computes a number changed
- In `validate` (`ope/obd.py`) the random logs are resampled with seed 0 and the BTS logs with seed 1, each over its own impressions (147,487 and 1,268,311 in the full campaign). Resample $i$ of an estimate is set against resample $i$ of the on-policy value, so the two are independent draws matched by index, not a paired resample. The ratio intervals and the relative-error summaries are valid for independent resampling of the two logs; only the word was wrong
- Corrected: the docstring of `_ratio` ("the interval of the paired resamples") and METHODS 14.2 ("over 1,000 paired resamples of both logs"). D043 ("median relative error over paired resamples") and D044 ("its paired-resample interval") keep their text and point here
- Still paired: in `empirical_target` the two targets share the seed, the impressions and the resamples of the random logs, so the difference of the two IPS estimates (the "paired change" of D046) is paired. The on-policy resamples in its denominator are independent, as above
- Limitation of that post hoc check: the empirical (item, position) frequencies are computed once from the BTS logs and held fixed while those logs are resampled for the on-policy value, so its interval leaves out the sampling noise of the target itself

## D061 Crossing intervals are conditional on a crossing
- Date: 2026-11-10
- A note on METHODS 12.7, which says a flip is located "with an interval from the same bootstrap" and leaves out which resamples enter. No code and no result file changed
- The interval is the 2.5% to 97.5% range of the interpolated crossing over the resamples in which the two points have opposite signs; resamples without a sign change are left out, so it is conditional on a crossing, and the share of resamples kept is reported as `resamples_crossing`
- Applies wherever the rule of 12.7 locates a flip (`flips` in `stats.py`): `results/policy.json`, `results/templates.json` and `results/ope_carryover.json`

## D062 Outputs of the two-tower fit vary between runs
- Date: 2026-11-10
- Found by comparing runs of unchanged source on synthetic fixtures (4,000 rows). No code and no result file changed
- Cause: the first call of `torch.logsumexp` in a process, with 4 threads, occasionally returns values 1 to 45 float32 ulps off for the rows of one thread's chunk; 4 of 280 fresh processes that run torch 2.15.0+cpu alone show it. `rank.evaluate` and `sim.build` both start with the two-tower fit of the evaluation cutoff, so in such a run the tower's weights differ in their last bits. The repository's code plays no part
- Seen in `rank.evaluate`: under `feature_drift.tower_score`, the five quantiles of `c2_evaluation_rows` and the five of `c2_on_the_same_validation_rows` differ by 1 to 5 units of $10^{-6}$, in 6 of 71 runs with fixture seed 0, and the deviating runs do not all agree with each other. Every other number of `ranking.json` was identical in each deviating run compared in full
- Seen in `sim.build`: in 1 of 18 runs the two-tower scores of the candidate lists differ by up to $7 \times 10^{-6}$, which swaps 4 of 5,600 positions of the two-tower list and their $p_0$. The cascade list, which every primary comparison uses, and `results/simulator.json` were identical
- Scope: the ten quantiles are diagnostics that no comparison, verdict or reported number reads. The two-tower list feeds only T on that list and the secondary comparison L1. Anything computed from the tower could move in such a run; apart from the above, nothing did. The committed results come from one run of each step on the real data and may hold either outcome; the size of the difference on the real data was not measured
- Kept as is: one torch thread, or a warm-up call before the first fit, would remove the variation and would change how the registered outputs are produced
- D053 said the container of D015 reproduces the results exactly; that holds apart from this

## D063 OBD check with ten-minute blocks as resampling units, post hoc
- Date: 2026-11-10
- Post hoc, and it changes no registered result. `results/ope_obd.json` and `results/evidence.json` are unchanged to the byte, the verdicts of D046 stand (with impressions as resampling units no estimator passed on the full Men's campaign) and the project has no Tier B result. New code `ope/obd_blocks.py` writes `results/ope_obd_blocks.json`; the rule of METHODS 14.4 moved unchanged into `obd.verdicts`, which both runs call
- Why: resampling impressions treats them as independent, and in these logs they are not, so the intervals of D046 are too narrow. In the Men's campaign 37% of the complete impressions of the random logs and 31% of those of the BTS logs show the same three items in the same order as the impression before them, and the click rate differs between adjacent ten-minute blocks with 2.4 times (random logs) and 2.1 times (BTS logs) the variance that independent impressions would give, a ratio that does not separate clustering from drift. Source: github.com/sHyanorn/ope-checks at b80bd36, Section 3 of `obd/PREREGISTRATION.md` and, post hoc there, `obd/posthoc/results/units.json`, which gives these figures and in which the standard deviation of the IPS ratio over block resamples is 1.44 times the one over impression resamples
- Method (Section 5 of that registration): a resample draws 1,008 ten-minute UTC blocks with replacement, and a block carries the rows of both logs that fall in it; 10,000 resamples from the random stream registered there. Target, $\hat q$ and point estimates are those of D046, so only the intervals change. Only the full campaign is recomputed: the reading of D046 rests on it, and the small-sample verdicts stay as registered
- Estimates as a ratio to the on-policy value with their block intervals, and the intervals of D046 in square brackets: DM 0.881 (0.862 to 0.902) [0.868 to 0.895], IPS 0.891 (0.789 to 1.004) [0.815 to 0.966], SNIPS 0.908 (0.804 to 1.022) [0.830 to 0.985], DR 0.897 (0.796 to 1.006) [0.824 to 0.975]. The on-policy click rate is 0.00674 (0.00660 to 0.00689) [0.00665 to 0.00683]
- The registered rule applied to these intervals: those of IPS, SNIPS and DR contain the on-policy value and that of DM does not, and every median relative error (0.12, 0.11, 0.09, 0.10) is below 0.5. With blocks, then, IPS, SNIPS and DR would pass and DM would fail
- The pass of IPS is marginal and depends on the random stream. The upper end of its interval is 0.006753 against an on-policy value of 0.006743, 0.15% above it (DR 0.43%, SNIPS 2.0%). Under 100 other streams (seeds 20261111 to 20261210 in place of 20261110; `full.other_streams`) IPS passes in 67, DR in 98, SNIPS in all 100 and DM in none; the upper end of IPS ranges from 0.006716 to 0.006782 and that of DR from 0.006739 to 0.006800
- What a pass means here: with these intervals the check cannot tell the estimate from the on-policy value. The estimates did not move. IPS is still 0.891 of the on-policy value, and its interval reaches down to 0.789, so a shortfall of about 21% is not excluded either. The rule also compares each interval with the on-policy point value, whose own uncertainty does not enter it
- Post hoc target of D046, the BTS logs' own frequencies, here recomputed in every resample together with the on-policy value (D060 noted that they were held fixed): 0.917 (0.822 to 1.017) [0.848 to 0.989] of the on-policy value, a change of +0.026 (−0.021 to 0.074) [−0.004 to 0.059] from the fixed prior. The interval of the change still includes 0
- Tier: unchanged. The rule was registered together with its resampling unit, the unit was changed after the results were known, and the outcome for IPS turns on the random stream. No estimator is called validated on OBD, and no number that depends on one is reported

## D064 Source readings in METHODS 11.2 to 11.4, corrected
- Date: 2026-11-14
- Seven sentences of METHODS 11.2 to 11.4 and one of D023 read their sources more strongly than the sources state. Each now carries a dated note beside it; the registered text, ranges, reference values and every result are unchanged
- In short: Bie et al. report no average push CTR; Bidargaddi et al. compare sending with not sending; the LinkedIn pair of Prabhakar et al. comes from a policy that was not ramped to all users; Duolingo's half-life was a guess; other online tests reported changes in opt-outs; the plausibility band is drawn from gains

## D065 Confirmatory OBD results of ope-checks, cited
- Date: 2026-11-14
- D063 cites github.com/sHyanorn/ope-checks (at b80bd36) for the Men's campaign only, which is that project's development campaign and enters none of its verdicts. Its confirmatory campaigns are All and Women's, registered before that project computed any of their outcomes; published results of others on these campaigns were known then (obd/PREREGISTRATION.md at 2fe8163, lines 51 to 58)
- With intervals over 10,000 resamples of ten-minute blocks, IPS of BTS under its fixed prior, as a ratio to the on-policy click rate, is 0.948 (0.867 to 1.033) on All and 1.004 (0.917 to 1.099) on Women's. That registration also judges a pooled unit, All and Women's weighted 0.54 and 0.46 (line 65), on which IPS is 0.974 (0.915 to 1.036) (README.md line 32). Each is labeled "no shortfall shown" by the rule registered there (README.md lines 32 and 33 at 2fe8163; the rule at PREREGISTRATION.md line 100), the label that registration named beforehand as the likely result (line 102). DR was not run on these campaigns (line 103)
- Under the same block intervals the Men's IPS ratio also contains 1: 0.891 (0.789 to 1.004) in D063, 0.891 (0.790 to 1.005) in ope-checks (README.md lines 74 and 81). The campaigns differ in their point estimates. With rows or impressions as resampling units (post hoc there, README.md line 87), the All and Women's intervals still contain 1 while the Men's lies below it. All is not a clean hold-out from Men's: all 34 pairs of Beta parameters of the Men's prior occur among the 80 of All, and Women's shares no pair with Men's (README.md line 99, post hoc there)
- Reading: "no shortfall shown" means that these intervals do not exclude the on-policy value; All's interval also contains 0.89, the Men's ratio. The Men's shortfall of about 10% (D046) rests on intervals over impressions, and under those the other two campaigns show none; with block intervals none of the three shows one. These are another repository's results, cited and not recomputed here. The registered verdict stands: no estimator was validated on the full Men's campaign by the rule of METHODS 14.4, and the project has no Tier B result

## D066 Long-horizon OPE in the simulator, pre-registered
- Date: 2026-11-14
- Made after the carryover sweep (D047, D048), in which per-day DR reverses the ordering of no pushes against one push a day at 23 of 24 settings. Question, designs, estimators, intervals, labels and decision rules as in METHODS 14.7; Tier C
- Why two new designs: under the exploration policy of 11.7, a user-week that follows no pushes or two pushes a day throughout has probability about $6 \times 10^{-6}$ or $8 \times 10^{-10}$ (METHODS 14.7), so estimators on those logs never see the weeks that matter. E2 keeps randomization per round with rounds of a week; E3 is the plain A/B test, the answer a long-horizon estimator should match
- Why the state controls: S0 and the simulator's annoyance both count recent deliveries, and the 7-day window of S0 is close to the reference fatigue half-life of 7 days, so an estimator could succeed because its state mirrors the simulator, as G2 gained from the simulator's structure (D034). S-oracle bounds what a state can do, S-half and S-double show the cost of a wrong memory, and the fatigue half-life settings move the simulator away from S0
- A prototype on synthetic inputs (no KuaiRand user and no setting of this design), not committed, led to three choices: E3 and the SMIS mass were added, FQE uses 100 boosting rounds, and FQE-week gets refit intervals
- Budget: about 2 hours on 4 processes. Before any run on evaluation users, the committed code is timed on synthetic inputs of full size (as D031 and D042) and the projection is recorded in a new entry; a run that takes more than 1.5 times the projection stops and is reported. For scale, D043 ran 100 logs of per-day estimation with two rewards in 1,330 s on 4 processes, about 53 s per log
- Random streams (D059): arm draws purpose 7, bootstrap and refits purpose 8, folds of per-day DR purpose 9; truth seeds 300,000 + k; log seeds as in METHODS 14.7, and 7,000 for the surrogate model. The design is fixed in code at the commit that runs it (as D042), and the results record that commit

## D067 Duolingo study, pre-registered
- Date: 2026-11-14
- Questions, data, logging check, estimators and decision rules as in METHODS 15. The results are Tier A, limited to the value of one notification under a template policy given the logged histories: the logs randomize each round's template by design, so that value is a randomized comparison, as in Section 10 (METHODS 15, "Tier"). Volume fatigue and long-term effects stay outside Tier A; SPEC Section 5 changes accordingly in the same commit
- Data handling: `download --only duolingo` fetches the six files from Dataverse (each request redirects to a signed storage URL; resumable with Range) and checks size and the published MD5. `prepare --only duolingo` reads one archive at a time, writes each Parquet member to a temporary file under `data/raw/duolingo/`, converts it row group by row group to `data/processed/duolingo/` with the columns METHODS 15 needs (the recency of each template as 12 floats, $j_t$, the days since the previous notification and the history length) and deletes the temporary file. Other members (`.DS_Store`, `._` and `.crc` files) are skipped, and a member path that would leave the target folder is refused. Nothing from the data is committed; `results/duolingo.json` holds aggregates only. Never in CI, which uses a synthetic fixture
- Checks that stop the conversion: a schema other than the six columns; row counts other than 87,665,839 (training) and 114,486,159 (test), as the readme gives them; a selected template outside its eligible set; a letter outside A to L. Reported: the range of `datetime` (the readme says 35 days, the paper 34), the mean of $j_t$ and the share of rows with $j_t > 0$, and the share of rounds with one eligible template
- Disk: the archives take 9.35 GB and one Parquet member is extracted at a time; if the projected total after a member would leave less than 5 GB free, the conversion stops there and reports
- Known before this registration: the results of the paper named in METHODS 15, the dataset's readme and metadata, and the schema and row-group layout of training part 1. No row value was read
- No new dependency: pyarrow, numpy, scipy and LightGBM are locked, and tarfile is in the standard library
- Random streams (D059): purpose 10 for the training sample of $\hat q$ and the test sample of DM and DR
- Also changed in the same commit: SPEC Section 4 (optional item 1 uses all parts), Section 5 (the Tier A row) and Section 9 (the Duolingo row); D010's status points here
- Budget: about 3 to 4 hours on 4 processes for conversion and analysis. Before the run, the committed code is timed on the synthetic fixture and on the first part, and the projection is recorded in a new entry; a run that takes more than 1.5 times the projection stops and is reported. Measured times are recorded with the results

## D068 Download requests carry a fixed User-Agent
- Date: 2026-11-14
- Dataverse refuses requests that carry urllib's default User-Agent (`Python-urllib/3.14`), so the Duolingo files could not be fetched. `data/download.py` now sends `User-Agent: dataset-downloader/1.0` with every request: a generic download client, with nothing about the project or a person. Dataverse answers each file request with a 303 to a signed storage URL; urllib keeps the header across the redirect, as it keeps Range, and a test checks both
- The requests to every other source change the same way (Zenodo, minethatdata.com, Hugging Face, GitHub, research.zozo.com). A file is still accepted only when its size and checksum match, so no stored file and no result changes

## D069 Long-horizon OPE: readings and implementation
- Date: 2026-11-14
- `ope/horizon.py` implements METHODS 14.7 as registered in D066, with the readings and the one change below, all fixed before any run
- Readings:
  - The validation verdict reads coverage only with 50 logs, as the "Validated" rule of 14.7 gives for the reference; with 10 logs it reads the bias interval alone. This covers the state controls at the reference, which run on the first 10 log seeds
  - The state reading at the reference compares S0 with the controls on the same first 10 logs; the primary labels of S0 use all 50
  - At the reference the FQE-week interval from 50 refits applies to the four control states as well as to S0
- Change to the implementation check: its 12 bias intervals use Student t quantiles at level 1 − 0.05/12, with the Welch degrees of freedom of the bias (9 in the control, where the truth is exact). 14.7 states that a correct implementation fails the check with probability at most 0.05; with normal quantiles and 10 logs in the control it fails about 13% of unbiased simulated runs of the summary code, and about 4.9% with t quantiles (tests/ope/test_horizon.py). The validation verdicts keep the normal quantile of 14.3 and 14.6, under which an unbiased estimator with 10 logs is labelled biased about 8% of the time rather than 5%
- Diagnostics: the Kish effective size of the last round's ρ, the largest ρ over all rounds, the SMIS mass and the effective size and largest weight of per-day DR are summarized per setting, design, estimator and target as their mean, minimum and maximum over the logs
- Random streams (D059): arms from `stream(7, log seed, week)` on E2 and `stream(7, log seed)` on E3, in the order N, T½, T, T2; user resamples from `stream(8, log seed, 0)`, one set per log shared by every estimator, state and target, so the two targets of each difference are resampled together; refit r of FQE-week from `stream(8, log seed, 1, r)`; folds of per-day DR from `stream(9, log seed)`. Otherwise, log and truth seeds go only to the simulator's draws and to the keyed streams the policies already use. `outcome_models` accepts a generator for its folds; with an integer seed it does what it did before
- SMIS divides each state's sum of c by the number of logged users in that state at the next round: the marginalized estimator of Xie et al. (2019) with the empirical transitions of the logs, which reduces to the formula of 14.7
- S-oracle accumulates the decayed volume slot by slot and the return stock day by day as the simulator does; a test checks that the two reproduce the simulator's organic visit probability exactly

## D070 Duolingo study: download, conversion and implementation
- Date: 2026-11-14
- `download --only duolingo` fetches the six archives and the dataset's readme (3,322 bytes, MD5 5bbb0eccd2afe0fe148fb1beb9b7027b), seven files where D067 names six
- Conversion (`data/duolingo.py`): besides the stops of D067, a null in `datetime`, `eligible_templates`, `selected_template`, `session_end_completed` or a history entry, a repeated letter or an empty eligible set, and an archive member that is a link or another special file stop it. Every regular file whose name starts with `._` or does not end in `.parquet` is skipped and listed (D067 named `.DS_Store`, `._` and `.crc` files; Spark may also leave `_SUCCESS`), and the row counts of D067 would catch data left in one. A null history counts as empty and a null language as a value of its own; the report counts both, and gives the range of days-before in the histories and the number of entries outside [0, 30]. A report from an earlier run is removed when a conversion starts
- Logging check: ratios per eligible-set size are computed on the rows of that size
- DL2: if any eligible template's recency lies outside [0, 30] days, the curve is not fitted and the count is reported; the paper's form is fitted regardless. A fit stops at a bound when log ĥ lies within 10⁻⁶ of log 0.25 or log 365
- DL2 standard errors, a change to METHODS 15: in the paper's form, the standard error of each parameter other than log h is the larger of the one from the full Hessian and the one with log h held at its estimate; log h and the parameters of the curve keep the one from the full Hessian. With gamma near 0, h is not identified; at a point where the score of h is not 0, such as a bound, the full Hessian then shrinks the standard error of gamma toward 0 (by a factor above 10 in a test). At an interior maximum the two agree as gamma tends to 0, and taking the larger never narrows an interval; both are reported. The optimizer runs with ftol 10⁻¹⁵ and gtol 10⁻¹⁰, since the mean log-likelihood is flat in gamma and h
- Outcome model: an absent recency and the absence of a previous notification are missing values
- Within-day factor: j_t counts every earlier entry of the day, so on the 10% sample of DM and DR, on the completed rounds of DL2 and on the per-size logging ratios the factor 1 + 2 j̄_d is larger than those rows need, and their intervals are wider than the within-day bound requires. With 4 perfectly correlated rows per user and a 10% sample, the factor gives a standard error 1.75 times the true one. Every interval reports its number of days and its largest j̄_d, and the results give j̄_d of every day over all rows
- Random streams (D059): the outcome-model sample from `stream(10, 0, file, row group)` and the DM and DR sample from `stream(10, 1, file, row group)`, keyed by converted file and row group; synthetic Duolingo data from purpose 11
- The inconclusive flag of 14.1 compares the conservative intervals of IPS and SNIPS on all test rounds with those of DM and DR on the 10% sample
- DL3 scores and the prior strength m come from the template policies' own code (`ArmStats`, 13.4), fed with the sums of the training rounds
- Status: Amended by D073 (conversion stops)

## D071 Projected run times of the long-horizon and Duolingo studies
- Date: 2026-11-14
- Measured with the committed code on synthetic inputs in the 4-vCPU container of D015, one thread per worker process; the main process, which fits the Duolingo outcome model on four threads and runs DL2, is not limited to one. A run that takes more than 1.5 times its projection stops and is reported (D066, D067)
- Long-horizon study: one job of each kind, alone on the machine, on a synthetic population of 5,000 users with 112-item lists. An E1 log takes 55.5 s with S0 and 169 s with S0 and the four controls; an E2 log at the reference, with 50 FQE-week refits, 78.8 s with S0 and 398 s with all five states; an E2 log elsewhere 3.4 s with S0 and 15.1 s with all five; an E3 log 0.6 s; the four truth runs of one seed 0.25 s. The design has 120 E1 logs (30 with the controls), 50 E2 logs at the reference (10 with the controls), 70 elsewhere (20 with the controls), 120 E3 logs and 1,400 truth seeds: 18,100 CPU s. Four jobs at once took 61 s each against 55.5 s alone, so the projection is 18,100 × 1.1 / 4 ≈ 5,000 s, about 83 minutes, and the stop line 125 minutes. Peak memory 0.7 GB per process
- Duolingo study: two synthetic archives of two Parquet members each, 8,000,000 rows in total in row groups of 2,000,000 like the real ones, 234 MB compressed. Conversion took 11.5 s; the analysis on 4 processes 270 s: the training pass 13.5 s, the outcome model 0.9 s, the test pass 60 s and DL2 with its grid 196 s on 1,195,883 completed rounds. Scaled to the dataset readme's 87.7 million training rows and 114.5 million test rows and about 26 million completed rounds (a completion rate near the paper's 0.13), the analysis takes about 6,300 s; the conversion, scaled by compressed bytes (9.35 GB against 234 MB), about 460 s. The projection is about 113 minutes, and the stop line 169 minutes. On the synthetic archives each pass had two jobs for the four workers, so the scaled passes may be overstated. DL2 takes most of it, and its number of iterations on the real data is not known. Peak memory was 2.0 GB in the main process and 1.4 GB per worker; the main process holds the completed rounds at 84 bytes each, about 2.2 GB on the real data and twice that while they are joined
- D067 also asks for a timing on the first archive before the run. It needs the downloaded data, so it is recorded in an entry of its own after the download
- Commands: one-off scripts that call the committed modules, not committed

## D072 Conversion time of training part 1 and the revised projection
- Date: 2026-11-14
- D067 asks for a timing on the first part before the run. With the code of 9f1a87c, `duolingo.convert_archive` converted `train-part-1.tar.gz` as `prepare --only duolingo` does, in one process with no thread limit set, in a container of 4 vCPU and 15 GB RAM, as in D015. Only times, counts, sizes and the names of the skipped members were taken from it; the analysis did not run on the real data, and no test archive was opened
- The archive holds one Parquet member of 1,719,459,145 bytes: 25,613,243 rows in 13 row groups, with 308,370,355 history entries. A folder, `.DS_Store`, `._.DS_Store` and a `.crc` file were skipped. The conversion took 75.8 s, of which 60.9 s converted the member and the other 14.9 s went mainly to writing it from the archive to the temporary file. The output takes 1,128,785,584 bytes; peak memory was 2.7 GB
- Per compressed byte the conversion runs at about the rate measured on the synthetic archives of D071 (52 ns against 49), but a row of part 1 takes 57 compressed bytes against 29, so it takes about twice as long. Scaled by compressed bytes (9.35 GB against 1.45 GB) the six archives take 488 s, scaled by rows (202,151,998 against 25,613,243) 598 s; the projection takes the larger, against 460 s in D071
- The analysis keeps the projection of D071, 6,300 s scaled from synthetic data, since no part of it runs on the real data before the run. The number of DL2 iterations on the real data is not known; the stop line of D067 at 1.5 times the projection bounds that risk. The projection is about 6,900 s, 115 minutes, and the stop line 172 minutes (D071: 113 and 169)
- Disk: scaled by rows, the converted data take 8.9 GB. In the container of the timing, the run starts from an empty `data/processed/duolingo/` with 20.4 GB free, so about 11.5 GB stay free once all six are converted; a member of the largest archive, about 2.15 GB at the ratio of part 1, needs 9.3 GB free under the rule of D067
- The converted part 1 was deleted after the timing, so the run converts all six archives
- Command: a one-off script that calls the committed modules, not committed

## D073 Duolingo conversion: NaN values, repeated letters and summaries from other code
- Date: 2026-11-15
- A NaN in `datetime` or in a history entry's days-before passed every stop of D067 and D070: it reached the converted file, was not counted outside [0, 30], made the argmax of a policy with the recency penalty pick its template, and a NaN time became the smallest int64 as a day. A NaN or an infinite value in either column now stops the conversion, as a null does (D070)
- A repeated letter whose bits carried past the twelfth raised an IndexError in place of the stop D070 gives it; it now stops the conversion with that message
- A finished archive's summary was reused by its name whatever code had converted it. Each summary now records the repository commit at which the archive was converted, which `prepare --only duolingo` takes as the analysis does, refusing uncommitted changes to `src`, `pyproject.toml` or `uv.lock`. An archive converted at another commit, or with none recorded, is converted again, so any new commit converts all six again. The conversion report records the commit per split

## D074 Stop lines of the long-horizon and Duolingo runs
- Date: 2026-11-15
- D066 and D067 stop a run that takes more than 1.5 times its projection, and D067 records measured times with the results. No code stopped a run, and the conversion's time was recorded nowhere; the analyses already wrote their own `timings_s`. The code takes the projections as D071 and D072 record them, about 5,000 s for the long-horizon study and about 6,900 s for the Duolingo conversion and analysis together, and stops at 1.5 times each in wall-clock time: 7,500 s and 10,350 s (D071: 125 minutes; D072: 172 minutes)
- Long-horizon study: once the line passes, the run stops while it waits for a worker's result and terminates the workers. Per-log files already in `results/runs/ope_horizon/` stay; `results/ope_horizon.json` is not written. The summary after the last log is not checked
- Duolingo study: each archive's conversion time is recorded in its summary and summed per split in the conversion report, and the conversion stops before each member and between row groups once the time of its archives passes the line. The analysis counts the conversion's time first, then stops while it waits for a worker's result, after the outcome model and at each evaluation of the likelihood gradient in the DL2 fits and their Hessians. The other steps after the test pass (joining the completed rounds, the logging check, DL1, the grid and DL3) take seconds and are not checked. A stopped analysis writes no results file. The conversion's time and commit are copied into the results under `conversion`
- A stopped run exits with the time spent and the line, and is reported in an entry of its own

## D075 Duolingo study: training precedes test
- Date: 2026-11-15
- METHODS 15 states that training and test days do not overlap, so that no cross-fitting is needed, and the logging check and DL2 group the rows of both splits by day number, which holds only if both splits share one clock. Nothing checked either
- The analysis now stops before its first pass, writing nothing, unless the largest training `datetime` is at most the smallest test `datetime`, both from the conversion report. A test clock that restarts or interleaves with training stops it, and so does test data earlier than training, which would put later data into the scores and the outcome model
- If the files split within a day, that day holds rows of both splits: the logging check and DL2 pool its rows as one day, which they are, and the scores and outcome model of DL1 and DL3 come from training rows only, none later than any test row. The ranges of both splits are in the results under `conversion`

## D076 DL2: a fit that does not converge is not read
- Date: 2026-11-15
- METHODS 15 reads gamma and h from the paper's form and gives no rule for a fit whose optimizer reports failure. If L-BFGS-B ends without success, neither is read: both readings are "fit did not converge", beside the optimizer's message and the estimates and intervals as computed. This can withhold a reading at a maximum the optimizer could not confirm, as when its line search fails at the limit of floating-point precision. The curve is descriptive and keeps its `converged` flag

## D077 DL2: templates never compared
- Date: 2026-11-15
- A template never eligible in the completed rounds with |A_t| > 1 does not enter the likelihood, so its c_a made the Hessian singular and the run failed after both passes. If that template is A, the other c_a are determined only up to a common shift: in a synthetic test the code then gave them standard errors of 27 to 48 in the paper's form and 0 for ten of the eleven in the curve, with no error
- Such a template now has no c_a in either fit, as the curve leaves out empty bins, and the earliest letter that occurs takes c = 0, which is A whenever A occurs: a change to METHODS 15, which gives every template a c_a and sets c_A = 0. The results list the templates left out (`templates_left_out`)
- A template that is eligible in these rounds but never selected, or selected in every round in which it is eligible, has no finite c_a; the analysis then stops before the DL2 fits, naming the template, and writes no results file, as for D075

## D078 Step of the numerical gradient in the delta method
- Date: 2026-11-15
- The code computes the delta-method intervals of METHODS 15 with a gradient by central differences, with step 10⁻⁶ max(1, |μ_i|). For a ratio whose denominator is a mean near 10⁻⁶ that step is as large as the mean: the derivative in that mean was 33% too large at 2 × 10⁻⁶, infinite at 10⁻⁶ and of the wrong sign below, so the interval of a rare template's ratio could be wrong or NaN, which the logging check would not flag
- The step is now 10⁻⁶ |μ_i| (10⁻⁶ when μ_i = 0), so the relative error of the derivative of a ratio no longer depends on the scale of the means. A test compares the standard errors of ratios, lifts and differences of ratios, at scales from 10⁻¹² to 10³, with those from the exact gradient: they agree to 10⁻⁷ in relative terms (at most 8.5 × 10⁻¹¹ when written), where the old step was off by up to 33%. For means near the mean reward of 0.13, the two steps give derivatives that differ by at most about 3 × 10⁻¹⁰ in relative terms

## D079 Long-horizon OPE: the run
- Date: 2026-11-15
- Run as registered in D066 and D069, at commit 6e59194, in a container of 4 vCPU and 15.7 GiB RAM, with no other job of this project running and no restart. KuaiRand-Pure was downloaded and `sim.build` rerun first; `results/simulator.json` differed from the committed file only in its timings, which were not kept (as D032)
- Time: 3,800.5 s against the projection of about 5,000 s (D071) and the stop line of 7,500 s (D074). The resident memory of all its processes, summed and sampled every 30 s, peaked at 3.1 GiB
- Implementation check: all 12 bias intervals of PDIS-week and arm means contain 0 at level 1 − 0.05/12, so the results are read
- Primary results, at the reference with S0, where the truth is $D_N = 0.0129$ and $D_{T2} = -0.0148$: on E1, SMIS reverses $D_N$ and is not validated for $D_{T2}$ (under-coverage), and FQE is not validated for $D_N$ (bias, under-coverage) and reverses $D_{T2}$; on E2, PDIS-week and SMIS-week are validated and do not separate for both, and FQE-week has the correct direction for both but is not validated (bias for both, under-coverage for $D_{T2}$); on E3, arm means are validated and do not separate for both, with separation 0.28 and 0.52. No design recovers the ordering, as METHODS 14.7 expected before the run
- State reading: no estimator depends on knowing the simulator's memory, at the reference or at either fatigue half-life
- Arm means: the half-width of the interval of $D_N$ and $D_{T2}$, projected to all 27,285 users, is about 0.007
- Results in `results/ope_horizon.json`; per-log estimates and truth runs under `results/runs/ope_horizon/`, not committed

## D080 Duolingo study: the run
- Date: 2026-11-15
- Run as registered in D067 and D070, at commit 6e59194, in a container of 4 vCPU and 15.7 GiB RAM, with no other job of this project running and no restart. The six archives and the readme were downloaded in about 6 minutes, each with the size and MD5 of `sources.py`
- Time: the conversion took 452.4 s (186.7 s training, 265.7 s test) against the 598 s of D072, and the analysis 4,610.1 s against the 6,300 s of D071: the two passes with the outcome model 969 s and the steps after them 3,641 s. Together 5,062.5 s, against the projection of 6,900 s and the stop line of 10,350 s (D074). The resident memory of all its processes, summed and sampled every 30 s, peaked at 3.0 GiB in the conversion and 8.9 GiB in the analysis. The converted data take 7.97 GB, and free disk fell to 9.8 GB at the end of the conversion
- Conversion: row counts as the readme gives them; `datetime` runs from 0 to 14.99999 in training and from 15.0 to 32.84 in test, so training precedes test (D075), and the logs span 33 days, 18 of them test days, against 34 and 19 in the paper and 35 days in the readme. The mean of $j_t$ is 0.0044 in training and 0.0012 in test; rounds with one eligible template are 2.9% and 2.6%; no language or history is null and no history entry lies outside [0, 30] days. The archive named `test-part-1` holds the folder `test-part-3/`, and `test-part-3` holds `test-part-1/`; files are read in the order of the archive names, so no result depends on it
- Logging check: no template's conservative interval over all rows lies wholly outside 0.995 to 1.005, so the logs are taken as uniform and the results are read. Template I is never eligible, and C only in rounds where it is the only eligible template
- DL1: the mean test reward is 0.12950 against the paper's 0.1295, and all eight rows are replicated, so DL1 is answered replicated
- DL2: on 25,181,164 completed rounds; C and I have no c_a (D077), and both fits converged. The paper's form gives $\hat\gamma = 0.0132$ (conservative interval 0.0050 to 0.0213), so $\gamma = 0.017$ is consistent with these data, and $\hat h = 10.9$ days (1.4 to 88.5), so $h$ is not determined. On the curve, a template last sent within 1.5 days completes 1.4% less often (0.4% to 2.4%) than one not in the history; the estimates for older showings lie between −1.2% and −0.5%, with intervals that contain 0 beyond 2.5 days
- DL3: with prior strength $m = 64{,}517$, RD − U is +0.00174 by IPS (conservative interval 0.00126 to 0.00221, $p = 7.8 \times 10^{-13}$): RD better, with an estimate positive and below 0.0021 as expected before the run. RD − D0 is +0.00029 (−0.00002 to 0.00061, $p = 0.065$): no detectable difference, near the expected 0.0002
- Results in `results/duolingo.json`, Tier A within the limits of METHODS 15

## D081 Undefined resamples and coefficients stop the run
- Date: 2026-11-22
- Three places turned an undefined value into a number. `summarize` in `ope/estimators.py` left a resample out of the SNIPS interval when its weights summed to 0, where SNIPS is 0/0; `p_value` in `stats.py` returned 1 when no resample had a value; `_normalized` in `uplift/curves.py` returned 0 for a Qini coefficient or an AUUC whose denominator was 0. Each now raises an error; the first two count the resamples, the third gives the number of rows. No result file changed, because no committed number passed through any of the three, as the next items show
- SNIPS on OBD: `obd.verdicts` reduces the SNIPS resamples with `np.median`, `np.percentile` and `np.mean`, which return NaN if one resample is NaN. Under `validation.SNIPS`, the `relative_error_median`, `relative_error_interval`, `rmse` and `ratio_to_on_policy` are finite for `small` and `full` in `results/ope_obd.json` and for `full` in `results/ope_obd_blocks.json`, and SNIPS passes under all 100 other streams (`full.other_streams.SNIPS.passes`), which needs a finite median each time
- SNIPS in the simulator: `results/ope_simulator.json` and `results/ope_simulator_amended.json` keep no interval per log, so the sends and the resamples were replayed without data. A logged send depends on the log seed, day, slot and user index and on whether the slot is the user's best (`EpsilonGreedy.act`), not on any outcome; the resampled indices depend on the log seed and the number of users (`bootstrap`). A user counts for a target only if some day has positive weight under every assignment of the user's best and second slot and, for F, under the fixed slot tried. Over log seeds 1,001 to 1,050, with 1,000 resamples of 5,000 users each, the fewest draws of such users in one resample are 5,000 for T and T½, 4,867 for N, 516 for T2 and 279 for F (the smallest over the four fixed slots), and R gives every send vector positive probability. So no resample of any log has a weight sum of 0, whatever the users' profiles are. `results/ope_carryover.json` reads IPS and DR only, and `results/ope_horizon.json` the DR column with intervals from `np.percentile`
- p-values: all 1,556 committed p-values from `p_value` stand beside an interval from the same resamples: 1,320 in `results/policy.json`, 230 in `results/templates.json`, 2 in `results/ranking.json` and 4 in `results/uplift.json`; the two in `results/duolingo.json` are normal tests and do not use it. In the first two files that interval comes from `np.percentile` and is finite, so no resample was NaN. The two p-values of exactly 1 are values of the formula. H4 in policy setting 38 has a difference of exactly 0 and the interval −0.013467 to 0.013467; its p of 1 means that at least half the resamples are at or below 0 and at least half at or above it. B2 in template setting 61 has the interval 0 to 0 around a difference of 0, which requires equal opens under RD and D0 for every user, so every resample is 0
- Ranking: a resample has no value when it holds no eligible user. Among the 1,000 resamples of the 13,500 evaluation users (`resample_indices`), the one with the fewest distinct users has 8,389, so at most 5,111 users are missed, and every estimate on those users has at least 9,139 eligible ones (`users` in `results/ranking.json`); the 1,000 users of the truncation sample are all eligible. No resample was left out there, C1 and C2 included. The diagnostic on the fine ranker's validation rows has 4,121 eligible users among validation users whose number the file does not record; if a resample draws users independently, it holds no eligible user with probability below $e^{-4121}$
- Uplift coefficients: the Qini denominator is $t_r (n - t_r)/2 + c_r (n - c_r) N_T / (2 N_C)$, with $t_r$ and $c_r$ the treated and control responders, and is 0 only if no treated row responds or every row is a treated responder; the AUUC denominator is 0 only if the outcome is constant within each arm. Both were confirmed by enumerating the class totals up to 5 each. The rarest outcome is conversion on Hillstrom: 98 treated and 59 control responders among 21,347 test rows, the counts that give the committed `treat_everyone_per_1000` of 3.625671 with 10,694 treated rows (`treated_share_test`). If a resample draws rows independently, it holds no treated responder with probability $(1 - 98/21347)^{21347} < e^{-98} \approx 3 \times 10^{-43}$. This is a bound, not a replay: the resampled cells depend on the fitted scores
- Budget shares and curve bands (`np.nanpercentile` in `uplift/evaluate.py`): a resample has no share when its treat-everyone effect is exactly 0, that is $Y_T N_C = Y_C N_T$. On Hillstrom $N_T + N_C = 21{,}347$ is prime, so this needs both arms without a responder (or every row a responder), with probability below $e^{-157}$ under the same assumption. On Criteo the committed effects are 70 (visits) and 33 (conversions) standard errors from 0, the standard error taken as the interval's width over 3.92; no bound was computed there. A Qini band loses a resample only if the resample has no treated row, and a Criteo decile band only if a decile of it has no row of one arm; no bound was computed for either
- Unchanged: `p_value` still leaves out resamples without a value while others remain, and a ratio inside $Q$ or $U$ with an empty denominator is still 0 (METHODS 9)
- Each check has a test that fails without it. The replays and the enumeration are one-off scripts that call the committed modules, not committed (as D071)
- Status: Amended by D098 for SNIPS in `push-lab-ope`: resamples without a value leave its intervals empty, with a warning

## D082 Repeatability of the LightGBM fits in the off-policy checks
- Date: 2026-11-22
- The outcome models of `ope/obd.py` and `ope/simulator.py`, and through the latter those of `ope/horizon.py`, are fitted without the `deterministic` and `force_row_wise` settings that the other models carry (`learners.PARAMS`, `fine.PARAMS`). The OBD model uses 4 threads, the others 1. Measured at commit 2021935 with LightGBM 4.7.0 in a container of 4 vCPU and 15 GB RAM; no parameter and no result file changed
- Synthetic data of `tests/ope`. On 1 thread, four fits of each simulator outcome model give the same bits, also with col-wise or row-wise histograms forced, although the library's own choice between the two varied from fit to fit. On 4 threads the regression model for opens gave two different outputs in four fits with the same parameters (largest difference below $10^{-17}$), also with col-wise or row-wise histograms forced; with `deterministic` and `force_row_wise` set, four of four fits equalled the 1-thread output. The binary models, for visits and for OBD on 10,000 and 50,000 synthetic rows, gave the same bits in every fit on 1 and on 4 threads
- Registered data, after downloading KuaiRand-Pure and both OBD samples. `ope.obd` with `--post-hoc` reproduces `results/ope_obd.json` to the byte apart from the two commits. `sim.build` reproduces `results/simulator.json` apart from timings, and on its inputs `ope.simulator` reproduces all 1,062 values of `results/ope_simulator_amended.json` outside the commit and the timing. The current module cannot write the first run's file; the 96 mean estimates (bias plus truth), the interval widths, the effective sizes and the largest weights of `results/ope_simulator.json` equal the rerun's
- OBD outcome model on the registered data, eight fits on each sample (10,000 and 452,949 rows): three as committed, one on 1 thread, one each with col-wise and row-wise histograms forced on 4 threads, and `deterministic` with `force_row_wise` on 1 and on 4 threads. All eight give the same bits on each sample
- One registered log of each kind, five fits each (two as committed, col-wise forced, row-wise forced, `deterministic` with `force_row_wise`): control log 1,001 and reference log 1,001 of the simulator check, and at the reference the E1 log 5,011 and the E2 log 6,011 with its 50 refits, both with S0. Every fit of a log gives the same estimates and intervals, and the two simulator logs equal those saved by the full rerun
- Not rerun: `ope.carryover` and `ope.horizon`, about an hour each. Their models are the ones above, on 1 thread. Of their logs only the two long-horizon logs above were refitted, and whether a full rerun reproduces `results/ope_carryover.json` and `results/ope_horizon.json` number by number was not checked. D079 records that the long-horizon run started from a `results/simulator.json` that differed from the committed one only in its timings
- Reading: the 1-thread fits are repeatable, and the choice of histogram method does not reach their output. The 4-thread OBD fit gave the same bits in every fit made, on synthetic and on registered data, but LightGBM documents stable results only with `deterministic`, and the regression model shows that a 4-thread fit without it can vary. Kept as is: on the registered data the two settings did not change a bit of the OBD outcome model or of the four logs fitted with them, and setting them changes how registered outputs are produced
- A test fits the simulator's outcome models twice and compares the outputs bit for bit; run 200 times in fresh processes, it never failed

## D083 Contextual template policy: pilot on training days, pre-registered
- Date: 2026-12-05
- Policy, split, fit, comparison, decision rule and checks as in METHODS 16.1 and 16.2: P1, the argmax of a conditional logit fitted on the completed rounds of days 0 to 9, ties to PB's choice, against PB, the paper's best policy, by IPS on days 10 to 14 of the training split. The pilot passes if P1 − PB is at least +0.0005 and the lower end of its conservative 95% interval is above 0; on a pass S1 registers P1 fitted on all 15 training days before it reads a test row, on a fail the work stops and S1 does not start, and D084 records the result either way
- Why a pilot on training days: the test days were read once in D080. A pilot that fits and compares within the training split decides whether a registered test is worth running without reading a test row again, and downloads 4.03 GB against 9.35 GB
- Known-answer check of the first candidate, the argmax of the outcome model of METHODS 15 fitted on a 10% sample of days 0 to 9 (5.84 million rounds), at commit 417ed47: true gain over PB +0.00046 and +0.00039 in planted worlds 2 and 3 (planted amplitudes 0.028 and 0.025; the oracle's gains +0.00104 and +0.00110) and −0.00038 in null world 4. Two planted worlds fell short of 0.0007, so it failed; worlds 1 and 5 were stopped unfinished once that was certain, to save machine time. It ties nowhere, and picks another template than PB in 31% to 48% of rounds: its template differences carry noise that PB's scores, from ten times the rounds, do not
- Why the conditional logit replaced it, chosen on this synthetic result alone before any download: it fits the choice within a completed round, where the user's completion rate cancels, so its terms describe only how templates differ; it uses every completed round of days 0 to 9 rather than a 10% sample; and it keeps PB's penalty as a fixed offset, so it differs from PB only in how it scores templates within a language and in the context terms. Its time of day enters as six four-hour bins, a step function, while the planted interaction is a sine, so the check does not hand it the planted form
- Known-answer check of P1, at commit c4c98b8: true gain over PB +0.00090, +0.00090 and +0.00096 in planted worlds 1 to 3 (planted amplitudes 0.023, 0.028 and 0.025; the oracle's gains +0.00108, +0.00104 and +0.00110) and −0.00006 in each of null worlds 4 and 5. It picks another template than PB in 42% to 44% of rounds in the planted worlds and 14% to 15% in the null worlds, with no tie. On the 29,221,946 IPS rounds of world 1, P1 − PB is +0.00104, conservative interval +0.00044 to +0.00165 over 5 days, which covers the true gain on those rounds, +0.00090. Every fit ended with L-BFGS-B's convergence message, in 158 to 210 evaluations of the likelihood on 6.6 to 6.7 million completed rounds. It passes. The check ran 56 minutes on 3 processes at nice 19 on a loaded machine, with a peak of 3.15 GiB
- A fit whose largest gradient over the free parameters exceeds 10⁻⁴ stops the pilot without a result (METHODS 16.1), as D076 withholds a DL2 fit. In a test of 120,000 rounds the same fit ended with L-BFGS-B's convergence message on Linux and with a failed line search on Windows, at the same point (largest gradient 7.2 × 10⁻⁶ on both), so L-BFGS-B's own flag is reported, not read
- Data handling: `download --only duolingo --train-only` fetches `train-part-1` to `train-part-3` (4,030,786,568 bytes) and the readme with the sizes and MD5 checksums of `sources.py`; `prepare --only duolingo --train-only` converts them as D067, D070 and D073 describe, checks the training row count of the readme and writes a report with the training split only. The pilot stops on a test split or a time of 15 days or later, in the report or in the rows. No test archive is fetched or opened, and nothing from the data is committed: the pilot's results and the known-answer checks stay under `results/runs/duolingo_pilot/`
- Known before this registration: everything D080 records. D080's scores, outcome model and logging check used every training row, days 10 to 14 among them, and the test days once; no contextual policy was compared on any of them. No row value was read for this registration
- Random streams (D059): the synthetic worlds from purpose 12, keyed by seed and then 0 for the world, 1 for the calibration rounds, 2 for the rounds of days 0 to 9, 3 for the sample of the outcome model, 4 for the IPS rounds and 5 for the rounds of the true values, the last four per chunk of 250,000 rounds. The pilot draws nothing
- Projection: the committed code at c4c98b8 converted and ran the pilot on 8,000,000 synthetic rows in two archives of 233,732,626 bytes, on 4 worker processes at nice 19 on a loaded machine: conversion 17.1 s, first pass 23.5 s, logit fit 35.2 s on 797,735 rounds (105 evaluations of the likelihood), second pass 13.5 s, and 2.2 to 2.5 GiB resident memory in all its processes. Scaled to the training split on 3 worker processes: the conversion by compressed bytes 295 s, the passes by rows 343 s and 197 s, and the fit on about 7.35 million completed rounds (two thirds of the readme's rows, times D080's mean test reward of 0.1295 and share of sets above one of 97.1%) at 210 evaluations, the most in the synthetic worlds, 649 s. The projection is 1,500 s and the stop line 2,250 s, counting the conversion's seconds first and checked at each evaluation of the likelihood (as D074). The number of languages and of evaluations on the real data is not known; the stop line allows about 460 evaluations. The run uses 3 worker processes, so that its memory stays near 2.5 GiB
- No new dependency
- Also changed in the same commit: SPEC Section 4 (optional item 1), PIPELINE steps 1, 2 and 18, and TASKS (an unchecked optional task)

## D084 Contextual template policy pilot: the run
- Date: 2026-12-05
- Run as registered in D083 and METHODS 16, at commit 9fd59db, in WSL on a laptop (Intel Core Ultra 7 256V), on 3 worker processes at nice 19 beside another project's job, with no restart. `download --only duolingo --train-only` fetched the three training archives and the readme in about 7 minutes, each with the size and MD5 of `sources.py`; no test archive was fetched, and none is on disk
- Conversion: 87,665,839 rows, as the readme gives; `datetime` from 0 to 14.99999; 25 languages; the report holds the training split only. Days 0 to 9 hold 56,454,430 rows and days 10 to 14 hold 31,211,409
- Time: the conversion took 600.0 s and the analysis 716.3 s (first pass 159.6 s, logit fit 473.1 s, second pass 82.8 s), together 1,316 s against the projection of 1,500 s and the stop line of 2,250 s (D083). The resident memory of all its processes, sampled every 2 s, peaked at 3.22 GiB in the conversion and 3.03 GiB in the analysis
- Checks: no template's conservative interval on the training rows lies wholly outside 0.995 to 1.005, and the IPS of U equals the mean reward of days 10 to 14, 0.13030, so the results are read
- Fit: 7,828,231 completed rounds, 168 evaluations of the likelihood, L-BFGS-B's convergence message, and a largest gradient over the free parameters of 1.2 × 10⁻⁵, below the 10⁻⁴ of D083
- Result: P1 − PB by IPS is +0.00027, conservative 95% interval −0.00051 to +0.00105 over 5 days. The pilot fails: the difference is below +0.0005 and the interval contains 0. As D083 fixed before the run, the work stops here and S1 does not start
- Reported, not read: IPS of P1 0.13302 and of PB 0.13275; P1 − U +0.00272 (0.00191 to 0.00353) and PB − U +0.00245 (0.00164 to 0.00326); by SNIPS, P1 − PB +0.00031 (−0.00041 to +0.00103); P1 and PB choose different templates in 37.8% of the rounds, with no tie; the largest $\bar j_d$ is 0.0018; the forecast of S1's power is 0.10
- Reading: on these days, reading the time of day, the set size and the history length adds +0.00027 to the paper's best policy, a ninth of PB's own gain over uniform choice, and the interval does not separate it from 0. The interval reaches +0.00105, so the pilot does not exclude a gain of the size planted in D083's synthetic worlds, about +0.0009; it shows that this policy does not reach the registered threshold on these logs
- The test days remain read once (D080); the pilot read none. Results in `results/runs/duolingo_pilot/pilot.json`, not committed, Tier A within the limits of METHODS 15

## D085 Fine-ranker variants after C2, pre-registered
- Date: 2026-12-06
- Variants, normalization, comparisons, decision rule and readings as in METHODS 17. C2 and D020 stand; the two new comparisons form their own Holm family
- Why: D020 named a per-cutoff normalization of the tower score as a candidate and did not run it, and found the ranker leaning on rates learned on the recommender's impressions. The two variants test these two named causes, once each, against the two-tower score of the same run
- Why this normalization: the pairs of the user table and the catalog are the same at both cutoffs and carry no label or date, so their mean and standard deviation change only with the tower, and the closed form needs only the 32 × 32 second-moment matrices of the vectors. The drift quantiles behind D020 (`feature_drift` in `ranking.json`) show mostly a shift of location with a similar spread: on the same validation rows the median is −0.033 under the $c_1$ tower and −0.399 under the $c_2$ tower, and the 5th to 95th percentile spans 0.367 and 0.333; so location and scale suffice
- Known before this registration: everything D020 and D058 record, including C2, the single-feature GAUCs, the feature gains, the drift quantiles and the review refits without the user-level features (0.541) and without the tower score (0.544). No variant of METHODS 17 has been fitted or scored on the data, and $m_c$ and $s_c$ have not been computed on it; the code has run on synthetic fixtures only
- Data: KuaiRand-Pure as D004 and D015. No new data and no new dependency; the results file holds aggregates only
- Machine: the committed C2 comes from the container of D015; this run is on a laptop (Intel Core Ultra 7 256V, WSL), where the towers and the fine ranker fit differently (D053). The comparisons are paired within the run, and V0 − T is reported beside C2's committed values
- Random streams: none new; the seeds of METHODS 3, 5 and 6, and the user resamples of C1 and C2
- Cost: D020 measured the whole ranking evaluation at about 100 s and 3.3 GB; this run leaves out the searches and the candidate pool, the truncation study and the catalog scoring, and adds two fine-ranker fits of about 4 s each and two scorings of the evaluation rows. It runs alone on the machine
- The synthetic mode of the reproduce workflow runs `rank.variants`; `ranking_variants.json` joins its key check in the commit that adds the file
- Also changed in the same commit: TASKS (an optional task), PIPELINE step 4, D020's status

## D086 Fine-ranker variants after C2: the run
- Date: 2026-12-07
- Run as registered in D085 and METHODS 17, at commit 2602938, in WSL on a laptop (Intel Core Ultra 7 256V), on 4 threads, with the machine reserved for it and no restart. KuaiRand-Pure was downloaded first, with the size and MD5 of `sources.py`, and prepared; `data.quality` gave the sources and the KuaiRand entry, tables and errors of the committed `results/data_quality.json`
- Time: 76 s from start to exit, of which 69.7 s from loading the data to the last estimate (`timings_s`): the tower fits took 20.2 s ($c_2$) and 13.7 s ($c_1$), the fine-ranker fits 2.9 s, 3.0 s and 5.0 s (V0, V1, V2). The resident memory of its processes, summed and sampled every 2 s, peaked at 2,068,296 KiB (1.97 GiB)
- Check: T's per-user click AUC equals that of the normalized score for every evaluation user, so the results are read
- Beside the committed C2 (D020), click GAUC on the same 11,416 users: T 0.5977 against 0.5982, V0 0.5450 against 0.5450, and V0 − T −5.27 points (95% CI −5.74 to −4.87) against C2's −5.33 (−5.80 to −4.91)
- Primary results, Holm across the two at 0.05, with p below 0.002 (the resolution of the 1,000 resamples) for both:
  - C2-V1: V1 − T is −5.25 points of click GAUC (−5.71 to −4.85): worse
  - C2-V2: V2 − T is −3.32 points (−3.68 to −2.95): worse
- Reading, as METHODS 17 fixed it before the run: the normalization does not remove the reversal, and neither does the normalization together with removing the six smoothed rates. With both named causes tested, D020's lesson stands: a ranker fitted on logged impressions ranks random candidates worse than the retrieval score it refines. Both labels are those expected before the run
- Reported, not read: V1 − V0 is +0.02 points (−0.04 to +0.09) and V2 − V1 +1.93 points (+1.65 to +2.27). For T, V0, V1 and V2, the impression-weighted click GAUC is 0.598, 0.542, 0.542 and 0.562; the long-view GAUC 0.624, 0.565, 0.565 and 0.586 (9,139 users); the click NDCG@5 0.378, 0.295, 0.294 and 0.311 (11,420 users). Over the user table × catalog the tower score has mean −0.164 and SD 0.113 at $c_1$, −0.569 and 0.103 at $c_2$. The normalized score's median is 1.19 on the training rows and −0.11 on the evaluation rows; on the same validation rows it is 1.17 under the $c_1$ tower and 1.64 under the $c_2$ tower (5th to 95th percentile −0.49 to 2.64, −1.49 to 1.74, −0.60 to 2.67 and −0.10 to 3.11). Best rounds (click, long view): V0 70 and 67, V1 72 and 68, V2 198 and 188. The tower score is in neither head's top-10 gains of any variant; V2's largest gains go to the user fields `onehot_feat3` and `onehot_feat8`, then the first tag and the popularity rank
- Results in `results/ranking_variants.json`, Tier A. The evidence matrix holds C2-V1 and C2-V2, and the report build fails if either label changes
- Also changed in the same commit: TASKS (the optional task checked)

## D087 Version 0.2.0: the estimators on logs of your own
- Date: 2026-12-13
- A decision record, not a pre-registration: no comparison and no result depends on it, and `results/`, `docs/METHODS.md` and `src/push_lab/ope/estimators.py` are unchanged
- Command: `push-lab-ope` (`push_lab.ope.logs:main`, in `[project.scripts]`) reads logged rounds from a CSV file with `read_logs` and prints `estimators.evaluate` as JSON: DM, IPS, SNIPS and DR with 95% percentile intervals over 1,000 resamples of whole clusters (`--samples`, `--seed`), the inconclusive flag, the effective sample size and the largest weight. `--example` runs it on synthetic logs shipped in the package (`ope/example/logs.csv`), which `tests/ope/example_logs.py` writes together with the expected output, `tests/ope/example.json`
- CSV format: UTF-8, with or without a byte order mark; a header that names the six columns `cluster`, `reward`, `propensity`, `target_prob`, `q_logged` and `q_target` in any order, other columns ignored; one row per round, blank lines skipped. The weight is `target_prob / propensity`. A propensity must lie in (0, 1], a target probability in [0, 1], and every value must be a finite number. Clusters are numbered in the sorted order of their ids as text. A missing column, a row with the wrong number of fields, an empty cluster id or a value that breaks these rules stops the command with a message that names the line or the column, and exit status 1
- Public interface of 0.2.0: `push_lab.ope.estimators` (`Logged`, `point`, `evaluate`, `bootstrap`, `summarize`, `effective_size` and `ESTIMATORS`) and `push_lab.ope.logs` (`read_logs` and `main`). Every other module serves the lab's own studies and can change in any version
- Install: `uvx --python 3.14 --from "git+https://github.com/sHyanorn/push-lab@v0.2.0" push-lab-ope`, which needs uv and Git. uv builds the package from the tagged source and reads `[tool.uv.sources]` there, so torch comes from the CPU index as in D017: 37 packages, about 1.6 GB on disk on Linux. push-lab is not published on PyPI, since a published package names its dependencies but not the index they come from, and installing it would pull the PyPI build of torch with its CUDA libraries on Linux
- CI: the `example` job installs the pushed commit from its git URL on Linux and Windows, runs `push-lab-ope --example` and compares the output with `tests/ope/example.json` to within 1e-12
- Release: `.github/workflows/release.yml` runs when a `v*` tag is pushed. It checks that the tag matches the version in `pyproject.toml`, that the tagged commit is on main and that every SHA-256 in the pre-registration table of `docs/releases/<tag>.md` matches the history, and only then creates the GitHub release with that file as its notes
- Also changed in the same commit: TASKS (an optional task checked)

## D088 Off-policy intervals need two clusters
- Date: 2026-12-16
- `push-lab-ope` given two rounds of one user, with rewards 0 and 1, printed four intervals of [0.5, 0.5] and `inconclusive` false, because every cluster resample drew that one user and the flag compares the estimators only with each other. `estimators.bootstrap` now stops with an error that gives the number of clusters when there are fewer than two, so `evaluate` and the command give no intervals for such logs. The output of `summarize`, and so of `evaluate` and the command, gains `clusters`, the number of distinct cluster ids the intervals resample; `tests/ope/example.json` was rewritten with it. No committed result changes: the simulator intervals resample 5,000 users and the OBD intervals 9,664 and 147,487 impressions or 1,008 ten-minute blocks, and rerunning the OBD checks would add `clusters` to `results/ope_obd.json` and `results/ope_obd_blocks.json`
- Released as 0.2.1

## D089 Off-policy difference from the current policy, and a warning under 50 clusters
- Date: 2026-12-18
- `push-lab-ope` estimated one policy at a time, so a team asking whether a target beats the policy it runs could only set two intervals side by side: for two policies that choose the same template for 70% of 4,000 simulated users, the SNIPS intervals [0.1844, 0.2207] and [0.1693, 0.2040] overlap, while the difference over the same user resamples, [+0.0007, +0.0304], excludes 0. The CSV file now takes two optional columns for the current policy, `current_prob` and `q_current`, in the form of `target_prob` and `q_target` (`Logged.current_weight` and `Logged.q_current` in Python); with them `evaluate` and the command add to each estimator the current policy's value and the difference target minus current with a 95% percentile interval over the same cluster resamples. In 1,000 simulated runs with 500 users and a known difference, that interval covered it in 94.7% of runs for IPS, SNIPS and DR (`tests/ope/test_estimators.py`). Logs with fewer than 50 clusters now get a one-line `warning` that gives their number, in the JSON and on stderr, because in 300 simulated runs per size (ten templates logged uniformly, five rounds per user, a normal user effect, a constant outcome model) the 95% intervals of one policy covered its value in 93% to 95% of runs with 50 to 1,000 users, 89% to 94% with 30 or 40 users and 84% with 20 users, where 17% of runs gave no intervals. With a current policy, fewer than 50 clusters in which the two policies' weights differ in at least one round add a warning that gives that count, both warnings appearing when both apply: in the simulation of the difference test, where the policies differ for 30% of users, the difference interval covered the true difference in 0.75 to 0.92 of runs with 50 users (about 15 such clusters), 0.89 to 0.93 with 100 users and 0.937 to 0.955 with 200 and 500 users, over IPS, SNIPS and DR with three and ten templates, 1,000 runs and 1,000 resamples per point. Output without the new columns and with 50 clusters or more is unchanged, so `tests/ope/example.json` and every committed result stay as they are
- Released as 0.3.0

## D090 The estimators as a package of their own
- Date: 2026-12-18
- A team could not install `push-lab-ope` into the environment it already runs: the command came with the whole lab, which needs Python 3.14 and nine dependencies pinned exactly, torch among them, about 1.6 GB on Linux, although the estimators use only NumPy. The estimators, the command and their tests now form the package `push-lab-ope` in `ope/`, with the Python import name `push_lab_ope`, which needs Python 3.10 or later and `numpy>=1.21.2`; it installs from a git tag with `#subdirectory=ope` (USAGE.md), and the lab's package depends on it through a path source, so the code exists once. NumPy 1.21.2 is the first release with wheels for Python 3.10, and the package's tests and the example pass on it unchanged. The CI job `ope`, which replaces `example`, installs the package alone from the pushed commit on Python 3.10 with the lowest NumPy allowed and on Python 3.14 with the highest, on Linux and Windows for the latter; it fails if the environment exceeds 100 MB (53 MB with NumPy 2.5.5 on Linux), compares the example output with `ope/tests/example.json` to within 1e-12 and runs the tests against the installed package, the release check requires the tag to match the versions in both `pyproject.toml` files, and `runtime.code_commit`, which records the commit of a run, also refuses uncommitted changes in `ope/src` and `ope/pyproject.toml`. The code of the estimators is unchanged apart from `from __future__ import annotations`, without which `Logged.current` fails to import before Python 3.14, so no committed result and no registration changes
- Released as 0.3.0

## D091 Large logs summed per cluster as they are read
- Date: 2026-12-19
- `push-lab-ope` held every round of a log in memory although the estimates and the cluster bootstrap use only five sums per cluster, so a file of 10 million rounds of 1 million users took a peak of 5.5 GB. `read_logs` now reads 100,000 rounds at a time and adds them to sums per cluster, entering each cluster's running sum before its new rounds so that the sums equal those of one pass to the last bit, and returns the new `estimators.Clusters`, which `evaluate` takes as it takes a `Logged`; `Logged.clusters()` gives the same sums for rounds held in memory. On that file the peak falls to 0.8 GB, most of it for the resamples, the processor time stays at about 150 seconds and the output is the same byte for byte, as it is for 1 million rounds of 100,000 users (0.57 to 0.40 GB). Only the sum of the weights and the sum of their squares, which give `effective_size`, are added 100,000 rounds at a time, so on longer files `effective_size` can differ from one pass in the last bits, within a relative 1e-12; `ope/tests/example.json` and every committed result are unchanged, and the lab's own code, which passes `Logged`, gives the same numbers as before
- Released as 0.3.0

## D092 push-lab-ope on PyPI
- Date: 2026-12-19
- A team had to install `push-lab-ope` from a git URL, which needs Git and gives pip no released versions to choose from or pin. A version tag now also builds the sdist and wheel of `ope/` with uv 0.13.7, checks them with `twine check --strict` and attaches them to the GitHub release, and the job `pypi` of `release.yml` uploads the same files to PyPI through Trusted Publishing, in the environment `pypi` with the `id-token: write` permission only, so the repository holds no PyPI token. `pip install push-lab-ope` is now the install in USAGE.md and the README, and the git URL stays for the code on main. The lab itself, push-lab, stays off PyPI for the reason in D087
- Released as 0.3.0

## D093 The GitHub release after the PyPI upload
- Date: 2026-12-19
- `release.yml` created the GitHub release, whose notes say the package is on PyPI, before the job `pypi` uploaded it, so a failed upload left a release that stated a false install, and the files were uploaded without having been installed once. The job `build` now checks the tag and the notes as before, builds the sdist and wheel once, installs the wheel alone into a new environment and compares `push-lab-ope --example` from it with `ope/tests/example.json` to within 1e-12; the job `pypi` uploads those files, and the job `release` creates the GitHub release with the same files only after the upload succeeds. A tag whose upload fails now gets no release
- Amended 2026-12-19: the package's tests had never run against the files uploaded to PyPI, and the sdist had never been installed. The job `build` now also runs the tests in `ope/tests` with pytest 9.2.0 against the installed wheel, and installs the sdist alone into a new environment and compares `push-lab-ope --example` from it with `ope/tests/example.json` to within 1e-12. The job `pypi` needs `build`, so a failure in either step stops the upload and the release
- Released as 0.3.0

## D094 A warning when the effective sample size is below 50
- Date: 2026-12-19
- One round logged with a propensity of 1e-9 among 61 rounds of 61 users made IPS 16,393,443 with an effective sample size of 1.0, and `push-lab-ope` printed it without a warning, since the cluster warnings of D089 count clusters, not how the weight spreads over them. `evaluate` and `summarize` now add a `warning` that gives the effective sample size when it is below 50, in the JSON and on stderr, in the same line as the cluster warnings when those apply. The example, with an effective size of 305, prints no warning and `ope/tests/example.json` is unchanged; the smallest effective size in a committed result is 2,476, so no committed result would change
- Amended 2026-12-19: with the current policy's columns, the effective sample size and the largest weight were computed for the target only, so one propensity of 1e-9 on a round the current policy chose made its IPS 1,000,000 and the difference -999,999.9 with no warning. `evaluate` and `summarize` now also give `current_effective_size` and `current_max_weight`, the effective sample size and the largest of the current policy's weights `current_prob / propensity`, and add the same warning when that effective size is below 50. The lab never passes a current policy and the example has none, so `ope/tests/example.json` and every committed result are unchanged
- Released as 0.3.0

## D095 One draw of resamples for both policies
- Date: 2026-12-19
- With the current policy's columns, `evaluate` drew the resample counts of every cluster twice, once for each policy, with the same seed and so the same counts, and drawing them takes most of the time of the bootstrap. It now draws them once and multiplies the same counts by the sums of each policy. On 1,000,000 clusters with a current policy, `evaluate` with 1,000 resamples takes 22 to 25 seconds of processor time on one thread, down from 40 to 42, and the output is the same byte for byte, as it is for the example with two current-policy columns added and for every test; `bootstrap` of one policy is unchanged
- Released as 0.3.0

## D096 The outcome model's columns are optional
- Date: 2026-12-19
- `push-lab-ope` required `q_logged` and `q_target`, so a team without an outcome model could not run it, and the example with both columns set to 0 gave a DM of 0, a DR equal to IPS and `inconclusive` true. The two columns are now optional together, and `estimators.Logged` takes `None` for both. Without them the output gives IPS and SNIPS alone, with the values and intervals they have with the model, and `inconclusive` compares those two; a current policy is then described by `current_prob` alone, and `q_current` is required exactly when the model's columns are given. The terms of DM and DR are NaN without a model, so `point` leaves them out and `bootstrap` gives NaN in their columns. With the model's columns the output is the same byte for byte, so `ope/tests/example.json` and every committed result are unchanged
- Released as 0.3.0

## D097 Malformed arrays, too few resamples and repeated columns are refused
- Date: 2026-12-19
- `estimators.Logged` took arrays with more than one dimension or another length than `reward`, values that are not finite numbers and weights below 0: a NaN reward stopped the bootstrap with a message about SNIPS, and a negative weight was used as it was. The command took `--samples 1`, which on the example gave IPS the interval [0.297, 0.297] around a point estimate of 0.288, and a header that names a column it reads twice, of which it read the first. `Logged` now stops with an error that names the field and the first bad value unless every array given has one dimension and the length of `reward`, every array but `cluster` holds finite numbers and the weights are 0 or more. The command stops with an error for `--samples` below 100, since the 2.5% and 97.5% percentiles of fewer resamples rest on a few resamples each, and for a header that names a column it reads more than once. No committed result changes: a value in the lab's inputs that is not finite would have made a point estimate NaN, and no committed result holds a NaN or an infinite value; the lab's weights are ratios of probabilities, so 0 or more; and the lab calls the estimators from Python, where `--samples` does not apply. The lab's tests pass, and its fixture runs give the same output as before
- Amended 2026-12-20: a propensity so small that the square of a weight is not a finite number passed the checks of the command. With a target probability of 1, a propensity of 1e-200 stopped it with a Python traceback from the effective sample size, and one of 1e-320, whose weight is infinite, with an error that named neither the line nor the column. The command now stops with an error that names the line and `propensity`, exit status 1, before the weight of that round is computed. The lab passes its rounds to the estimators from Python and never through the command, so no committed result changes
- Amended 2026-12-20: from Python, `evaluate` gave intervals from any number of resamples, while the command refused fewer than 100. `Logged` read a pandas Series by label, so for a weight of -1.0 at position 3 the error gave the 2.0 labelled 3, and a reward and a weight whose labels ran in opposite orders were multiplied label by label, which gave an IPS of 0.285 in place of 0.408; a list stopped it with "'<' not supported", and `--seed -1` stopped the command with "expected non-negative integer". `evaluate` now stops with an error that names `samples` below 100, `Logged` reads every array by position and stops with an error that asks for a NumPy array when given a list, and `--seed` below 0 stops the command, and `seed` below 0 `evaluate`, with an error that names it. The lab passes NumPy arrays, which `Logged` keeps as they are, and calls `evaluate` with 1,000 resamples, so no committed result changes
- Released as 0.3.0

## D098 SNIPS without an interval when resamples lack it
- Date: 2026-12-19
- With few clusters whose rounds have a weight above 0, some resamples hold none of them and SNIPS has no value there, and since D081 `push-lab-ope` then stopped with an error and gave no estimate at all: with 20 templates logged uniformly, 30 users with five rounds each and a target that picks one template per user, 168 of 400 simulated logs stopped. `evaluate` and `summarize` now give SNIPS its value with `ci_low` and `ci_high` empty (`null` in the JSON), in its difference too, whenever a resample of either policy leaves it without a value, and add a warning that gives the number of such resamples; the other estimators keep their intervals, and `inconclusive` compares those. A target or current policy whose weights are all 0, which stopped with the same error counting every resample, now stops with an error that says the policy never chooses a logged action. All 400 simulated logs now give estimates, 168 of them with an empty SNIPS interval and the warning; `ope/tests/example.json` and every committed result are unchanged, since no committed run has a resample without SNIPS (D081)
- Released as 0.3.0

## D099 A verdict on the target against the current policy
- Date: 2026-12-19
- To learn from `push-lab-ope` whether the target beats the current policy, a reader had to apply a rule of 169 words in USAGE.md by hand: read the difference intervals of IPS and, with the outcome model, DR, and only when `inconclusive` is false and the output has no warning. With the current policy's columns, `evaluate`, `summarize` and the command now give the rule's answer first in the output as `verdict`: `unreadable` when the estimate is inconclusive or carries a warning, else `target_better` when every difference interval read lies above 0, `target_worse` when every one lies below 0 and `cannot_tell` otherwise. USAGE.md keeps the rule as the definition of the field. Every other field is the same byte for byte, on the example as it is and with two current-policy columns added, and output without the current policy's columns has no `verdict`, so `ope/tests/example.json` and every committed result are unchanged
- Released as 0.3.0

## D100 The mean weight of each policy, with its interval and no warning
- Date: 2026-12-20
- Logs with wrong propensities gave no hint of them. In 200 simulated logs of the example's world with 2,000 users, whose logging policy drew no notification, A and B with probabilities 0.4, 0.3 and 0.3 while the file gave 1/3 for each, compared with a current policy that sends no notification, `verdict` was `unreadable` in 170, only because the estimate was inconclusive, and `cannot_tell` in 30, with no warning in any; with the right propensities all 200 gave `target_better`. The target's weights had a mean of 0.900. `evaluate`, `summarize` and the command now give each policy's mean weight, the sum of its weights over the number of rounds, as `mean_weight` and, with the current policy's columns, `current_mean_weight`, with a percentile interval over the same cluster resamples as the estimates, and `bootstrap` gives each resample's mean weight in a last column. When the propensities are right and the logging policy gives every action the policy chooses a probability above 0, the mean weight's expectation is 1, so at a level chosen by the rule below, an interval that excludes 1 would have added a warning that names the policy, its mean weight and the interval, and the warning would have made `verdict` `unreadable` (D099)
- The level, fixed and committed before any run: the interval's level is the smallest of 95%, 99% and 99.9% at which at most 10 of 1,000 runs on correctly specified logs carry the warning for either policy, in each of two setups, and the output's interval has the same level, so the warning appears exactly when it excludes 1. If no level meets this in both setups, the output gives the mean weights without the warning. Setup A is the example's world: 200 users with 5 rounds, no notification, A and B logged with probability 1/3 each, each user active with probability 0.5, a target that sends B to active users and A to the others, and a current policy that sends A to everyone. Setup B is the sparse world of D098: 20 templates logged with probability 1/20 each, 30 users with 5 rounds, a target that sends each user one template drawn for that user, and a current policy that sends template 0 to everyone. Run r of setup s draws its logs with `numpy.random.default_rng([20261220, s, r])` and its 1,000 resamples with seed r. Once the level is chosen, the probe above runs again, 200 runs with 500 resamples each, and this entry gives the number of runs without the warning. The runs: `python ope/tests/mean_weight_rates.py rates` and `probe`
- Added 2026-12-20, after the runs: the runs in which the interval of either policy excluded 1 were, at 95%, 99% and 99.9%, 101, 20 and 8 of 1,000 in setup A and 128, 54 and 22 of 1,000 in setup B. No level kept setup B to 10 runs, so by the rule above no level is chosen: the output gives `mean_weight` and `current_mean_weight` with 95% intervals, as the estimates, and no warning, and `verdict` and every other field stay as they were. In the probe the interval excluded 1 for at least one policy in all 200 runs at each of the three levels, so the mean weights show the wrong propensities to a reader who compares them with 1. `ope/tests/example.json` gains the two fields and keeps every other field byte for byte; its target's interval, 0.834 to 0.999, excludes 1 with right propensities. No committed result changes: rerunning the OBD checks would add `mean_weight` to `results/ope_obd.json` and `results/ope_obd_blocks.json`, and the simulator checks keep only the effective size and the largest weight of each log
- Released as 0.3.0

## D101 Coverage with few clusters and a strong user effect
- Date: 2026-12-20
- In 400 simulated logs of the example's world with 60 users of 3 rounds each and a user effect of standard deviation 1.5 on the logit of the visit rate, the 95% interval of IPS covered the target's true value in 92.0% of them, and 386 of the 400 outputs for the target alone carried no warning, while USAGE.md cites D089 for coverage of 93% to 95% with 50 to 1,000 users. Before any run of the setups below, this entry fixes how `FEW_CLUSTERS`, the number of clusters below which the output warns that the intervals can be too narrow, is checked and changed
- Setups, fixed and committed before any run: A, B and C have 60, 100 and 150 users with 3 rounds each in the world of `ope/tests/example_logs.py`. Each user is active with probability 0.5 and has an effect drawn from a normal distribution with standard deviation 1.5, added to the logit of the visit rate `VISIT[active, action]`; the logging policy picks no notification, A or B with probability 1/3 each; the target sends B to active users and A to the others, and the current policy sends A to everyone; q is the example's outcome model, fitted on the other fold of users. The true values average the visit rate over the user effect by Gauss-Hermite quadrature with 80 points. Each setup has 1,000 data sets, and data set r of setup s, both counted from 0, draws its logs with `numpy.random.default_rng([101, s, r])` and its 1,000 resamples with seed r. Each data set is evaluated for the target alone and with the current policy, with `FEW_CLUSTERS` set to 50, 75, 100 and 150 in turn; only the warnings depend on it
- Measured: the coverage of the target's true value by the 95% intervals of IPS, SNIPS and DR, over the data sets whose output for the target alone carries no warning, and of the true difference by the difference intervals of IPS and DR, over the data sets whose output with the current policy carries no warning. A value of `FEW_CLUSTERS` meets the criterion when each of these coverages is at least 0.93 in every setup where at least 100 data sets count for it. The rule, in order: if 50 meets it, `FEW_CLUSTERS` stays and only the sentence of USAGE.md's `warning` field that cites D089 changes, to give these coverages; else `FEW_CLUSTERS` becomes the smallest of 75, 100 and 150 that meets it; if none does, it stays at 50 and that sentence gives the coverage measured with 60, 100 and 150 users. No other interval method is tried. Reported and not read by the rule: the coverages over all data sets, and the target's over the data sets whose output with the current policy carries no warning. The runs: `python ope/tests/few_clusters_coverage.py`
- Result, 2026-12-20, run at commit 41c5681 in 67 seconds: with `FEW_CLUSTERS` at 50, the output for the target alone carried no warning in 942, 1,000 and 1,000 of the 1,000 data sets of A, B and C. Among those, the intervals of IPS, SNIPS and DR covered the target's true value of 0.3492 in 95.1%, 93.6% and 93.2% with 60 users, 95.7%, 95.6% and 95.8% with 100 and 94.4%, 94.2% and 93.7% with 150. The output with the current policy carried no warning in 0, 366 and 1,000 data sets, and among those the difference intervals of IPS and DR covered the true difference of 0.0213 in 95.9% and 96.2% with 100 users and 94.4% and 95.5% with 150. So 50 meets the criterion: `FEW_CLUSTERS` stays at 50, and USAGE.md's `warning` field gives these coverages after those of D089. At 75 the difference interval of IPS covered 92.9% of the 352 data sets of C without a warning, so 75 would not have met it; 100 and 150 would. Reported and not read: over all 1,000 data sets of each setup, warnings included, the target's intervals of IPS and DR covered 92.9% to 95.8%, the lowest DR with 60 users, and the difference intervals 91.1% to 95.5%, the lowest IPS with 60 users; over the data sets whose output with the current policy carried no warning, the target's intervals covered 95.1% to 96.4% with 100 users and 93.7% to 94.4% with 150
- Released as 0.3.0

## D102 Joint difference intervals for several targets
- Date: 2026-12-21
- A team with several candidate policies can run `push-lab-ope` once per target and get K 95% difference intervals, which all cover their true differences less often than 95%: for ten normal differences that correlate at 0.5, as differences from one current policy do when the targets are drawn independently, in 71% of cases. Before any run, this entry fixes the joint interval of METHODS 14.1, which widens the difference interval of every target by one factor so that the intervals hold together, and the check of its coverage that decides whether it is released
- World, fixed before any run, as `_paired` in `ope/tests/test_estimators.py` at commit 1188e92: each user has 5 rounds and draws, independently of the other users, whether it is helped, with probability 0.3, and an effect from a normal distribution with mean 0 and standard deviation 1. In each round the logging policy picks template 0, 1 or 2 with probability 1/3, and the round gives a visit with probability expit(−2 + 0.3·[template 0] + 0.6·[template 1]·helped + effect). The outcome model predicts 0.15 for every round and template, so `q_logged`, every `q_target` and `q_current` are 0.15 and DR uses that constant; the difference of DM is then 0 in every resample. The current policy sends template 0 to everyone. A policy's weight in a round is 3 when the logged template is the one it sends that user, else 0
- Designs: in design I, d = 0, each target sends each user template 1 or 2 with probability 1/2, independently across users and targets. In design S, d = 1, a shared rule sends template 1 to helped users and template 2 to the others, and each target sends a user the other of the two with probability 0.1, independently across users and targets, so two targets share 82% of their choices. K is 2, 5 or 10 and the number of users 60, 200 or 1,000, which gives 18 cells of 2,000 data sets each. Data set r of the cell (d, K, users), r from 0 to 1,999, draws its logs with `numpy.random.default_rng([102, d, K, users, r])`, in the order of the committed script, and is evaluated by one call of `evaluate` on the mapping of all K targets with 1,000 resamples and seed r, so the same cluster resamples serve every target and both estimators. The run uses the package's own code; the figures reported below that need the resamples draw them with the package's `_resample` and the same seed, which gives the same resamples
- True values: with $r_t(h) = \int \mathrm{expit}(-2 + 0.3 [t = 0] + 0.6 [t = 1]\, h + e)\, \phi(e)\, de$ by Gauss-Hermite quadrature with 80 points, a policy's value per round is the mean of $r$ over whether the user is helped and the template the policy draws for the user. The current policy's is $r_0 = 0.193112$, whether helped or not; with $r_1(1) = 0.236619$ and $r_2 = r_1(0) = 0.155463$, a target of design I has $0.3 (r_1(1) + r_2) / 2 + 0.7 r_2 = 0.167636$, a difference of −0.025476, and one of design S $0.3 (0.9 r_1(1) + 0.1 r_2) + 0.7 r_2 = 0.177375$, a difference of −0.015738. Users and their assignments are independent of each other, so these are the values the cluster bootstrap estimates
- Measured: per cell, for IPS and for DR, the family-wise coverage, the share of the 2,000 data sets in which the joint intervals of all K targets contain the true difference, 36 coverages in all. Every data set counts, also one whose output carries a warning; a data set in which `evaluate` raises an error, or in which an end of a joint interval of that estimator is not a finite number, counts as not covered. Warnings should be close to absent: with 60 users the warning on clusters with different weights needs at least 11 users without a round in which the weights differ, each with probability 1/243, which has a probability of 1.6e-15, and each policy's effective sample size, the number of rounds whose logged template it sends, is about 100 and falls below 50 with probability 2.7e-11
- Criterion: met if and only if each of the 36 coverages is at least 0.93, counted exactly: at least 1,860 of the 2,000 data sets covered, without rounding, for IPS and for DR. With 2,000 data sets the standard error of a coverage of 0.95 is 0.0049; a method whose true coverage is 0.95 falls below 1,860 in one coverage with probability 4.1e-5 and in any of the 36 with probability 1.5e-3, and one whose true coverage is 0.94 in every cell fails one coverage with probability 0.029 and some of the 36 with probability 0.65
- Rule: if the criterion is met, the joint intervals are released as the entry of the feature describes, and coverages above 0.97 do not block: they are reported, and USAGE.md names those cells as wider than needed. If any coverage is below 1,860 of 2,000, the feature is not released at all, for no estimator, number of targets, design or number of users, no other method is tried, and the cells are reported
- Reported, not read: per cell, the data sets whose output carries a warning, those in which `evaluate` raised an error or an end of a joint interval was not a finite number, and the coverages over the data sets without a warning; the family-wise coverage of SNIPS, of today's single difference intervals and of Bonferroni's percentile intervals at 2.5/K% and 100 − 2.5/K%, with the mean width of Bonferroni's interval over that of the joint interval; the mean `joint_factor`; and the data sets in which a side of a single difference interval of IPS or DR has zero width
- Known before this entry: the closed-form coverages of equicorrelated normal differences, 0.71 above and, for Bonferroni, 0.977 and 0.984 with 5 and 10 targets at a correlation of 0.9, and timings of an emulation of the bootstrap on random logs, which computed no coverage. No joint interval has been computed on these setups
- The runs: `python ope/tests/joint_coverage.py`, committed before its first run and not changed after it; it writes `ope/tests/joint_coverage.json`, which records the commit it ran at. About 15 minutes on one core of this 4-core machine
