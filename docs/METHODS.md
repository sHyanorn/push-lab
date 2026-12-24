# Methods

Each method lists the problem it solves, the formula, the source, where it lives in the code and how it is tested. Implementations must match this document; any deviation goes into `DECISIONS.md` first. Primary metrics and comparisons are fixed here before results are computed.

## Conventions

- KuaiRand rows are `tab == 1` only (D004). A *click* is `is_click == 1`; a *long view* is `long_view == 1`.
- Dates are the KuaiRand `date` field. Standard logs used for fitting run from 2022-04-09 to 04-21; random exposures from 04-22 to 05-08.
- Every random process takes an explicit seed; the default is 0.
- Confidence intervals: 1,000 bootstrap resamples of evaluation users with replacement, 95% percentile intervals (D012). A comparison is a paired bootstrap of the difference on the same resampled users; its two-sided p-value is twice the smaller of the shares of resampled differences at or below zero and at or above zero, capped at 1. Holm's step-down procedure is applied at family-wise level 0.05.
- Tier A means the number is measured on randomly exposed items (SPEC Section 5).

---

## 1. Splits and cutoffs

**Problem.** Rankers are fitted on logs produced by the production recommender and must be evaluated on data that this recommender did not choose, without any feature seeing the future.

**Cutoff rule.** Everything that produces a feature for decisions at cutoff $c$ (two-tower model, popularity, trending, user and item statistics) is fitted on standard logs with $\text{date} < c$. Two cutoffs are used:

| Cutoff | Fitted on | Used for |
|---|---|---|
| $c_1$ = 04-15 | standard logs 04-09 to 04-14 | features of the fine ranker's training rows |
| $c_2$ = 04-22 | standard logs 04-09 to 04-21 | retrieval, coarse and fine ranking at evaluation |

The window expands rather than slides: activity in the Pure logs is concentrated on 04-10 to 04-12, so a fixed 7-day window would give the two cutoffs very different amounts of data. Count features are divided by the number of days in the window so that they are on the same scale at both cutoffs. This does not remove all drift: the fine ranker learns from features built on a 6-day window ($c_1$) and is applied to features built on a 13-day window ($c_2$), so smoothed rates are based on more impressions at $c_2$ and are spread further from the window-wide mean. The evaluation reports the 5th, 25th, 50th, 75th and 95th percentiles of the main features (user and item impressions per day, user and item smoothed click rates, two-tower score) at both cutoffs as a diagnostic, without a test.

**Fine-ranker labels.** Standard-log impressions from 04-15 to 04-19 train the fine ranker; 04-20 and 04-21 are its validation set for early stopping. Their features come from cutoff $c_1$.

**Random exposures.** The users in the random-exposure log are sorted by id and permuted with `numpy.random.default_rng(0)`; the first half is the *evaluation half*, the rest the *simulator half* (used from M4 on). No model is fitted on either half. Duplicate (user, video) pairs within the random log are kept as separate impressions for AUC and NDCG and counted once for recall.

**Excluded data.** `video_features_statistic` is not used: per the KuaiRand README its fields are daily averages over one month, a window that overlaps the evaluation period.

**Undated user attributes.** The user table (`user_active_degree`, `is_lowactive_period`, `is_live_streamer`, `is_video_author`, follow, fan and friend counts, `register_days`, `register_days_range`, `onehot_feat*`) is a single snapshot with no date. It is constant within a user, but both models let it interact with item features (tree splits in the fine ranker, the inner product of the two towers), so it can change the order of items within a user and with it per-user AUC and NDCG as well as Recall@K. It is used as released, and this is a limitation of every ranking result. Refitting the fine ranker without these fields raises its fused GAUC (click) on the evaluation half, so in the fine ranker they do not inflate the reported number (D058).

**Code.** `data/splits.py`. **Tests.** No feature table built at cutoff $c$ contains a row with $\text{date} \ge c$; the two halves are disjoint, cover all random-exposure users and are identical across runs.

---

## 2. Non-personal sources

- *Popularity*: items ranked by clicks in the window before the cutoff.
- *Trending*: items ranked by clicks in the last 3 days before the cutoff; ties broken by all-window clicks, then item id.

Both serve as recall baselines; trending is also a candidate source (Section 4).

**Code.** `recall/popularity.py`.

---

## 3. Two-tower model

**Problem.** Score every user against every item cheaply enough to retrieve a personal candidate set from the whole catalog.

**Model.** A user tower $f$ and an item tower $g$ map features to 32-dimensional vectors, each followed by L2 normalization; the score is the inner product $s(u, i) = f(x_u)^\top g(x_i)$.

- User inputs: user id, `user_active_degree`, `is_lowactive_period`, `is_live_streamer`, `is_video_author`, `register_days_range`, `onehot_feat0` to `onehot_feat17`; each an embedding, concatenated, then a two-layer MLP (64 units, ReLU).
- Item inputs: video id, author id, first tag, `upload_type`, `video_type`, duration bucket (deciles of `video_duration`); same structure.
- Ids not seen in the training window share one out-of-vocabulary embedding, so cold items are scored from their side features.

**Loss: in-batch softmax with log-Q correction** (Yi et al., 2019). Training examples are clicked (user, item) pairs from the window. For a batch of $B$ pairs $(u_b, i_b)$ and temperature $\tau$:

$$
\tilde s_{bj} = \frac{s(u_b, i_j)}{\tau} - \log q_{i_j}, \qquad
\mathcal L = -\frac{1}{B} \sum_{b=1}^{B} \left[ \tilde s_{bb} - \log \sum_{j=1}^{B} m_{bj}\, e^{\tilde s_{bj}} \right]
$$

- $q_i = n_i / \sum_k n_k$, with $n_i$ the number of clicks on item $i$ in the window: the probability that item $i$ is the positive of a uniformly drawn training pair, hence the rate at which it appears as an in-batch negative. It is computed exactly from the window rather than estimated by streaming.
- Without the correction, popular items are over-penalized as negatives because they appear in many batches.
- $m_{bj} = 0$ when $j \ne b$ and $i_j = i_b$ (another row in the batch has the same item, which is not a negative); otherwise 1.
- The correction applies in training only; retrieval ranks by $s(u, i)$.

**Fixed hyperparameters** (no tuning, to keep the comparisons pre-registered): $\tau = 0.05$, Adam with learning rate $10^{-3}$, batch 1,024, 5 epochs, seed 0, 4 threads.

**Index.** Item vectors go into a faiss HNSW index with inner-product metric (`M = 32`, `efConstruction = 200`, `efSearch = 1024`; raised from 128, see D018). Exact search (`IndexFlatIP`) is the reference.

**Reference.** Yi, X., Yang, J., Hong, L., Cheng, D. Z., Heldt, L., Kumthekar, A., Zhao, Z., Wei, L., Chi, E. (2019). Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations. *RecSys 2019*. https://doi.org/10.1145/3298689.3346996

**Code.** `recall/two_tower.py`, `recall/index.py`. **Tests.**

- The loss equals a hand-computed value on a 3 × 3 example.
- With all $q_i$ equal, the loss equals plain in-batch softmax.
- A duplicated item in a batch is masked.
- HNSW overlap with exact search at $K = 200$ is at least 0.99 on synthetic unit vectors; the figure for the real evaluation users is reported in `results/ranking.json`.

Every reported retrieval number uses exact search; HNSW is the scalable path and is checked against it (D018).

---

## 4. Candidate pool and cascade

**Pool.** For each user, the union of the top 500 items by two-tower score and the top 100 trending items, deduplicated. Items the user already interacted with are *not* removed, so evaluation positives are not dropped by construction.

**Coarse ranking.** The two-tower score orders the pool and keeps the top $N$.

**Fine ranking.** The fine ranker (Section 5) scores the $N$ survivors; the top-1 is the item to push.

**Truncation study.** $N \in \{50, 100, 200, 500\}$ and *pool* (no truncation), against a *catalog* reference where the fine ranker scores all 7,583 items. Per evaluation user:

- *Survival* (Tier A): the share of the user's clicked random-exposure items that are in the cascade's top-$N$ set. This is the only truncation measure tied to real outcomes.
- *Top-1 agreement* (model-internal): whether the cascade's top-1 equals the catalog reference's top-1.
- *Score regret* (model-internal): the catalog top-1's fused score minus the cascade top-1's fused score.
- *Latency*: wall time of fine scoring per user (D056).

Model-internal measures say how much truncation changes the model's choice, not whether the change matters to users, and are labeled so in the report.

**Code.** `rank/cascade.py` (D056). **Tests.** With $N$ equal to the catalog size, the cascade returns the catalog reference's top-1; survival is monotone non-decreasing in $N$.

---

## 5. Fine ranker

**Model.** Two LightGBM binary classifiers, one for clicks and one for long views, on the same features. The fused score is

$$
r(u, i) = w\, \hat p_{\text{click}}(u, i) + (1 - w)\, \hat p_{\text{long}}(u, i), \qquad w = 0.5 .
$$

$w = 0.5$ is fixed in advance; $w \in \{0, 0.25, 0.5, 0.75, 1\}$ is reported as a secondary sensitivity table.

**Features**, all computed from the window before the cutoff:

- *User*: the categorical fields of Section 3, log of 1 + follow, fan and friend counts, `register_days`, impressions per day, smoothed click and long-view rates (D056).
- *Item*: `video_duration`, `upload_type`, `video_type`, first tag, days since upload at the cutoff, impressions per day, smoothed click and long-view rates.
- *User × item*: the user's smoothed click rate on the item's author and on its first tag, the two-tower score at the same cutoff, the item's popularity rank.
- Smoothed rate: $(k + \alpha \mu) / (n + \alpha)$ with $k$ successes in $n$ impressions, $\mu$ the window-wide rate and $\alpha = 20$.
- Not used: raw author id (high cardinality; the affinity features carry it) and `video_features_statistic` (Section 1).

**Fixed hyperparameters:** `num_leaves` 63, learning rate 0.05, `min_data_in_leaf` 100, feature and bagging fractions 0.8, at most 2,000 rounds with early stopping after 50 rounds without improvement in validation log loss, seed 0, 4 threads.

**Training bias.** The fine ranker trains on impressions the production recommender chose, with unknown propensities, so no correction is applied in training. Evaluation on random exposures is what keeps the reported numbers unbiased.

**Code.** `rank/features.py`, `rank/fine.py`. **Tests.**

- Features at cutoff $c$ do not change when rows with $\text{date} \ge c$ are added.
- The smoothed rate equals $\mu$ when $n = 0$.
- Training is deterministic for a fixed seed.

---

## 6. Ranking metrics

All are computed on the evaluation half of the random exposures and are Tier A.

- **Recall@K.** $P_u$ is the set of distinct items user $u$ clicked among their random exposures and $R_u^K$ the top $K$ retrieved:
  $$\text{Recall@}K = \frac{1}{|U|} \sum_{u \in U} \frac{|P_u \cap R_u^K|}{|P_u|}, \qquad U = \{u : |P_u| \ge 1\}.$$
  $K \in \{50, 100, 200, 500\}$. The interpretation rests on how the random exposures were collected. Gao et al. (2022, Section 3.2) describe it as: "Each time when the recommender system recommends a video list to a user, we decide whether to insert a random item with a fixed probability. If the answer is yes, then we intervene in the recommendation list by randomly selecting one video from this list and replacing it with a random item uniformly sampled from the 7,583 items." The insertion probability is not disclosed, and users with fewer than 10 random exposures were removed. Taking that description as given, the item in each random exposure is independent of the user's preferences, so $P_u$ is a uniform sample of the catalog items $u$ would click if shown and the ratio estimates the share of those items in the top $K$. Two departures would bias it: a pool that differs from the 7,583 catalog items (the Pure random log covers 7,537 of them, consistent with uniform sampling over about 1.18M exposures), and clicks that depend on the item's position in the feed, which the dataset does not record for random exposures. Both are reported as limitations; neither can be checked further with the released data.
- **GAUC.** The ROC AUC of the score over each user's random exposures, averaged with equal weight over users who have both clicked and non-clicked impressions. The impression-weighted average is reported alongside. Computed for the click label and the long-view label.
- **NDCG@5.** Each user's random exposures ranked by score, gain 1 for a click, ideal DCG from the best ordering; averaged over users with at least one click. Tied scores keep the order of the log, which matters mainly for the popularity scorer, whose unseen items share one rank.

**Reference.** Gao, C., Li, S., Zhang, Y., Chen, J., Li, B., Lei, W., Jiang, P., He, X. (2022). KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos. *CIKM 2022*. https://arxiv.org/abs/2208.08696

**Primary comparisons** (Holm correction across the two):

| Id | Comparison | Metric |
|---|---|---|
| C1 | Two-tower against popularity | Recall@200 |
| C2 | Fused fine ranker against two-tower score alone | GAUC (click) |

Everything else (other $K$, long-view GAUC, NDCG@5, the $w$ table, truncation) is secondary and reported without significance claims.

**Code.** `rank/metrics.py`. **Tests.** Each metric against hand-computed examples, including ties (AUC counts a tie as 0.5) and users with a single class (excluded from GAUC).

---

## 7. Uplift data and contrasts

**Problem.** Show that the uplift methods rank people by their response to a treatment, using trials where the treatment was randomized (Tier A). These trials are e-mail and advertising, not push; they validate the methods, not the simulator's gate (D013).

| | Hillstrom | Criteo Uplift v2.1 |
|---|---|---|
| Treatment $t = 1$ | women's e-mail | `treatment == 1` (assigned to see ads; intention to treat, `exposure` is not used) |
| Control $t = 0$ | no e-mail (the men's e-mail arm is dropped, D004) | `treatment == 0` |
| Primary outcome $y$ | `visit` | `visit` |
| Secondary outcome | `conversion` | `conversion` |
| Features $x$ | `recency`, `history`, `mens`, `womens`, `newbie`, one-hot `zip_code` and `channel`; `history_segment` is dropped as a binned copy of `history` | `f0` to `f11` |
| Training rows | a 50% split stratified on $(t, y)$, `random_state = 0` (about 21,350 rows) | the seeded 10% `train` sample (1,398,727 rows) |
| Test rows | the other 50% (about 21,350) | every row outside the sample (12,580,865) |
| Treated share | 0.50 | 0.85 |

`visit` is primary on both: conversions are rare (0.57% and 0.88% by arm on Hillstrom, 0.29% on Criteo), and Diemert et al. (2021) recommend modeling Criteo uplift on visits for that reason. Rows are customers (Hillstrom) and users (Criteo); each appears once. The propensity is the treated share of the training rows, $\hat e$, a constant because assignment was randomized.

---

## 8. Uplift learners

Each learner outputs $\hat\tau(x)$, an estimate of $\tau(x) = P(y = 1 \mid x, t = 1) - P(y = 1 \mid x, t = 0)$, fitted on the training rows only.

**Base model.** Every LightGBM model uses the same fixed hyperparameters, with no tuning and no early stopping: 200 rounds, learning rate 0.05, `num_leaves` 31, `min_data_in_leaf` 100, feature and bagging fractions 0.8 (bagging every round), seed 0, 4 threads. Classifiers use the binary objective, regressors L2.

- **S-learner.** One classifier $\hat\mu(x, t)$ with $t$ as a feature; $\hat\tau(x) = \hat\mu(x, 1) - \hat\mu(x, 0)$. Trees may never split on $t$, which gives $\hat\tau = 0$ for many rows; this is a known weakness and is kept.
- **T-learner.** Classifiers $\hat\mu_1$ on treated rows and $\hat\mu_0$ on control rows; $\hat\tau(x) = \hat\mu_1(x) - \hat\mu_0(x)$.
- **X-learner** (Künzel et al. 2019). Stage 1 is the T-learner. Imputed effects: $D_i^1 = y_i - \hat\mu_0(x_i)$ for treated rows and $D_i^0 = \hat\mu_1(x_i) - y_i$ for control rows. Stage 2 fits regressors $\hat\tau_1$ on $(x_i, D_i^1)$ and $\hat\tau_0$ on $(x_i, D_i^0)$. Combination: $\hat\tau(x) = \hat e\, \hat\tau_0(x) + (1 - \hat e)\, \hat\tau_1(x)$, the weighting the paper recommends with $g(x)$ equal to the propensity.
- **Causal forest.** EconML `CausalForestDML` (Athey, Tibshirani and Wager 2019; Chernozhukov et al. 2018): outcome nuisance a LightGBM regressor as above, treatment nuisance `DummyClassifier(strategy="prior")` (the known constant propensity), `discrete_treatment=True`, 2-fold cross-fitting, 100 trees, other forest settings at EconML 0.17 defaults (honest, `min_samples_leaf` 5, `max_samples` 0.45), `random_state` 0, 4 jobs. On Criteo it is fitted on 200,000 rows drawn from the training sample with `numpy.random.default_rng(0)`, since a fit on all 1.4M rows does not fit the time budget (SPEC Section 10: about 1 minute for 200k rows); the meta-learners use all 1.4M, and the report states this asymmetry.
- **Response model** (baseline, not an uplift method). $\hat\mu_1(x)$ from the T-learner: the predicted outcome if treated, which is what targeting by propensity to respond uses.
- **Random** (baseline). Scores drawn from $U(0, 1)$ with `numpy.random.default_rng(0)`.

**References.**
- Künzel, S. R., Sekhon, J. S., Bickel, P. J., Yu, B. (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. *PNAS* 116(10), 4156–4165. https://doi.org/10.1073/pnas.1804597116
- Athey, S., Tibshirani, J., Wager, S. (2019). Generalized random forests. *Annals of Statistics* 47(2), 1148–1178. https://doi.org/10.1214/18-AOS1709
- Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal* 21(1), C1–C68. https://doi.org/10.1111/ectj.12097

**Code.** `uplift/learners.py`, `uplift/forest.py`. **Tests** (synthetic data with a known $\tau(x)$, no real data):

- Each learner's $\hat\tau$ correlates with the true $\tau$ above a stated threshold, and its mean is within a stated tolerance of the true average effect.
- With $\tau = 0$ everywhere, the T-learner's Qini coefficient has a 95% bootstrap interval that contains 0.
- Fitting is deterministic for a fixed seed.

---

## 9. Uplift curves and metrics

**Curves.** Sort the $n$ test rows by score, highest first. For the top $k$ rows let $N_T(k), N_C(k)$ be the treated and control counts and $Y_T(k), Y_C(k)$ their responders.

- *Qini curve* (Radcliffe 2007): $Q(k) = Y_T(k) - Y_C(k)\, N_T(k) / N_C(k)$, incremental responders in units of the treated group.
- *Uplift curve* (Devriendt et al. 2022): $U(k) = \left( Y_T(k)/N_T(k) - Y_C(k)/N_C(k) \right) k$, incremental responders if the top $k$ were treated and nobody else.
- A ratio inside $Q$ or $U$ with an empty denominator is 0. Rows with tied scores enter together: the curve is evaluated only at the end of each tied group and joined by straight lines, as scikit-uplift 0.5.1 does for both curves. For the counts this is the expected path under a random order within the group; for the ratios inside $Q$ and $U$ it is an approximation.
- Both are *joint* curves: treated and control rows are ranked together. Diemert et al. (2021) report the *separate, relative* AUUC (each arm ranked on its own, response rates differenced), which Devriendt et al. (2022) found more robust to unequal arm sizes; Criteo numbers here are therefore not directly comparable with theirs, which also use a different split.

**Areas.** With curve points $(k_j, C_j)$, $k_0 = C_0 = 0$, the area is the trapezoid sum $A = \sum_j (k_j - k_{j-1})(C_j + C_{j-1})/2$, and the random-targeting line from $(0, 0)$ to $(n, C(n))$ has area $n\, C(n)/2$. The *perfect* curve orders rows by an oracle score that uses the outcomes: for Qini, $y t - y (1 - t)$ (treated responders first, control responders last, negative effects included); for the uplift curve, the scikit-uplift construction. Then

$$
\text{Qini coefficient} = \frac{A_Q - n\,Q(n)/2}{A_Q^\ast - n\,Q(n)/2}, \qquad
\text{AUUC} = \frac{A_U - n\,U(n)/2}{A_U^\ast - n\,U(n)/2},
$$

which equal scikit-uplift's `qini_auc_score(negative_effect=True)` and `uplift_auc_score`. Both are 0 for random targeting in expectation, and the denominator is the same for every method on the same test rows, so paired differences rank methods exactly as the unnormalized areas do. A coefficient whose denominator is 0 is undefined and raises an error (D081): for Qini this needs rows without a treated responder or rows that are all treated responders, for AUUC an outcome that is constant within each arm.

**Binned curves on Criteo.** With 12.6M test rows, the model's curve is evaluated at 200 score quantiles: rows are grouped into bins of about equal size by score, all rows with the same score in the same bin, and the bins are treated as tied groups. A curve point every 0.5% of the test set changes the area by much less than its sampling error. The perfect curve uses only the outcome and treatment counts and stays exact. Hillstrom curves are exact. With 85% of rows treated, a bin can hold few control rows; `results/uplift.json` reports, per method, the minimum and the 5th, 50th and 95th percentiles of control rows per bin and the number of bins with none (where a control rate would be 0/0 and the bin's control responders count as 0).

**Bootstrap.** Rows are resampled (D012: 1,000 resamples, 95% percentile intervals, seed 0), and every statistic is recomputed on each resample, including the perfect-curve areas in the denominators, which depend on the resampled counts of the four $(t, y)$ classes. Each metric depends on the data only through the counts in cells (score group, $t$, $y$), where a group is a distinct score on Hillstrom and a score bin on Criteo, so drawing $n$ rows with replacement is the same as drawing the cell counts from a multinomial with the observed cell shares; this is how both datasets are resampled. For a paired comparison of methods $a$ and $b$ the cells are (group under $a$, group under $b$, $t$, $y$). Groups are fixed at their full-sample values: on Hillstrom this is exact, since a group is a function of the score; on Criteo the bin edges are not recomputed per resample, which at 12.6M rows moves the result by far less than the sampling error. The intervals cover test-set sampling only: each model is fitted once on a fixed training set with a fixed seed. A test checks on small synthetic data that the cell bootstrap and row resampling give the same intervals within Monte Carlo error.

**Cross-check.** Hillstrom Qini coefficients and AUUC for every method are compared with scikit-uplift 0.5.1 (development dependency only) on the same scores; the largest absolute difference is reported in `results/uplift.json` and must be below $10^{-9}$ (D056). The unit tests run the same comparison on synthetic data with ties.

**References.**
- Radcliffe, N. J. (2007). Using control groups to target on predicted lift: Building and assessing uplift models. *Direct Marketing Analytics Journal*, 14–21. Direct Marketing Association Analytics Council.
- Devriendt, F., Van Belle, J., Guns, T., Verbeke, W. (2022). Learning to rank for uplift modeling. *IEEE Transactions on Knowledge and Data Engineering* 34(10), 4888–4904. https://doi.org/10.1109/TKDE.2020.3048510
- Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R., Gregoir, T., Rahier, T. (2021). A Large Scale Benchmark for Individual Treatment Effect Prediction and Uplift Modeling. arXiv:2111.10106 (not peer reviewed).

**Code.** `uplift/curves.py`. **Tests.** Curves and both coefficients against hand-computed examples, against scikit-uplift on synthetic data with ties, and binned against exact on data with few distinct scores (equal when every bin is one tied group).

---

## 10. Targeting under a budget and primary comparisons

**Budget.** A budget $b$ is the share of the test population that may be treated; the top $bn$ rows by score are treated and the rest are not. The value of a method at $b$ is $U(bn)$, linear between curve points, so a tied group or bin that straddles the boundary is treated in proportion. It is reported as incremental responders per 1,000 test rows and as the share of the treat-everyone effect, $U(bn) / U(n)$; the share is left out when the interval of $U(n)$ contains 0, since it is then undefined. The interval of $U(n)$ comes from one bootstrap over the $(t, y)$ cells per dataset and outcome, shared by every method, since $U(n)$ does not depend on the scores (D055). Budgets: $b \in \{0.1, 0.2, 0.3, 0.5\}$. Methods: the four learners, the response model and random. This table is secondary and carries no significance claims.

**Primary comparisons**, on the primary outcome (`visit`) and the Qini coefficient, all with the T-learner as the uplift method, fixed before any model is fitted on these data. Holm correction across the four at family-wise level 0.05:

| Id | Dataset | Comparison | Test |
|---|---|---|---|
| U1 | Hillstrom | T-learner Qini coefficient against 0 (random targeting) | bootstrap of the coefficient |
| U2 | Hillstrom | T-learner against response model | paired bootstrap of the difference |
| U3 | Criteo | T-learner Qini coefficient against 0 | bootstrap of the coefficient |
| U4 | Criteo | T-learner against response model | paired bootstrap of the difference |

The p-values follow the Conventions (twice the smaller tail share at zero). U1 and U3 test the T-learner's own coefficient against 0, its expected value under random targeting; they do not use the random baseline's scores, which are a single draw and whose coefficient carries its own sampling noise. A claim that uplift ranking beats random or response ranking on a dataset needs the comparison rejected under Holm with a positive difference. Everything else (the other learners, AUUC, `conversion`, the budget table) is secondary and reported without significance claims.

**Results** go to `results/uplift.json`: setup (row counts, treated shares, test-set sizes), every metric with its interval and tier A, the four comparisons with p-values and Holm decisions, the budget table, Qini curves at 101 points with 95% bands for the report, the scikit-uplift cross-check and fit times. One diagnostic was added after U4 came out (D022) and is labeled post hoc: on Criteo visits, the treated and control response rates and their difference per score decile of the T-learner and of the response model.

**Code.** `uplift/evaluate.py` (`python -m push_lab.uplift.evaluate`). Criteo is read by column and scored in one pass over 1M-row batches (D015); treatment and outcomes are read from the same batches as the features.

---

## 11. Push simulator

**Problem.** None of the data used here randomizes push volume, timing or gating (SPEC Section 12; the Duolingo logs of Section 15 randomize only the template), so delivery policies are compared in a simulator. Every component below is an assumption with a stated source and a swept range that includes no effect; any result that depends on the simulator is Tier C and is reported only with the sweep (M5). M4 builds the simulator and checks its fitted inputs; it reports no policy outcomes.

**Population and time.** All 27,285 KuaiRand-Pure users, 28 simulated days, four send slots a day at 08:00, 12:00, 17:00 and 21:00 (local time, UTC+8). Simulated days are not calendar days; every user starts with no push history. A 5,000-user sample drawn with `numpy.random.default_rng(0)` serves quick runs.

**Decisions.** At each (user, day, slot) a policy either skips or sends one item with one copy template $k$. Users who opted out receive nothing; a send to them is dropped and logged as not delivered.

### 11.1 Inputs fitted on KuaiRand

- **Response model** $p_0(u, i)$: the probability that user $u$ clicks item $i$ when it is shown at random in the feed. A LightGBM click classifier with the fine ranker's features at cutoff $c_2$ (Section 5) and its fixed hyperparameters, fitted on the random exposures of the *simulator half* (Section 1, tab 1 only). The simulator half's users are split 80/20 by user with `numpy.random.default_rng(0)`; the 20% drive early stopping and the reported validation (log loss, AUC, GAUC, and a reliability table in 10 bins of predicted probability). No row of the evaluation half is used. These checks are Tier A because they are measured on random exposures of users held out from fitting; the same users set the stopping round, which makes them slightly optimistic (D058).
- **Candidate items.** For each user, the top 112 items of the M2 cascade at $c_2$ (pool, coarse top 200 by two-tower score, fused fine score), and separately the top 112 by two-tower score alone; 112 is one item per send slot of the horizon, so a list never runs out. The second list exists because C2 found the two-tower score ranks random exposures better (D020). $p_0$ is computed for the union. A policy pushes the highest-ranked item of its chosen list that it has not pushed to that user before.
- **Organic visit rate** $v_u$: the share of the 17 days from 04-22 to 05-08 on which the user has any tab-1 row in the standard or random log, smoothed as $(n_u + 2\bar v)/(17 + 2)$ with $\bar v$ the population mean. Random exposures are inserted while a user browses, so they mark activity as well as standard impressions do.
- **Activity profiles.** A push sent at slot $s$ is assumed to be opened, if at all, within the following three hours: windows $[8, 11)$, $[12, 15)$, $[17, 20)$ and $[21, 24)$. The hour comes from `time_ms` converted to UTC+8; `hourmin` is a coarse bucket that differs from `time_ms` by up to an hour (KuaiRand documents it as "HHSS"; the values are whole hours). The time zone is an assumption: KuaiRand does not state it. The `date` field equals the calendar date of `time_ms` in UTC+8 for 99.3% of rows, against 95.9% for UTC+7 (96.0% before 2026-11-14, from rounding D024's 95.95% a second time) and 95.6% for UTC+9, and activity is lowest at 04:00 in UTC+8 (D024); a test checks the date agreement. The *simulator profile* counts each user's tab-1 rows in each window from 04-22 to 05-08 (standard and random logs); the *policy profile* uses standard logs from 04-09 to 04-21 (D014). Shares are smoothed toward the population shares $\pi_s$: $a_{u,s} = (n_{u,s} + 10\,\pi_s) / (n_u + 10)$.

### 11.2 Open probability

A push of item $i$ with template $k$ delivered to user $u$ at slot $s$ of day $d$ is opened with probability

$$
p = \min\!\Big(1,\; r \cdot p_0(u, i) \cdot m_{u,s} \cdot c_k \cdot e^{-\phi F^-_{u}} \cdot \big(1 - \gamma\, 0.5^{\Delta_{u,k}/h}\big)\Big)
$$

- **Base rate** $r$: push opens are far rarer than in-feed clicks on random items (17.7%, D020). Airship's 2024 benchmarks (industry, not peer reviewed) put median direct open rates at 3.4% (Android) and 3.1% (iOS), 10th to 90th percentile about 0.7% to 10.7%; Kuaishou push CTRs shown in Bie et al. (2026) are about 0.8% to 1.2%. (Note 2026-11-14: 1.21% and 0.78% are the CTRs of one example pair in Figure 2(c) of Bie et al.; the paper reports no average push CTR, and its online results are relative changes.) The items the policies push have a mean $p_0$ of about 0.28 (D024; not in D024, measured in D054: 0.277), so $r \in [0.03, 0.2]$ gives open rates of about 0.8% to 5.6% before the other factors, and the reference $r = 0.06$ about 1.7%.
- **Send time** $m_{u,s} = a_{u,s}^\eta / \tfrac14 \sum_{s'} a_{u,s'}^\eta$, so sending at a uniformly random slot gives multiplier 1 on average. $\eta \ge 0$ is set by the swept *timing lift* $L = \mathbb E_u[\max_s m_{u,s}] - 1$, the gain from always sending at each user's true best slot, solved by bisection on the users being simulated, so the fit, evaluation and diagnostic users of one setting get slightly different $\eta$ (D058). Evidence: personalized timing raised CTR by 1.22% at Kuaishou (Ji et al. 2024) and engagement by a risk ratio of 1.025 to 1.118 by time and day in a micro-randomized trial (Bidargaddi et al. 2018); vendor claims reach about 23% (not peer reviewed). (Note 2026-11-14: Bidargaddi et al. compare sending with not sending at a decision point: on weekdays engagement was 2.5% more likely with a push (a ratio of 1.025), and the ratio at 12:30 pm on weekends was 1.118, so the range shows when a push helps, not the gain from personalized timing. For 1.118 the abstract gives a 90% interval of 1.02 to 1.13 and the Results section 1.02 to 1.23.) $L \in [0, 0.25]$.
- **Copy effect** $c_k = \exp(\sigma z_k - \sigma^2/2)$ with $z_k = \sqrt{0.5}\, z_{\text{family}(k)} + \sqrt{0.5}\, z'_k$ and standard normal $z$ drawn once per world from a separate seed, so $\mathbb E[c_k] = 1$. Duolingo template scores imply a spread of about 2% (Yancey and Settles 2020, Fig. 3); LLM-written copy raised Kuaishou CTR by 4% to 14% (Bie et al. 2026); a personalized e-mail subject raised opens by 20% (Sahni et al. 2018). $\sigma \in [0, 0.2]$. The effect is drawn at random for each world and is not derived from the text (SPEC Section 7): the simulator cannot tell which copy is well written, and the template bandit (M6) is tested only on whether it finds the templates with the largest drawn effects. The committed copy has $K = 60$ templates in 6 families (13.1).
- **Volume fatigue** $e^{-\phi F^-_u}$, where $F^-_u = \sum_j 0.5^{(t - t_j)/h_f}$ sums over the user's earlier deliveries $j$, with times in days (slot hours as fractions of a day). $\phi = \epsilon_f / F_{\text{ref}}$, where $F_{\text{ref}} = 1/(2^{1/h_f} - 1)$ is $F^-$ just before a push under one push a day, so $\epsilon_f$ is the elasticity of the open rate with respect to recent volume at that volume. Online tests found volume elasticities of the open rate of about $-0.7$ to $-1.3$: Twitter, +16.8% sends and −12.0% open rate (O'Brien et al. 2022, Table 1, preprint); LinkedIn, +7.7% volume and −7.8% CTR (Prabhakar et al. 2022, Table 1), and −3.5% volume and +4.5% CTR (Yuan et al. 2022). (Note 2026-11-14: in Prabhakar et al., Table 1, +7.72% volume and −7.79% CTR compare a DDQN policy trained without CQL with the baseline policy in an online test; only the DDQN with CQL was then ramped to all users. Volume and policy changed together, so the pair is not a volume elasticity.) These also include weaker marginal sends, so they bound pure fatigue from above. $\epsilon_f \in [0, 0.8]$; $h_f \in [3, 14]$ days is an assumption, as no source reports a memory length.
- **Template novelty** $1 - \gamma\, 0.5^{\Delta_{u,k}/h}$, where $\Delta_{u,k}$ is the number of days since template $k$ was last delivered to $u$ (the term is 1 if never). This is the recency penalty of Yancey and Settles (2020, Eq. 3), applied as a relative change, with their production values $\gamma = 0.017$ and $h = 15$ days as the reference. (Note 2026-11-14: Yancey and Settles chose $h = 15$ days by a guess based on earlier A/B tests and then set $\gamma = 0.017$ by a grid search with $h$ fixed (Section 3.1.2, Figure 5); $h$ was not estimated, and their footnote 8 says $\gamma$ may be underestimated.) $\gamma \in [0, 0.05]$, $h \in [7, 30]$ days.

### 11.3 Opt-out

Each delivered push makes the user opt out with probability $\lambda = \kappa_o \cdot F^+_u / (F_{\text{ref}} + 1)$, where $F^+_u$ includes the current push, so $\lambda = \kappa_o$ under one push a day and grows with recent volume. Opted-out users receive no further pushes; their organic visits continue. Evidence: at Tencent, the share of new users with push enabled fell from 97% to 91% over 14 days at 15 pushes a day, at most about 0.03% per push, with part of the fall seen at every volume (Zhang et al. 2023, Fig. 3); switch-off rates did not change detectably in Twitter's and Kuaishou's tests. (Note 2026-11-14: other online tests reported changes: at LinkedIn notification unfollows fell 4.37% in a test where notification volume fell 3.49% (Yuan et al. 2022, Table I), and at Douyin a new send policy lowered the number of users who revoked push permissions by 1.91% (Zhang et al. 2026, Table 1, no test statistic given). The range is unchanged.) $\kappa_o \in [0, 0.001]$, with $0.005$ as a stress value outside the evidence.

### 11.4 Visits

User $u$ visits on day $d$ if an organic draw succeeds or any push that day is opened (an open is an app visit). The organic probability is

$$
v_{u,d} = \min\!\Big(1,\; v_u\, e^{-\delta F_{u,d}} + \kappa_r R_{u,d}\Big), \qquad R_{u,d} = \sum_{j:\, d_j < d} 0.5^{(d - d_j - 1)/h_r},
$$

with $F_{u,d}$ the decayed volume at the start of the day and the sum over the days $d_j$ of earlier opens.

- **Return effect** $\kappa_r R$: an opened push raises the chance of visiting on following days, decaying with half-life $h_r$. KuaiSim raises a user's return probability with immediate feedback (Zhao et al. 2023, Algorithm 1) and Accordion adds an exponentially decaying intensity after each interaction (McInerney et al. 2021, Eq. 1–2); neither reports fitted magnitudes for push. A micro-randomized trial found a risk ratio of 1.039 for engagement within 24 hours of a send (Bidargaddi et al. 2018). $\kappa_r \in [0, 0.1]$, $h_r \in [0.5, 3]$ days, both assumptions.
- **Annoyance** $e^{-\delta F}$ with $\delta = \epsilon_v / F_{\text{ref}}$: recent volume lowers organic visits, with elasticity $-\epsilon_v$ at one push a day. LinkedIn saw WAU fall 0.69% with 7.7% more volume (Prabhakar et al. 2022), while Twitter saw DAU rise 0.41% with 16.8% more sends (O'Brien et al. 2022); both net effects include visits caused by pushes. (Note 2026-11-14: this is the comparison of 11.2, a DDQN without CQL against the baseline policy, so the fall in WAU belongs to a change of policy as well as of volume.) $\epsilon_v \in [0, 0.1]$. The elasticity is exact just before a push; at the start of the day, when the annoyance term is evaluated, the decayed volume is a little above $F_{\text{ref}}$ and the elasticity 3% to 9% larger. SPEC Section 6 does not list this component; it is added because without it no volume can lower activity below the organic level (D023).
- **Plausibility band.** Reported program-level DAU lifts from notification changes are 0.07% to 0.5% (Duolingo, Twitter, LinkedIn, Kuaishou). (Note 2026-11-14: the band is drawn from reported gains. The same sources also report changes outside it: losses of 0.34% and 0.22% DAU for two of Twitter's RL policies (O'Brien et al. 2022, Table 1), a 0.69% fall in WAU for LinkedIn's DDQN without CQL (Prabhakar et al. 2022, Table 1) and a gain of 0.052% DAU for an earlier Kuaishou system (Bie et al. 2026, Section 1). The band and its reading in 12.7 stay as registered.) M5 reports the share of sweep settings whose simulated lift of a once-a-day policy over no pushes falls in, below and above that band; the band is a check, not a target.

### 11.5 Parameters

| Parameter | Symbol | Range | Reference |
|---|---|---|---|
| Base-rate factor | $r$ | 0.03 to 0.2 | 0.06 |
| Timing lift | $L$ | 0 to 0.25 | 0.10 |
| Copy spread | $\sigma$ | 0 to 0.2 | 0.05 |
| Fatigue elasticity, half-life (days) | $\epsilon_f$, $h_f$ | 0 to 0.8, 3 to 14 | 0.4, 7 |
| Novelty penalty, half-life (days) | $\gamma$, $h$ | 0 to 0.05, 7 to 30 | 0.017, 15 |
| Opt-out per push at one a day | $\kappa_o$ | 0 to 0.001 (stress 0.005) | 0.0003 |
| Return boost, half-life (days) | $\kappa_r$, $h_r$ | 0 to 0.1, 0.5 to 3 | 0.03, 1 |
| Annoyance elasticity | $\epsilon_v$ | 0 to 0.1 | 0.05 |

The reference setting serves tests, the exploration logs used to build M5 and the examples in the report; the sweep design (Latin hypercube over these ranges, with profile misspecification) is pre-registered in M5.

### 11.6 Randomness and implementation

The simulator is vectorized over users and steps through 28 × 4 slots. Two seeds define a run: a *world seed* for the copy effects and a *run seed* for uniform draws for every (user, day, slot) open and opt-out event and every (user, day) organic visit. The draws are generated before the run and shared by every policy run with the same seed, so policies are compared on common random numbers and their differences are paired. Policies draw their own coins and templates from streams keyed by a purpose, the seed, the day and the slot (D032).

### 11.7 Exploration policy

The logging policy for the uplift gate (D013) and off-policy evaluation (M7) is epsilon-greedy around a default of one push a day at the user's best slot under the *policy* profile:

$$
P(\text{send} \mid u, s) = (1 - \varepsilon)\, \mathbb 1[s = \hat s_u] + \varepsilon\, q, \qquad P(k \mid \text{send}) = 1/K,
$$

with $\varepsilon = 0.3$ and $q = 1/4$, so the send probability is 0.775 at $\hat s_u$ and 0.075 at the other slots, and the expected volume is one push a day. The smallest propensity of a send, $0.075/K$, is recorded with $K$ in `results/simulator.json` for off-policy evaluation (M7). Items follow the cascade list. Each logged decision records the user, day, slot, action, template, item, the propensity of the action taken, whether the push was delivered and opened, and whether the user opted out; daily visits are logged per user.

**References.**
- Yancey, K. P., Settles, B. (2020). A Sleeping, Recovering Bandit Algorithm for Optimizing Recurring Notifications. *KDD 2020*. https://doi.org/10.1145/3394486.3403351
- O'Brien, C., Wu, H., Zhai, S., Guo, D., Shi, W., Hunt, J. J. (2022). Should I send this notification? Optimizing push notifications decision making by modeling the future. arXiv:2202.08812 (not peer reviewed).
- Prabhakar, P., Yuan, Y., Yang, G., Sun, W., Muralidharan, A. (2022). Multi-objective Optimization of Notifications Using Offline Reinforcement Learning. *KDD 2022*. https://doi.org/10.1145/3534678.3539193
- Yuan, Y., Muralidharan, A., Nandy, P., Cheng, M., Prabhakar, P. (2022). Offline Reinforcement Learning for Mobile Notifications. *CIKM 2022*. https://doi.org/10.1145/3511808.3557083
- Zhang, Y., Zhao, M., Li, C., Tou, W., Chen, H., Niu, D., Yin, C., He, Y., Guo, F. (2023). Online Volume Optimization for Notifications via Long Short-Term Value Modeling. *PAKDD 2023*. https://doi.org/10.1007/978-3-031-33380-4_2
- Zhang, Z.-Y., Chen, Q., Zheng, C., et al. (2026). A Self-Triggered Agentic Push Recommendation System. *RecSys 2026*. https://doi.org/10.1145/3773078.3831932
- Ji, H., Yang, H., Li, L., Zhang, S., Zhang, C., Li, X., Ou, W. (2024). TIM: Temporal Interaction Model in Notification System. *ICMR 2024*. https://doi.org/10.1145/3652583.3657614
- Bie, S., Cao, J., Luo, Z., Zou, Y., Liang, L., Zhang, L., Chen, L., Liu, Z., Li, X., et al. (2026). PushGen: Push Notifications Generation with LLM. *WSDM 2026*. https://doi.org/10.1145/3773966.3779373
- Bidargaddi, N., Almirall, D., Murphy, S., Nahum-Shani, I., Kovalcik, M., Pituch, T., Maaieh, H., Strecher, V. (2018). To Prompt or Not to Prompt? A Microrandomized Trial of Time-Varying Push Notifications to Increase Proximal Engagement With a Mobile Health App. *JMIR mHealth and uHealth* 6(11), e10123. https://doi.org/10.2196/10123
- Sahni, N. S., Wheeler, S. C., Chintagunta, P. (2018). Personalization in Email Marketing: The Role of Noninformative Advertising Content. *Marketing Science* 37(2), 236–258. https://doi.org/10.1287/mksc.2017.1066
- Zhao, K., Liu, S., Cai, Q., Zhao, X., Liu, Z., Zheng, D., Jiang, P., Gai, K. (2023). KuaiSim: A Comprehensive Simulator for Recommender Systems. *NeurIPS 2023 Datasets and Benchmarks*. https://doi.org/10.52202/075280-1945
- McInerney, J., Elahi, E., Basilico, J., Raimond, Y., Jebara, T. (2021). Accordion: A Trainable Simulator for Long-Term Interactive Systems. *RecSys 2021*. https://doi.org/10.1145/3460231.3474259
- Airship (2025). Mobile Engagement Benchmarks (industry report, not peer reviewed).

**Code.** `sim/inputs.py` (response model, candidates, visit rates, profiles), `sim/world.py` (parameters and derived constants), `sim/env.py` (environment), `sim/explore.py` (exploration policy), `sim/build.py` (`python -m push_lab.sim.build`, writes `results/simulator.json` with the input checks; per-user inputs are cached under `data/processed/sim/` and not committed).

**Tests** (SPEC Section 11, on synthetic inputs):
- With no sends, fatigue stays 0, nobody opts out and visits equal the organic draws.
- With $\epsilon_f = \epsilon_v = \gamma = \kappa_o = 0$ and the item fixed per (user, day, slot), adding sends never lowers opens or visits on the same random numbers. (With the default item rule an extra send moves later pushes down the user's list, which can lower $p_0$, so the invariant is tested with fixed items.)
- With $\sigma = \gamma = 0$, the choice of template does not change any outcome.
- Fixed seeds give identical outputs; policies run with the same run seed see the same draws.
- $\eta$ reproduces the target timing lift; $\phi$, $\delta$ and $\lambda$ give the stated elasticities and hazard at one push a day.
- The exploration policy's logged propensities match the formula, and its empirical send and template frequencies match them within sampling error.
- Response-model features use no data on or after $c_2$ (Section 5 tests).
- On the real data, the `date` field agrees with the UTC+8 date of `time_ms` more often than with any other offset, and hourly activity in UTC+8 is lowest between 00:00 and 06:00.

---

## 12. Delivery policies and their comparison

**Problem.** Decide for each user and day whether to push and at which slot under a global volume budget, and test whether an uplift gate keeps more users active than sending to everyone or sending by predicted open rate. Every result here is Tier C and is reported only with the sweep (12.6).

### 12.1 What a policy may read

| Input | Source | Never |
|---|---|---|
| Policy profile, shifted and noised (12.5) | standard logs 04-09 to 04-21, hourly counts per user | `profile_sim` |
| Policy visit rate $\hat v_u$ | share of the 13 days 04-09 to 04-21 with a tab-1 standard-log row, smoothed as in 11.1 | `visit_rate` |
| Score of the next item | `lists["cascade"].score[u, j]`, $j$ the number of the policy's own deliveries to $u$ | `p0` |
| Own history | sends, deliveries (send to a user not opted out), templates | |
| Feedback | opens and daily visits of days before $d$; opted-out flags | outcomes of day $d$ or later |

The environment passes feedback in `Observation` (D027). Every policy plans day $d$ at its first slot from data before $d$ and sends at most one push per user per day. Templates are uniform over $K$ and drawn from a stream keyed by (run seed, day, slot), so every policy gives a user the same template at the same (day, slot) and template effects stay paired.

**Item list** (D026). All policies push from the cascade list (11.1), as the exploration logs do (11.7). The two-tower list appears only in the secondary comparison L1. The response model gives 6% of its gain to the two-tower score (D024), which orders the two-tower list, so L1 leans toward that list by construction; the delivery comparisons hold the list fixed.

### 12.2 Policies

| Id | Policy | Reads |
|---|---|---|
| N | No pushes | nothing |
| R | Each slot independently with probability 1/4 (one a day on average, no daily cap); coins from their own stream | nothing |
| F | One push a day at the slot with the largest share of the setting's perturbed policy profile averaged over all users (21:00 at $\Delta = \xi = 0$) | mean of the perturbed profile |
| T | One push a day at the user's best slot under the perturbed policy profile | policy profile |
| T½ | T's slot, for a seeded random half of users each day (secondary, separates volume from targeting in H3) | policy profile |
| S | Response threshold: user-day score $\max_s \hat p(x_{u,d,s})$ | 12.1 |
| G | Uplift gate, T-learner: user-day score $\hat\tau(x_{u,d,s^*})$ | 12.1 |
| G2 | Uplift gate, decomposed: user-day score $\hat p(x_{u,d,s^*})\,(1 - \hat\mu_0(x_{u,d,s^*}))$ | 12.1 |

S, G and G2 all send at $s^*_{u,d} = \arg\max_s \hat p(x_{u,d,s})$: the share of organic visits a push can add is the same at every slot of a day, so the slot is chosen by open probability and the three differ only in which user-days they send. G2 assumes an open and an organic visit are independent given $x$, which holds in the simulator by construction; it is labeled as using that assumption.

### 12.3 Gate and response models

**Logs.** For each setting, the exploration policy (11.7, with the setting's perturbed profile) runs over the fit users (12.6) with its own run seed. One row per (user, day, slot) at which the user had not opted out; treatment $t = 1$ if a push was delivered; outcome $y = 1$ if the user visited on day $d$. The send probability depends only on whether $s$ is the user's best slot, which is a feature, so treatment is randomized given $x$.

**Features** $x_{u,d,s}$: slot; perturbed profile share at $s$; whether $s$ is the best slot; $\hat v_u$; score of the next item; day $d$; share of earlier simulated days with a visit; visit on $d - 1$; opens so far; days since the last open and since the last delivery (capped at 28); decayed own delivered volume with a fixed half-life of 7 days (the policy does not know $h_f$).

**Models.** LightGBM with the base model of Section 8 (200 rounds; one thread per process):
- $\hat\mu_1, \hat\mu_0$: same-day visit on treated and on control rows; $\hat\tau = \hat\mu_1 - \hat\mu_0$ (the T-learner of U1 to U4).
- $\hat p$: open on treated rows.

The scores target the same-day visit; return, fatigue, annoyance and opt-out act on later days and enter only through the features and the budget. This myopia is a stated limitation. Two biases act on S, G and G2 alike: the logging policy's other pushes on the same day, and histories the logs never contain (for example ten days without a delivery).

**Score diagnostics** (secondary): on 2,000 users drawn from the 12,285 users outside the fit and evaluation sets, an exploration run with the setting's parameters gives the true same-day uplift of each (user, day, slot), $p_{u,d,s}\,(1 - v_{u,d})$ with $p$ from 11.2 and $v$ from 11.4; the report gives the Spearman correlation of each score with it and the share of user-days on which $s^*$ is the true best slot. The true best slot includes the effect of the template drawn for each slot, which no policy can predict, so this share understates slot accuracy when the copy spread is large.

### 12.4 Budget and the Lagrange multiplier

**Allocator.** Units $u$ have marginal gains $g_{u,1}, g_{u,2}, \dots$ and the budget is $B$ sends. For $\lambda \ge 0$ let $x^-_u(\lambda)$ and $x^+_u(\lambda)$ be the smallest and the largest maximizer of $\sum_{j \le x} (g_{u,j} - \lambda)$; both fall as $\lambda$ grows. The allocator takes the smallest $\lambda \ge 0$ with $\sum_u x^-_u(\lambda) \le B$ (it is 0 or the average gain of a block of consecutive sends), sends $x^-_u(\lambda)$, and, if $\lambda > 0$, spends leftover budget raising units in index order to $x^+_u(\lambda)$ when the whole step fits. With non-increasing gains the allocated total gain equals the brute-force optimum (totals are compared, since ties allow several optimal sets); a test documents an instance with non-monotone gains where it falls short (D009).

**Primary use: per-day budget** (D028). Units are the eligible users of day $d$ (not opted out), each with one gain, its user-day score. Each day S, G and G2 send to the $\lfloor b\,n \rfloor$ eligible users with the highest scores (ties by user index), with no floor at zero, so the three send exactly the same volume. This is the allocator with one multiplier per day. Primary budget $b = 0.5$ pushes per user per day.

**Secondary use: one multiplier.** $\lambda$ is set once per setting as the $(1 - b)$ quantile of the user-day scores on the fit users' exploration logs, floored at 0, with the daily cap $\lfloor b\,n \rfloor$ on top; realized volume and the number of days the cap binds are reported. Total deliveries never exceed $28 \lfloor b\,n \rfloor$ in either use.

### 12.5 Profile misspecification

The policy profile is rebuilt from hourly counts $c_{u,h}$ (04-09 to 04-21, UTC+8) with two perturbations per setting:
- *Shift* $\Delta \in [-3, 3]$ hours: $c'_{u,h} = (1 - f)\, c_{u, h - \lfloor\Delta\rfloor} + f\, c_{u, h - \lfloor\Delta\rfloor - 1}$ with $f = \Delta - \lfloor\Delta\rfloor$, hours modulo 24, then windowing and smoothing as in 11.1. Three hours moves most of a window into the next one.
- *Noise* $\xi \in [0, 1]$: $a'_{u,s} \propto a_{u,s}\, e^{\xi z_{u,s}}$ with standard normal $z$ from a stream keyed by the setting's perturbation seed (D032). At $\xi = 1$ the best slot is close to random.

At $\Delta = \xi = 0$ the profile equals `profile_policy`, which already differs from the simulator profile (best slots agree for 38.8% of users, D024). The exploration policy and every policy of a setting use the same perturbed profile.

### 12.6 Sweep design

- *Users*: policies are evaluated on the 5,000-user quick sample (11); models are fitted on exploration logs of 10,000 of the other 22,285 users, drawn with `default_rng(1)`; score diagnostics use 2,000 of the remaining 12,285, drawn with `default_rng(2)`. The three sets are disjoint.
- *Main sweep*: 64 settings from a scrambled Latin hypercube over the 11 ranges of 11.5 and $\Delta$, $\xi$ (12.5), uniform on each range.
- *Annoyance-free sweep*: the same 64 settings with $\epsilon_v = 0$ (D023).
- *Stress sweep*: the same 64 settings with $\kappa_o = 0.005$, outside the evidence; reported apart and never pooled.
- *One-at-a-time grid*: from the reference setting with $\Delta = \xi = 0$, each of the 13 parameters at 5 evenly spaced points of its range, endpoints included, others at their reference values; 61 distinct settings.
- *Fit variability*: at the reference setting, models refitted on 10 exploration run seeds.
- *Seeds*: per setting a world seed, an exploration run seed, a perturbation seed and evaluation run seeds 101, 102 and 103 ($R = 3$; D033), shared by every policy of the setting so differences are paired on common random numbers. $R$ was set from timing on synthetic inputs of full size: about 2 to 3 hours on 4 processes with $R = 3$, about 3 to 4 with $R = 5$ (D031).
- *Freezing*: every design point and seed is written to `results/policy_design.json` by the design code and committed and pushed before any policy runs on evaluation users.

### 12.7 Metrics, comparisons and decision rule

**Primary metric**: active days per user over the 28 days, averaged over the $R$ run seeds.

**Primary comparisons** (difference in mean active days, first minus second):

| Id | Comparison | Question |
|---|---|---|
| H1 | G against S, $b = 0.5$ | Does the T-learner gate beat the response threshold at equal volume? |
| H2 | G2 against S, $b = 0.5$ | Does the decomposed gate beat it? |
| H3 | G at $b = 0.5$ against T | Does the gate keep more users active with half the volume? |
| H4 | T against F | Does the user's own best slot beat one fixed slot? |

**Secondary** (intervals, no tests): G − N, T − N, F − N; H3 split as (G − T½) + (T½ − T); G2 − T; L1, T on the cascade list against T on the two-tower list; S, G, G2 with one multiplier; opens per user in week 1 and in total; active days in week 4; delivered pushes per user; share opted out by day 28; active days per delivered push; score diagnostics (12.3); fit variability, the SD of each $\Delta_h$ over the 10 refits against its bootstrap SE (D056).

**Bootstrap** (D029). 10,000 resamples of the 5,000 users (seed 0); the same resampled user sets serve every setting. Per setting $j$ and comparison $h$: $\Delta_{h,j}$ is the mean per-user difference, with its percentile interval and the two-sided p-value of the Conventions; this interval is conditional on the setting's fitted models. Sweep average $\bar\Delta_h$, the unweighted mean over the 64 settings: each resample also draws 64 settings with replacement, so its interval covers the choice of settings and, through their different seeds, model-fit and world randomness.

**Decision rule.**
1. *Per setting*: each of H1 to H4 at level 0.0125 (Bonferroni over the four, so one comparison's verdict does not depend on another's p-value). A win for the first policy if rejected with a positive difference, a loss if negative, otherwise neither. The 64 verdicts share users, draws and resamples and are correlated.
2. *Sweep level*: Holm across the eight tests of $\bar\Delta_h$ (four comparisons in the main and in the annoyance-free sweep) at family-wise level 0.05.
3. *Labels*, per comparison and sweep, applied in this order: *beats in most sampled settings* if $\bar\Delta_h$ is rejected positive and there are at least 48 wins of 64; otherwise *depends on the setting* if there are at least 4 wins and at least 4 losses; otherwise *better on average* if $\bar\Delta_h$ is rejected positive; mirror labels for negative; otherwise *no detectable difference*, reported with the median interval half-width. Wins, losses and neither are always reported, and losing settings are listed with their parameters. "Share of settings" means share of 64 points drawn uniformly over the parameter box, not a probability that the real world falls in any region.

The stress sweep gets the same per-setting verdicts and no label. Wherever H2 is reported, the result carries the sentence that G2's assumption holds in the simulator by construction, so part of any H2 win comes from the simulator's structure.

**Flip thresholds** (descriptive), from the one-at-a-time grid: for each parameter and comparison, a flip is reported only where adjacent grid points have intervals that exclude 0 with opposite signs, located by linear interpolation of the estimates, with an interval from the same bootstrap (D061); where estimates cross 0 without that, "not resolved"; otherwise "no flip in range". The same rule applied to F − N along the $\epsilon_v$ grid gives the annoyance elasticity below which one push a day has a net gain in active days; it is reported first among the descriptive results.

**Plausibility band** (11.4): for each main-sweep setting, the relative lift of F over N in mean daily active share, $(\bar a_F - \bar a_N)/\bar a_N$, classified by its interval as below 0.07%, inside 0.07% to 0.5%, above 0.5%, or straddling a bound. The band comes from changes to running notification programs, not from pushing against not pushing, so it is a loose check. Reading fixed now: if most settings lie below the band, the report states that under these ranges one push a day adds less activity than the smallest reported program change, and that conclusions which rely on push benefits are weaker for it; ranges are not changed after results are seen, and settings are never filtered by the band.

**Code.** `policy/` (`profile.py`, `features.py`, `gate.py`, `budget.py`, `rules.py`, `design.py`, `sweep.py`, `compare.py`); `python -m push_lab.policy.design` writes `results/policy_design.json`; `python -m push_lab.policy.sweep` writes per-setting aggregates to `results/runs/` (ignored) and `results/policy.json`. **Tests.** Allocator against brute force on small instances with non-increasing gains, and the documented non-monotone case; deliveries never exceed the cap; S, G and G2 deliver the same volume per day; $\Delta = \xi = 0$ reproduces `profile_policy` and a 24-hour shift is the identity; a policy cannot read outcomes of the current day; two policies give a user the same template at the same (day, slot); Holm, the per-setting verdicts and the labels on hand-made inputs; the two-level bootstrap on synthetic data with a known mean; fixed seeds give identical results.

---

## 13. Copy and template selection

**Problem.** Choose which copy template goes with each push. The simulator gives each template a latent effect on the open probability (11.2) and penalizes templates the user saw recently; the question is whether a bandit that learns from opens finds the templates with the largest drawn effects and rotates them so the novelty penalty stays small. Every result here is Tier C.

**What this can and cannot show.** The simulator never reads the text. A template's effect is a random draw per world, unrelated to its wording (11.2, SPEC Section 7). The comparisons below therefore test whether the selection policy finds and rotates the templates with the largest drawn effects; they say nothing about whether the generated copy is good or which wording works better for real users. This sentence goes with every copy result in the report.

### 13.1 Families and placeholders

KuaiRand has no titles or captions, so copy names no video or creator. A template may use only placeholders that the policy can fill at send time from data before the decision (Section 1 cutoff rule) or from the simulated history it observes (12.1).

| Id | Family | Placeholder | Filled from | Values | Eligible when |
|---|---|---|---|---|---|
| 0 | Creator update | `{creator_videos}` | clicks by the user on videos of the item's author, standard logs 04-09 to 04-21 | "1 video", "2 videos", ..., "20+ videos" | the count is at least 1 |
| 1 | Popular now | `{top_n}` | the item's rank in the trending list at $c_2$ (Section 2) | "top 10", "top 50", "top 100" | rank at most 100 |
| 2 | Personal pick | none | | | always |
| 3 | Short or long watch | `{duration}` | `video_duration` (static item attribute) | "under 30 seconds", "under a minute", "1 to 3 minutes", "3 to 10 minutes", "over 10 minutes" | always |
| 4 | Welcome back | `{days_away}` | simulated visits the policy observed | "2 days", ..., "6 days", "a week or more" | no visit on days $d-1$ and $d-2$ ($d \ge 2$) |
| 5 | Time of day | `{time_of_day}` | send slot | "this morning", "at lunch", "this evening", "tonight" | always |

Each family's placeholder is required in its templates (Personal pick has none). Copy is English: the repository is English and the simulator does not read the text, so the language changes no result (D035). Template $k = 6j + f$ is the $j$-th kept variant of family $f$, so with 10 templates per family $\text{family}(k) = k \bmod 6$, the mapping the simulator has used since M4, and the M5 copy draws are unchanged (D036).

The eligibility attributes are computed per user and cascade-list position by `sim.build` from data before $c_2$ and cached with the other inputs. No value is committed; the committed copy holds placeholders only.

### 13.2 Generation

One request per family, six in all, through the Messages API with structured output (a JSON schema of 16 variants, each a `title` and a `body`). The prompt states the app (a short-video app), the push context, the family and its placeholder with every value, the length limits, the charset and the banned phrasings of 13.3. The model is passed by `--model` or an environment variable and is not written in code or docs. Requests use adaptive thinking, effort `high`, `max_tokens` 16,000 and no sampling parameters.

`data/creative/` holds the full text of every prompt, the variants as returned, the kept catalog and `manifest.json`: per request the model the API returns, the request and message ids, `stop_reason`, token usage and the UTC time; for the run the SDK version, effort, `max_tokens` and the sha256 of the output schema; per variant the sha256 of `title + "\n" + body` and its filter verdicts. Generation runs once; everything else reads the committed files and needs no key. Tests and CI never call the API; the parser is tested against a hand-made response in the API's format.

### 13.3 Filters

Fixed before generation and applied in this order; a variant is dropped at its first failure, and the counts per rule and family go to `results/copy.json`.

1. *Schema*: the response parses against the schema; `title` and `body` are non-empty strings.
2. *Charset*: printable ASCII only, no line breaks, no emoji.
3. *Placeholders*: in title and body separately, braces only as `{name}` with a name of the family; the family's placeholder appears exactly once in title and body together; Personal pick has none.
4. *Length*: with every placeholder replaced by its longest value, title 10 to 50 characters and body 20 to 100.
5. *Banned claims* (case-insensitive, whole words and their plurals):
   - any digit outside a placeholder (no invented numbers);
   - false urgency: hurry, last chance, don't miss, do not miss, before it's gone, ending soon, ends soon, expires, limited, act now, right now, urgent, only today, countdown;
   - inducement: free, win, winner, prize, reward, bonus, coins, gift, cash, guaranteed, unlock;
   - clickbait or unverifiable: you won't believe, shocking, secret, everyone, millions, viral, breaking, exclusive, #;
   - guilt: you missed, miss you, we miss, don't leave, come back now;
   - family claims the data cannot back: Creator update may not say new, just, latest, posted or uploaded (upload times are not tied to simulated days); Popular now may not say today or this hour;
   - more than one `!` in title and body together, or a word of three or more letters in capitals.
6. *Near-duplicates*: the text `title | body`, lowercased, each placeholder replaced by one symbol and whitespace collapsed, is compared by character 4-gram Jaccard with every earlier variant that passed all rules, in all families (families in id order, variants in returned order); at 0.5 or above it is dropped.

Every run also applies the filters to hand-made violations of the rules (`filters.VIOLATIONS`) and records how many were rejected as expected, so a run where every variant passes can be told apart from filters that do not work.

The first 10 survivors of each family form the catalog, and nothing is regenerated. Had a family kept fewer than 10, the numbering $6j + f$ and the M5 copy draws would not hold and the template sweep would need a new design; every family kept 10 (D038).

**Checks outside the simulator** (descriptive, no tests):
- Pass rates per rule and family.
- A blind rating by one rater of the 60 kept templates and 20 variants drawn with `default_rng(0)` from those that passed every filter but were not kept (no variant was rejected, D038), shuffled together with `default_rng(0)`, with placeholders filled from synthetic values and no sign of the filter verdict. Three yes or no questions per item: *clear* (easy to understand at a glance), *fits* (reads like a push from a short-video app), *misleading* (misleads or pressures the reader: false urgency, invented facts, rewards, guilt). Only counts are committed: per question, the number of yes among the kept and among the other variants. A template rated misleading is a miss of the filters. No variant was rejected, so the agreement between the rater and the filters cannot be estimated: the prompt listed the limits and banned phrasings, and every variant kept to them (D038).

### 13.4 Template policies

A *round* $t$ is a delivered push to user $u$ at (day $d$, slot $s$); $A_t$ is the set of templates eligible there (13.1); the reward $r_t$ is whether the push was opened, which the policy observes after day $d$ (12.1). Each policy records the probability $b_t(a)$ it gave every $a \in A_t$.

- **U, uniform**: $b_t(a) = 1/|A_t|$.
- **RD, recovering difference softmax** (Yancey and Settles 2020, Eq. 1 to 4). At the first slot of each day, scores are recomputed from all rounds of earlier days of the run, pooled over users. For arm $a$, over the rounds with $a \in A_t$ and $\theta \le b_t(a) \le 1 - \theta$:
  $$\bar\mu_a^+ = \frac{\sum_{a_t = a} w_t^+ r_t}{\sum_{a_t = a} w_t^+},\; w_t^+ = b_t(a)^{-1}; \qquad \bar\mu_a^- = \frac{\sum_{a_t \ne a} w_t^- r_t}{\sum_{a_t \ne a} w_t^-},\; w_t^- = (1 - b_t(a))^{-1}$$
  with Kish effective sizes $n_a^\pm = (\sum w)^2 / \sum w^2$ and $\mu_a$ the plain mean reward of those rounds. Both means are shrunk toward $\mu_a$: $\hat\mu_a^\pm = (\bar\mu_a^\pm n_a^\pm + \mu_a m)/(n_a^\pm + m)$, and
  $$\hat s_a = \frac{\hat\mu_a^+ - \hat\mu_a^-}{\hat\mu_a^-}, \qquad s^*_{a,t} = \hat s_a - \gamma_b\, 0.5^{\Delta_{u,a}/h_b}, \qquad b_t(a) = \frac{e^{s^*_{a,t}/\tau}}{\sum_{a' \in A_t} e^{s^*_{a',t}/\tau}},$$
  where $\Delta_{u,a}$ is the time in days since $a$ was last delivered to $u$ (penalty 0 if never). An arm without rounds scores 0.
- **D0, difference softmax without the penalty**: RD with $\gamma_b = 0$.
- **RAW** (secondary): RD with $\hat s_a = (\hat\mu_a^+ - \bar\mu)/\bar\mu$, $\bar\mu$ the mean reward of all rounds, $\bar\mu_a^+$ shrunk toward $\bar\mu$. It ignores who was eligible and shows the confounding the difference score removes (Creator update is eligible for users with a known author affinity, which the response model rewards).
- **O, myopic oracle** (reference, not a policy anyone could run): the eligible template with the largest $c_a (1 - \gamma\, 0.5^{\Delta_{u,a}/h})$ under the setting's true $c$, $\gamma$ and $h$; ties to the lowest id.

**Fixed values**, not tuned: $\gamma_b = 0.017$ and $h_b = 15$ days (the paper's production values; the bandit does not know the simulator's $\gamma$ and $h$, which the sweep varies), $\tau = 0.005$, $\theta = 0.005$ (the paper's threshold). The paper used $\tau = 0.0025$ with arm scores from millions of rounds; here each arm sees tens of thousands, so $\tau$ is doubled for more exploration (its Table 7: about 35% of rounds off the top arm).

**Prior strength** (deviation from the paper, D037). The paper sets $m$ once from arms with large samples; no arm here has one. Each day $m$ is set by the method of moments over the arms with $n_a^+ > 0$: $v = \max\big(0,\ \overline{(\bar\mu_a^+ - \mu_a)^2} - \overline{\mu_a(1 - \mu_a)/n_a^+}\big)$ and $m = \bar\mu(1 - \bar\mu)/v - 1$; if $v = 0$, every $\hat s_a = 0$ (D056). With no copy effect the scores therefore stay near 0 and RD behaves like U with a recency penalty.

**Pairing.** Every template policy runs with the same delivery rule T (12.2: one push a day at the user's best slot under the setting's perturbed profile) and the same run draws, so sends, items and opt-outs are identical across them; eligibility for Welcome back can diverge through visits. Each policy picks its template by inverse CDF from one uniform per (user, day, slot) drawn from a stream keyed by (run seed, day, slot) (D032), with $A_t$ in ascending id, so U, D0, RD and RAW share their random numbers. The template stream of the M5 policies is unchanged.

### 13.5 Sweep and comparisons

**Users**: all 27,285. No model is fitted outside the run, so no user is held out, and the bandit learns from about 760,000 rounds per run (one push a day per user for 28 days). Intervals bootstrap users conditional on each run's learning path; the seed-variability check below measures what that leaves out.

**Settings** (frozen in `results/template_design.json` and pushed before any run):
- *Main*: the 64 main-sweep points of 12.6 with their world and perturbation seeds; annoyance and opt-out act on the same volume in every arm.
- *Grid*: the one-at-a-time points of 12.6 for base rate, copy spread, novelty penalty and novelty half-life (20 distinct settings, the reference among them).
- *Seed variability*: the reference setting with 10 further triples of run seeds (D056).
- Evaluation run seeds 101, 102, 103, as in M5.

**Primary metric**: opens per user over the 28 days, averaged over the run seeds. Templates act only on the open probability, so active days are secondary.

**Primary comparisons** (first minus second):

| Id | Comparison | Question |
|---|---|---|
| B1 | RD against U | Does the recovering bandit beat uniform templates? |
| B2 | RD against D0 | Does the recency penalty help, given the same learned scores? |

**Secondary** (intervals, no tests): D0 − U; RAW − RD; O − U and the share $(\text{RD} - \text{U})/(\text{O} - \text{U})$ where the interval of O − U excludes 0; active days and opens per delivered push for every pair; repeat rate (share of rounds whose template reached the same user within the previous 15 days); at day 28, the Spearman correlation of $\hat s_a$ with $\log c_a$ and the overlap of the 10 highest-scored templates with the 10 largest $c_a$; seed variability, the SD of each comparison over the 10 seed triples against its mean bootstrap SE (D056).

**Decision rule** (as 12.7). Per setting, B1 and B2 each at level 0.025 (Bonferroni over two) with 10,000 bootstrap resamples of users; sweep averages over the 64 main settings with the two-level bootstrap of 12.7; Holm across the two sweep tests at 0.05; the labels of 12.7 with the same thresholds (48 of 64; 4 and 4). Flip thresholds along the four grid parameters by the rule of 12.7.

**Expected sizes**, stated before any run. With about 60 arms, rotating among the strongest ones is worth roughly $1.5\sigma$ to $2\sigma$ of the open rate (8% to 10% at the reference $\sigma = 0.05$); by day 28 each arm has a few hundred opens, a relative standard error of about 5%, close to the spread itself at the reference, so B1 is expected to grow with $\sigma$ and base rate and may be undetectable at small $\sigma$. At $\sigma = 0$ any gain of RD over U comes from novelty alone, at most about $0.3\gamma$ of opens, which is not detectable per setting.

**References.**
- Yancey, K. P., Settles, B. (2020). A Sleeping, Recovering Bandit Algorithm for Optimizing Recurring Notifications. *KDD 2020*. https://doi.org/10.1145/3394486.3403351
- Kish, L. (1965). *Survey Sampling*. Wiley.

**Code.** `creative/` (`families.py`, `filters.py`, `generate.py`: `python -m push_lab.creative.generate --model <id>`), `policy/templates.py` (U, RD, D0, RAW, O), `policy/template_design.py`, `policy/template_sweep.py`, writing `results/copy.json` and `results/templates.json`. **Tests.** Each filter rule on hand-made accepts and rejects; every committed template passes the filters and fills from fixture data within the length limits; the generation script against a hand-made response in the API's format; the RD estimator against a hand-computed two-arm example, and with uniform logging $\bar\mu_a^-$ equals the mean over the other eligible arms; with $\sigma = \gamma = 0$ every template policy gives the same opens on the same draws; the logged probabilities match the softmax and empirical choices match them within sampling error; U, D0, RD and RAW share the uniform of each (user, day, slot); a policy cannot read the current day's opens; fixed seeds give identical results.

---

## 14. Off-policy evaluation

**Problem.** Estimate the value of a policy that was never run from logs of another policy with known propensities, and find out where such estimates can be trusted. An estimate gets Tier B only when it is computed on real logs with an estimator first checked against a known answer on real data (SPEC Section 5). The only real logs with two policies and known propensities here are the Open Bandit Dataset (OBD); every estimate on simulator logs, and every check against simulator truth, is Tier C.

### 14.1 Estimators

Logged rounds $i = 1, \dots, n$ with context $x_i$, action $a_i$ drawn by the logging policy with probability $b_i = b(a_i \mid x_i)$, and reward $r_i$. A target policy $\pi$ gives each action a probability $\pi(a \mid x_i)$; the weight is $w_i = \pi(a_i \mid x_i) / b_i$. With an outcome model $\hat q(x, a)$ and $\hat q(x, \pi) = \sum_a \pi(a \mid x)\, \hat q(x, a)$:

$$
\hat V_{\text{DM}} = \frac1n \sum_i \hat q(x_i, \pi), \quad
\hat V_{\text{IPS}} = \frac1n \sum_i w_i r_i, \quad
\hat V_{\text{SNIPS}} = \frac{\sum_i w_i r_i}{\sum_i w_i}, \quad
\hat V_{\text{DR}} = \hat V_{\text{DM}} + \frac1n \sum_i w_i \big(r_i - \hat q(x_i, a_i)\big).
$$

- Assumptions: the logged propensities are the true ones; overlap, $b(a \mid x) > 0$ wherever $\pi(a \mid x) > 0$; rewards of a round depend only on its context and action (no carryover). IPS is unbiased under these; SNIPS trades a small bias for lower variance; DM is unbiased only if $\hat q$ is right; DR is unbiased if either the propensities or $\hat q$ is right (Dudík et al. 2011).
- $\hat q$ is a LightGBM classifier with the base model of Section 8, fitted with 2-fold cross-fitting by user (each fold's rows scored by the model fitted on the other fold), so no round is scored by a model that saw it (D056).
- No clipping or switching: every weight is used as is. Each estimate is reported with the effective sample size $(\sum w)^2 / \sum w^2$ and the largest weight, and in `push-lab-ope` also with the mean weight $\frac1n \sum_i w_i$ and its interval: under the propensity and overlap assumptions its expected value is $\mathbb{E}_x \sum_a \pi(a \mid x) = 1$, so a mean weight far from 1 points to wrong propensities or a lack of overlap (D100).
- Intervals: bootstrap over the units that make rounds dependent (users in the simulator, impressions in OBD; OBD has no impression id, so rows in time order with the same user features less than a second apart form one impression, which can merge consecutive impressions of a user and only coarsens the units), 1,000 resamples, 95% percentile, with $\hat q$ held fixed. Holding $\hat q$ fixed leaves its fitting noise out of each interval, so a single interval understates the variance of DM and DR; coverage over many log seeds (14.3) exposes this, and under-coverage of DM or DR is read first as this cause. The four estimators are reported side by side; when two of their intervals do not overlap the estimate is flagged inconclusive (SPEC Section 5). The simulator checks (14.3, 14.6) do not carry the flag (D046). On OBD impressions turned out to be dependent themselves, so these intervals are too narrow; 14.2 adds post hoc intervals over ten-minute blocks (D063).
- Verdict on the target $\pi$ against the current policy $\pi_0$ (`push-lab-ope`, D099, D103, D109, D111, D112, D114). For a policy $p \in \{\pi, \pi_0\}$ let $[l_e(p), u_e(p)]$ be the 95% percentile interval of estimator $e$, and let $W$ hold the estimators that weight the rounds: IPS, SNIPS unless its interval is empty (D098) and, with an outcome model, DR. The estimators *disagree* for $p$ when $\max_{e \in W} l_e(p) > \min_{e \in W} u_e(p)$. The verdict is unreadable when they disagree for $\pi$ or $\pi_0$ or the output carries another warning; otherwise the target is better when the difference intervals of all $e \in W$ lie above 0, worse when they all lie below 0, and the logs cannot tell in every other case. Two of these difference intervals on opposite sides of 0 add a warning, so the verdict is then unreadable. Where the log holds too few rounds in which the policies differ, or too few of those with another reward, the logs cannot tell whatever the intervals say, and opposite sides add no warning (item on the pushes in which the two policies differ, below). Neither can they where the intervals name as worse the policy that fewer rounds show and a few large rewards can turn that (item on large rewards, below). The registered rule of the lab's own study, 14.4, reads DR and IPS alone and stays as it is. Why SNIPS is read too: when a file gives $s\, w_i$ in place of the weights $w_i$ of $\pi$, the difference of IPS moves by $(s - 1)\, \hat V_{\text{IPS}}(\pi)$, a share of the whole value of $\pi$, which for $s = 1.05$ hides or turns a true difference of up to about 5% of that value; the difference of DR moves by $\frac{s - 1}{n} \sum_i w_i (r_i - \hat q(x_i, a_i))$, about 0 when $\hat q$ is right; and that of SNIPS stays, since $s$ cancels. Why opposite sides point to the probabilities: with right ones every $e \in W$ estimates the same difference, and for a difference of 0 or more an interval lies below 0 in at most about 2.5% of logs and seldom with another one above. A policy whose actions were hardly ever logged in some contexts gives opposite sides too, since IPS lacks those contexts and SNIPS is the value of the others: 4,551 of 132,679 simulated logs with right propensities had them. Where the log is large enough for a direction 264 had, up to 6% of the logs of a cell with 50 segments and one of them changed (D110). Why DM is left out: its interval holds $\hat q$ fixed, so with more clusters it narrows around the mean of $\hat q(x, \pi)$, and when $\hat q$ has an error that more rounds do not remove, such as a missing interaction, it leaves the other intervals once the log is large enough, while DR stays unbiased. Why a disagreement within $W$ points to the weights: when the propensities and the policy's column are right and $b(a \mid x) > 0$ wherever $p(a \mid x) > 0$, every $e \in W$ estimates the same value. Two estimators $A$ and $B$ with intervals of half-widths $1.96\,\sigma_A$ and $1.96\,\sigma_B$ are disjoint only if $|A - B| > 1.96\,(\sigma_A + \sigma_B) \ge 1.96\,\mathrm{sd}(A - B)$, so under joint normality with a common mean a given pair is disjoint in at most 5% of logs, and in far fewer when the two vary together, as IPS and SNIPS do for a rare reward, whose difference is about $V(\pi)\,(\bar w - 1)$ with $\bar w$ the mean weight. IPS and SNIPS reach the bound for a reward that never varies, where SNIPS has no noise. What it does not see: a fault that leaves the intervals of $W$ overlapping. One class is too small for the size of the log. Another no log is large enough to show: when the file states each action's share of the whole log, $\bar b(a) = \frac1n \sum_i 1\{a_i = a\}$, while the sender picks by context $x$, a segment or a period, the mean weight of a policy with the same $p(a)$ in every context is $\frac1n \sum_i p(a_i) / \bar b(a_i) = \sum_a p(a) = 1$ by construction. IPS and SNIPS are then the same number, for one action the mean reward of the rounds that took it, whose contexts are not those of the log, so the verdict can be wrong with no warning. DR disagrees with them when $\hat q$ holds the context and the action, and not when it is constant (D103). The mean weight within one context shows it, which the package judges when the file names the contexts in `segment` (next item).
- Mean weight against 1 (`push-lab-ope`, D105). For a policy and a group of rounds, the whole log or one segment, let user $u$ of $K$ have $n_u$ rounds with weights summing to $W_u$, $n = \sum_u n_u$ and $\bar w = \frac1n \sum_u W_u$. Its standard error is $s = \frac1n \sqrt{\max\big(\sum_u (W_u - \bar w\, n_u)^2,\ \delta\, n\, (1 / b_{\min} - 1)\big)}$, with $b_{\min}$ the lowest propensity in the log. The first term is the usual linearized variance of a ratio of sums over users. The second is a floor. With right propensities a round's weight has variance $\sum_a \pi(a \mid x)^2 / b(a \mid x) - 1 \le 1 / b_{\min} - 1$, which the sums per user cannot show when the rounds that would carry weight were not drawn: a template never sent gives $W_u = 0$ for every user and a first term of 0. $\delta = \max\big(1, \sum_u (W_u - \bar w\, n_u)^2 / \sum_i (w_i - \bar w)^2\big)$ over the whole log is the design effect of the policy's weights (Kish 1965), 1 for independent draws and about the rounds per user when a user's action is drawn once and kept. The output warns when $K \ge 50$ and $|\bar w - 1| > \max(5 s, 0.001)$, and gives that distance as `warns_beyond`. A segment that never got the policy's action has $\bar w = 0$ and warns only when the distance is below 1, that is with more than $25\, \delta\, (1 / b_{\min} - 1)$ rounds; $b_{\min}$ is that of the log, so one low propensity in one row widens it for every segment. Why segments: with propensities stated as shares of the log, $\bar w$ is 1 over the log and $\frac{1}{n_x} \sum_{i : x_i = x} p(a_i \mid x) / \bar b(a_i)$ in segment $x$, which is $b(a \mid x) / \bar b(a)$ for a policy that always picks $a$. What it does not see: a shift below $5 \sqrt{\delta (1 / b_{\min} - 1) / n}$, which for $\delta = 1$ and $b_{\min} = 0.25$ is 0.27 with 1,000 rounds and 0.09 with 10,000, and for $b_{\min} = 0.05$ 0.69 and 0.22; a fault within a segment that leaves its mean weight at 1, as when the sender picked by another group than the segment; and a wrong propensity of an action that neither policy picks, which does not enter the estimates. Rounds passed from Python without propensities take the largest weight of either policy in place of $1 / b_{\min}$, which it cannot exceed. When it is wrong with right propensities: the first term needs many users of similar size, and when one user has most of the rounds, $\bar w$ is nearly that user's own mean weight and the term nearly 0; and segments made from rewards within the log depend on the actions drawn, so that $\mathbb{E}[\bar w]$ is not 1 in them.
- Mean weight above 1 (`push-lab-ope`, D110). The floor of $s$ in the item on the mean weight is there for an action hardly ever or never logged, and such an action can only make $\bar w$ too low. Above 1 the rounds that put $\bar w$ there are in the log, and their weights give their variance. With right propensities $\mathrm{Var}(w_i \mid x_i) = \mathbb{E}[w_i^2 \mid x_i] - 1$, so $n (\tilde w - 1)$ with $\tilde w = \sum_i w_i^2 / \sum_i w_i$, the mean weight of the rounds weighted as the policy would have them, estimates the sum of the variances. $\tilde w$ is at least $\bar w$ (Cauchy and Schwarz), so the estimate is above 0 also when every round of a group got the policy's action and all sums per user are equal. For rounds of one user let $\rho$ be the correlation of two weights by the analysis of variance over the whole log: with $R = \sum_u \frac{1}{n_u} (W_u - \bar w\, n_u)^2 / \sum_i (w_i - \bar w)^2$ and $e = (K - 1) / (n - 1)$, its expected value for independent rounds, $\rho = (R - e) / (1 - e)$, cut to $[0, 1]$. It is 0 for independent rounds and 1 when an action is drawn once per user and kept, and it is set to 1 when all weights are equal or every user has one round, which do not show it. In a group with $\bar w > 1$ the floor is then the smaller of the two, $\min\big(\delta\, n\, (1 / b_{\min} - 1),\ [1 + \rho\, (\sum_u n_u^2 / n - 1)]\, n\, (\tilde w - 1)\big)$, where the bracket is the design effect of users with $n_u$ rounds in the group (Kish 1965). The first term of $s$, the 5 errors, the 0.001 and the 50 users stay, so every warning of the item on the mean weight stays, and below 1 nothing changes. Why the first term alone does not do above 1: when nearly every user got an action that the sender picks with 0.95 or more, the sums per user are nearly equal and $s$ is close to 0, while $\bar w$ is about $1 / 0.95$. Why $\rho$ in place of $\delta$: $\delta$ is that of the users whose weights lie away from $\bar w$; when a few users have most of the rounds and all of them got the action, users with few rounds set it, and it is too small for the others. A target with `propensity_target` keeps the next item, whose variances are known. What it does not see: a shift below $5 \sqrt{[1 + \rho\, (\sum_u n_u^2 / n - 1)]\, (\tilde w - 1) / n}$, which for independent rounds and $\tilde w = 3$ is 0.07 with 10,000 rounds and 0.02 with 120,000, and every shift below 1 that the floor hides. When it warns with right propensities: $\rho$ is that of the whole log, so it is too small for a segment that keeps one draw per user while the others draw for each push. With 400 users of about 20 rounds and a main template at 0.97 in such a segment, 111 of 1,000 simulated right logs warned.
- Mean weight of a target whose own propensities are known (`push-lab-ope`, D106). For a target that picks one action $t_i$ in each round, `propensity_target` is $b^*_i = b(t_i \mid x_i)$, whatever action was logged. With right propensities $w_i$ is $1 / b^*_i$ with probability $b^*_i$ and else 0, so its mean is 1 and its variance $v_i = 1 / b^*_i - 1$, both known in every round. The target's standard error in a group is then $s = \frac1n \sqrt{\max\big(\sum_u (W_u - n_u)^2,\ \delta \sum_i v_i\big)}$, with $n_u$ and $W_u$ as above and $\delta = \max\big(1, \sum_u (\sum_{i \in u} e_i)^2 / \sum_i e_i^2\big)$ over the whole log, $e_i = (w_i - 1) / \sqrt{v_i}$ and 0 where $v_i = 0$. The rule stays: $K \ge 50$ and $|\bar w - 1| > \max(5 s, 0.001)$. Why both terms are measured from 1: one user with most of the rounds pulls $\bar w$ to that user's own mean weight, and its distance from $\bar w$ is then nearly 0, while its distance from 1 is as large as that of $\bar w$. Why $\delta$ takes standardized weights: every round then counts alike, where the plain weights leave $\delta$ to the few rounds that logged a rare action. A group that never got the target's action has $\bar w = 0$ and warns when $25\, \delta \sum_i v_i < n^2$, for one propensity $b^*$ with more than $25\, \delta\, (1 / b^* - 1)$ rounds, and $\sum_u n_u^2 < n^2 / 25$, so never when one user has a fifth of its rounds. Rounds with $b^*_i = 0$ have no overlap: $w_i$ is 0 there and no estimate holds the target's value in them. They give a warning of their own, and a group that has any is not judged by its mean weight. What it does not see beside this: what the item above names, for the target with $b^*$ in place of $b_{\min}$.
- Users that the target's action reached (`push-lab-ope`, D108). In a group with $b^*_i$ as above let $m_u$ be the smallest $b^*_i$ over the rounds of user $u$ there, and $h$ the number of its users with at least one round that logged the target's action. Take the first round of user $u$ in the group, with $p_u$ its $b^*_i$ and $X_u$ whether it logged the action. What came before fixes $p_u$ before the draw, so with right propensities $P(X_u = 1) = p_u$, and users are drawn independently. For $x < \nu = \sum_u p_u$ the lower tail of a sum of independent indicators gives $P(\sum_u X_u \le x) \le \beta(x, \nu) = \exp\big(x - \nu + x \ln(\nu / x)\big)$, and $e^{-\nu}$ for $x = 0$ (Chernoff 1952). Whatever the sender does after the first round, $h \ge \sum_u X_u$ and $\mu = \sum_u m_u \le \nu$. $\beta$ rises with its first argument and falls with its second, so $\beta(h, \mu)$ is small only where $\beta(\sum_u X_u, \nu)$ is. The output warns when $\beta(h, \mu)$ times the number of groups judged, the log and each segment, is below 0.001, so that at most 0.1% of logs with right propensities carry the warning, whatever the number of segments, of users and of rounds per user, also when an open decides whether and with what probabilities a user gets the next push. It needs a segment that is fixed before the push is drawn. The mean of a user's $b^*_i$ in place of the smallest does not do: it depends on the draws (D107). A user counts once, so neither a user with many rounds nor one low $b^*_i$ hides a fault. An action never logged in a segment warns when $\mu > \ln(1000\, G)$ with $G$ groups: in a log with three segments with more than 33 users for $b^* = 0.25$, 165 for 0.05 and 829 for 0.01. What it does not see: an action logged more often than stated, or less often but to as many users, since a user with 5 independent rounds at 0.25 has the action with probability 0.76 and counts 0.25, and little where each user has a round with a low $b^*_i$. The mean weight shows these where it can.
- Pushes in which the two policies differ (`push-lab-ope`, D111, D112). Let $d_i = w_i - w^0_i$ be the target's weight less the current policy's, $D_+ = \sum_i \max(d_i, 0)$ and $D_- = \sum_i \max(-d_i, 0)$, and let $z_i$ be 0 where the reward is the most common one of the log and else 1. A round with $d_i = 0$ adds the same to the IPS sums of both policies. The effective number of rounds in which the policies differ, and of those among them with another reward than the most common one, are $S = 2 \min(D_+, D_-)\,(D_+ + D_-) / \max\big(\sum_i d_i^2,\ \sum_u (\sum_{i \in u} d_i)^2\big)$ and $R = S \sum_i |d_i|\, z_i / \sum_i |d_i|$, both 0 when all $d_i$ are. The verdict gives no direction when $S < 50$ (D111) or $R < 20$ (D112), and the output says which in `reason`. For $m$ independent rounds with equal $|d_i|$, half of them on each side, $S = m$ and $R$ is the number of them with another reward; in general $S$ is Kish's effective size of $|d_i|$, divided by the design effect of the rounds of a user when these depend on each other, with $2 \min(D_+, D_-)$ in place of $D_+ + D_-$. Why the smaller sum: with right propensities and overlap both mean weights have expected value 1, so $\mathbb{E}[D_+] = \mathbb{E}[D_-]$. Where an action of one policy was never logged, its side lacks a part while the other side has all of it, and the $|d_i|$ that are left can be small and equal, so that Kish's size alone is large. Why $S$: the value of a policy hardly shown lacks the contexts of the actions that are missing. IPS is too low by them, SNIPS is the value of the other contexts, and the resamples, which hold only the rounds logged, show no error for it. A few rounds with a large weight and no reward among them do the same while the mean weight is 1, so a test of the mean weight does not see it. Why $R$: a bootstrap knows only the rewards in the log. With equal values and equal weights, 4 rewarded rounds fall all on one side in 1 of 8 logs, and a resample holds none of them with a probability of about $e^{-4} = 0.018$, so the 95% interval leaves out 0. $z_i$ is 1 in all but one round when every reward differs, and $R$ is then about $S$. A file is read in parts, and $z_i$ then takes the most common reward of its first 100,000 rounds: if another one is more common in the whole log, both come often, and $R$ is not low for that reason. Rewards on large weights can make $R$ more than the number of those rounds, so `reason` names the smaller of $R$ and Kish's size of $|d_i|\, z_i$. What it does not see: rewards that hardly vary but all differ, such as rare amounts with noise added or with the cost of a push taken off, and a few amounts that are far larger than the others, which $z_i$ counts like any other (next item for both); and an action that is missing in a small part of a log whose policies differ in many other rounds, where $S$ stays large.
- Large rewards (`push-lab-ope`, D114). Let $u$ be the most common reward, $a_i = |r_i - u|$ the size of a reward, $m$ the number of rounds of the log with $a_i > 0$, and $d_i$, $D_+$ and $D_-$ as in the item above. The share of the log's rewards that count, by size, is $q = (\sum_i a_i)^2 / (m \sum_i a_i^2)$, Kish's effective size over their number, and those of the rounds in which the policies differ count as $A = q\,(\sum_i |d_i|\, a_i)^2 / \max\big(\sum_i d_i^2 a_i^2,\ \sum_u (\sum_{i \in u} d_i (r_i - u))^2\big)$ equal ones, with rounds $i$ and users $u$ in the last sum. Each side is shown by $N_+ = D_+^2 / \sum_i \max(d_i, 0)^2$ and $N_- = D_-^2 / \sum_i \max(-d_i, 0)^2$ rounds. When $q < 1$ and $A < 20$ the verdict is not "worse" for the target where $N_+ < N_-$ and not "better" where $N_- < N_+$, and `reason` gives $A$. With rewards of a single size, as 0 and 1, $q = 1$ and nothing changes. Why this side: the policy that fewer rounds show has large weights, and a large reward on one of them comes in few logs. The others lack it, so the value of that policy is too low there, and the resamples, which know only the rewards in the log, show no error for it. A log that holds it has wide intervals and seldom gives a direction. In the exploration of D114 97% of the wrong verdicts that D112 left named that policy as worse, and half of the right ones. Why $q$ beside Kish's size: the sizes in a log understate their own tail for the same reason, the more the longer it is. For lognormal amounts $q$ tends to $e^{-\sigma^2}$, 0.53 for $\sigma = 0.8$ and 0.018 for $\sigma = 2$, but the log shows more until it holds the largest amounts, so the second factor makes up in part for what the first does not see. $q$ is taken over all rounds of the log, since those of the side that few rounds show hold too few rewards to tell a tail. With a cost for each template taken off the reward, $a_i > 0$ in nearly every round. The costs add little to the sums and all of these rounds to $m$, so $q$ is about the share of rounds with a purchase, and a direction against the policy that fewer rounds show needs far more rounds than without the costs (D115). A column of their own keeps them out of $m$ (D116, next item). The form and the bound come from simulated logs; no theorem gives them. What it does not see: a direction in favour of the policy that fewer rounds show, which a few large rewards gave in 3% of the wrong verdicts; and a tail that only a small part of the log has, or that none of its rewards shows yet.
- Large rewards, seen from the whole log (tried for `push-lab-ope` and not released, D117, D121). Where $A < 20$ stops a direction against the policy that fewer rounds show, call it $L$, two numbers together were to give it back. With $e_i = |d_i|$ on the rounds that $L$ would send more often than the other policy and else 0, and $\delta = \max\big(1, \sum_u (\sum_{i \in u} d_i (r_i - u))^2 / \sum_i d_i^2 a_i^2\big)$, the design effect of the rewards of a user, they are $B = (\sum_i e_i a_i)^2 / \big(\delta \sum_i e_i^2 a_i^2\big)$, how many equal ones the rewards of $L$ itself count as, and $T = \big|\sum_i d_i (r_i - u)\big| \big/ \sqrt{\delta\, \overline{a^2} \sum_i d_i^2 z_i}$, with $\overline{a^2} = \sum_i a_i^2 / m$ the mean square of all rewards of the log. The direction stands when $T \ge 1.96$ and $B \ge 12$. Why $T$: the error of the difference that the resamples show is too small where $L$ lacks the large rewards, because the same rewards that would raise its value would raise its variance. $T$ takes the spread of the rewards from the whole log, which has far more of them than $L$, and is about the difference over its error when both policies' rewards have the same distribution. Why $B$: when $L$ sells fewer and larger, the log's spread is not that of $L$, and a handful of its own rewards say nothing about them. Assumption: the rewards of $L$ have no longer tail than those of the log. What it does not see: a policy that sells fewer and larger by a longer tail and shows 12 or more of them, where the wrong verdicts can pass 2.5% (D117). The bound of 12 comes from simulated logs. That blind spot took the rule out: with 20,000 users and policies that earn the same it named one as worse in up to 16.9% of the logs of a cell (D121).
- Costs (`push-lab-ope`, D116). With `cost` $c_i \ge 0$, what round $i$ cost, every estimate takes the gain $r_i - c_i$ in place of $r_i$, so the values and differences are of reward less cost, and $\hat q$ predicts the gain. The counts of D112 and D114 keep the reward alone: $u$, $z_i$, $a_i$, $q$, $R$ and $A$ are those of $r_i$. Assumption: $c_i$ is fixed by the context and the action before the round is sent, such as the price of a message. Its part of the difference, $\frac1n \sum_i d_i c_i$, then has no rare large terms beyond those of $d_i$, which $S$ counts and the resamples show, so what a log can lack is still the rewards. When $u < 0$ and some $c_i > 0$ the output gives a `note`: $r_i$ was most likely already less the cost, which is then taken off twice (D122). A discount that is paid only with a purchase is known after the reward and belongs in $r_i$. With $c_i$ taken off $r_i$ before the file is written, nearly every round has a reward of its own and the counts no longer see the purchases (D115).
- How much longer a log would have to be (`push-lab-ope`, D118). With more users of the same kind $S$ and $R$ grow in proportion to their number, so a log $\max(50 / S,\ 20 / R)$ times as long reaches the bounds of D111 and D112; $R$ is here the number that `reason` names. Its error is that of a count, $1 / \sqrt{R}$ of it for $R$ equal rewards, so at that length a log falls short about as often as not, and the output names a length a quarter greater (D122). For large rewards the number is $20 / A$. Where $A < 20$ stops the direction the output says "at least": $A$ grows more slowly than the log, since $q$ falls until the log holds the largest rewards, and a direction that it stops is often a chance one, which a longer log does not show. Else it says "about", and with $q < 1$ also that it can take far more, since $A$ can fall short in the longer log (D122). An interval's width falls with the square root of the number of users, so four times as many halve it.
- A mean weight below 1 that chance does not explain (`push-lab-ope`, D119). `warns_beyond` below 1 rests on the worst case, that the policy sends the rarest action of the log in every round (D105). Where the mean weight $\bar w$ of a group lies below 1 within that distance, let $y = 1 - \bar w$. If probabilities are right and an action hardly ever logged is the cause, the rounds missing had weights of at most $1 / b_{\min}$ each, so at least $m = y\, n\, b_{\min} / \delta'$ independent rounds are missing, with $\delta' = \max\big(\delta,\ 1 + \rho\, (\sum_u n_u^2 / n - 1)\big)$ from the $\delta$ of D105 and the $\rho$ of D110. When all rounds of such an action are missing, chance does that with probability at most $e^{-m}$. The output gives a `note` when $K \ge 50$, $y > \max\big(5 \sqrt{\sum_u (W_u - n_u)^2} / n,\ 0.001\big)$, so that the weights that are in the log do not explain $y$, and $e^{-m} < 0.001 / G$ with $G$ groups, the log and each segment. The distances are measured from 1 for the reason of D106: a user with most of the rounds pulls $\bar w$ to its own mean weight. The note says that either actions to which the policy gives about $y$ of its rounds are hardly ever logged, with a probability far below $b_{\min}$ or of 0, or that the policy's column is too low or $b$ too high in the file, by the factor $\bar w$. For each action $a$ the share $\frac1n \sum_{i : a_i = a} w_i$ tells the two apart: with right probabilities its expected value is the mean of $\pi(a \mid x)$, the share of the rounds that the policy gives $a$, and these add up to 1. An action missing from the log leaves its own share short, and a column that is off by a factor leaves all of them short by it, whichever of the two it is (D122). The package does not know the actions, so the note says how to add them up. It does not touch `verdict`. A target with `propensity_target` has none, since its variances are known (D106, D108). What it does not see: a shift that the rarest action of the log can explain, $y < \delta' \ln(1000\, G) / (n\, b_{\min})$, which for $\delta' = 1$, one group and $b_{\min} = 0.02$ is 0.035 with 10,000 rounds.
- Rewards that a join wrote several times (tried for `push-lab-ope` and not released, D123). A push log joined with a table of order lines holds a push once for each line of its order, each time with the order's total. Take the rounds of a cluster in the order of the file. Two rounds are neighbors when one follows the other in the same cluster and, with `segment`, in the same segment, and a round's kind $g$ is what all its columns but the reward hold. A round is rewarded when its reward is not the most common one of its kind, or of the log where a kind has no reward twice, with exact copies of the round before counted once. The logging policy draws each action anew, so in a log of one row per push the share $s_g$ of the neighbors that are of the round's own kind is the same for rewarded rounds and for the others, however often a user buys and whatever the prices. With $s_g$ from the unrewarded rounds, 0 where they have no neighbors, and $m_g$ neighbors of the rewarded rounds of kind $g$ of which $a_g$ are of that kind, $e_g = (a_g - s_g m_g)/2$ pairs of neighbors are more than chance has. A push in $k$ rows adds $(k - 1)(1 - s_g)$ to that, so about $c_g = e_g / (1 - s_g)$ rounds are copies, at least 0 and at most the rewarded rounds that equal the one before in every column. Over the kinds that the target sends more often than the current policy, and over those that it sends less often, or without a current policy than the logging policy, with $n$ rewarded rounds: a warning was to come when $\sum_g c_g \ge 10$, $\sum_g c_g > n/4$ and $\sum_g e_g > 4 \sqrt{\sum_g s_g (1 - s_g)\, m_g / 2}$. The variance counts each pair twice, as a pair of rewarded rounds does. Each side is judged alone, since copies on one side move the difference and are few among all rewarded rounds. The first two bounds keep out a handful of equal purchases and small shifts of $s_g$: without `segment`, a segment that follows the user's rewards makes the neighbors of rewarded rounds alike more often. The sums are taken over 100,000 rows at a time, so neighbors further apart in the file are not compared. What it does not see: rewards of two values, as opens or a shop with one price, which stay out by rule; a log in which each user keeps one template, where $s_g = 1$; every row of the log written twice, which moves no estimate; rows of an order that hold different rewards; and copies that are fewer than a quarter of the rewarded rounds of their side. A file sorted by template or reward within a user breaks the premise. What failed: where the cost stands in the reward and each user keeps one template, as in nearly all false alarms, all rounds of a rare kind can belong to one user. Its equal costs then count once, no reward of the kind comes twice, and the costs are taken for rewards.
- A current policy that wrote the log (`push-lab-ope`). When $\pi_0 = b$ in every round, each of its weights is 1 and $\hat q(x_i, a_i)$ can stand for $\hat q(x_i, \pi_0)$: since $a_i$ is drawn from $b(\cdot \mid x_i)$, $\mathbb{E}[\hat q(x_i, a_i) \mid x_i] = \hat q(x_i, \pi_0)$, so DM and DR of $\pi_0$ keep their expected values, and DR becomes the mean reward, as IPS and SNIPS are. The difference of DR gains the term $\frac1n \sum_i \big(\hat q(x_i, \pi_0) - \hat q(x_i, a_i)\big)$, which has mean 0 and, for independent rounds, variance $\frac1n\, \mathbb{E}\, \mathrm{Var}_b(\hat q(x, a) \mid x)$, and which is uncorrelated with the rest when $\hat q$ is right. For opens this is small, since the templates' rates in one context differ by far less than an open varies around its rate: with rates 0.1 or 0.15 apart and a target that differs from $\pi_0$ for every user, the interval's width changes by less than 1% in the package's test. It stops holding when $\pi_0 \ne b$ in some rounds, as after a change of the sender during the log: DR of $\pi_0$ is then off by the mean of $\hat q(x, b) - \hat q(x, \pi_0)$. In two cases it keeps the expected value and widens the interval, which stays valid: when the action decides most of the reward, and when $\pi = \pi_0$ for most users, whose rounds add exactly 0 to the difference with $\hat q(x_i, \pi_0)$ and the noise of $\hat q(x_i, a_i)$ in its place. With 5% of users treated differently the test's interval is 5% wider.
- Several targets (`push-lab-ope`, D102): targets $j = 1, \dots, K$ with $2 \le K \le 10$, each compared with the current policy $\pi_0$, give for an estimator the differences $d_{jb}$, target $j$ minus $\pi_0$, on the same cluster resamples $b = 1, \dots, B$. With $l_j$ and $u_j$ the 2.5% and 97.5% percentiles of $d_{j\cdot}$, the single 95% interval, and $m_j$ their median, $s_{jb} = (d_{jb} - m_j) / (u_j - m_j)$ if $d_{jb} > m_j$, $s_{jb} = (m_j - d_{jb}) / (m_j - l_j)$ if $d_{jb} < m_j$ and $s_{jb} = 0$ if $d_{jb} = m_j$; $M_b = \max_j s_{jb}$ and $c = \max\big(1, M_{(\lceil 0.95 B \rceil)}\big)$, the $\lceil 0.95 B \rceil$-th smallest of the $M_b$ or 1 if that is smaller. The joint interval of target $j$ is $[\,l_j - (c - 1)(m_j - l_j),\ u_j + (c - 1)(u_j - m_j)\,]$: every single interval widened on each side by the same factor $c$, the smallest of at least 1 that keeps at least 95% of the resamples inside all $K$ joint intervals at once. This is the max-|t| bootstrap (Romano and Wolf 2005), or the sup-t band of Montiel Olea and Plagborg-Møller (2019), with each side of each difference scaled by that side of its single percentile interval in place of the bootstrap standard error. Under joint normality the two agree; this one also keeps the shape of the percentile interval and always contains it, and its ends use only the 2.5%, 50% and 97.5% percentiles and the 95% quantile of $M_b$. A side of zero width, $u_j = m_j$ or $l_j = m_j$, gives $s_{jb} = \infty$ for a resample beyond it, since no factor brings that resample inside; a $c$ or an end that is then not a finite number is given as empty. Assumptions: those of the single intervals, and that the joint distribution of the $K$ bootstrap differences on the same resamples approximates that of the $K$ estimated differences as the number of clusters grows with $K$ fixed. A resample in which SNIPS has no value for the current policy or any target leaves SNIPS without single or joint intervals for every target (D098). Neither these intervals nor the comparison of several targets is in the package: three of D102's 36 coverages fell below its criterion, so both were taken out (D102).

**Code.** `push_lab_ope.estimators` (`ope/src/push_lab_ope/estimators.py`). **Tests.** On synthetic bandit data with a known policy value: IPS and DR within their bootstrap intervals of the truth over many seeds; with $\pi = b$, IPS equals the on-policy mean and every weight is 1; DR equals DM when $\hat q$ is exact; SNIPS is invariant to scaling all weights; ESS equals $n$ for equal weights.

### 14.2 Validation on the Open Bandit Dataset (real data)

- Data: the committed small sample, Men's campaign, 10,000 rows logged by uniform random (`random_men`, propensity $1/34$ per item and position) and 10,000 by Bernoulli Thompson sampling (`bts_men`). Each row is an item shown at one of three positions with a click label; the rows of one impression share user features and fall within a second of each other. Folds of the outcome model split impressions.
- Target: the BTS policy. Its probability of each (item, position) is computed as in the Open Bandit Pipeline at the pinned commit (Saito et al. 2021): $10^6$ draws from the production Beta prior of the Men's campaign, each ranking the 34 items by their draws and placing the top three at positions 1 to 3. The policy is context-free, so the probabilities are the same in every round. The prior values are copied from the pinned file, whose sha256 is in the code; CI does not download it, so a test checks only their sums and one entry.
- Known answer: the on-policy value, the click rate of the BTS logs, with a bootstrap interval.
- Estimates: DM, IPS, SNIPS and DR of the BTS value from the random logs; $\hat q$ uses the user features, user-item affinities, item features and position.
- Validation measure: for each estimator, the relative error $|\hat V - V| / V$ over 1,000 resamples of each log, drawn independently and matched by index (its median and 95% range, and the RMSE; D060), and whether the estimate's 95% interval contains $V$. The click rate of the BTS logs is resampled over impressions.
- Limitation stated with every small-sample OBD number: the sample has 46 clicks in the random logs and 69 in the BTS logs, so the check has low power: it can show a gross failure, not a small bias.
- Secondary, the full Men's campaign (SPEC optional item 6): the same check on all its random and BTS impressions, downloaded once locally and never in CI; the same rule applies with a larger sample (D042).
- Post hoc (D043, D046): IPS with the BTS logs' own (item, position) frequencies as the target, as a ratio to $V$, and that ratio minus the IPS ratio under the fixed prior. Both use the same 1,000 resamples of the random logs, so the difference of the two IPS estimates is paired; the resamples of $V$ are independent of them, and the empirical frequencies are held fixed across resamples (D060).
- An estimator that passes is *validated on OBD* (14.4), and its OBD estimate of the BTS value is the project's Tier B result. (D046: no estimator passed on the full campaign, so the project has no Tier B result.)
- Post hoc (D063): the full-campaign check with ten-minute blocks as resampling units. A row at time $t$ is in block $\lfloor (t - t_0) / 600\,\mathrm{s} \rfloor$, $t_0$ = 2019-11-24T00:00:00Z, which gives 1,008 blocks. A resample draws 1,008 blocks with replacement and takes the rows of both logs in each; 10,000 resamples, with multiplicities from `numpy.random.default_rng([20261110, 0, i])` for resample $i$. Estimates, the on-policy value and, for the post hoc target, the BTS frequencies are recomputed in every resample, with $\hat q$ held fixed. The rule of 14.4 is applied to these intervals as a record only, also under 100 other random streams; the registered verdicts and the tier reading do not change.
- Cited (D065): in a separate registered study, with intervals over ten-minute blocks, IPS on the All and Women's campaigns came to 0.948 (0.867 to 1.033) and 1.004 (0.917 to 1.099) of the on-policy value, both labeled "no shortfall shown"; under the same blocks the Men's ratio is 0.891 (0.789 to 1.004) (D063).

**Code.** `ope/obd.py` (`python -m push_lab.ope.obd`, writes `results/ope_obd.json`); post hoc, `ope/obd_blocks.py` (`python -m push_lab.ope.obd_blocks`, writes `results/ope_obd_blocks.json`).

### 14.3 Validation in the simulator

**Logs.** The exploration policy of 11.7 on the 5,000 evaluation users, at the setting's parameters. A round is a user-day; its action is the vector of the four slot send decisions, $a \in \{0, 1\}^4$, with probability $b(a \mid u, d) = \prod_s p_s^{a_s} (1 - p_s)^{1 - a_s}$, $p_s = 0.775$ at the user's best slot under the policy profile and $0.075$ elsewhere. Templates are uniform in the logs and in every target, so their probabilities cancel and are not part of the action. The logs record the vector, its probability, the per-slot send probabilities, and the user-day reward. The context of a user-day is built from the logged history at the first slot of the day: the day-level features of 12.3 (policy visit rate, score of the next item, day, share of earlier days with a visit, visit the day before, opens so far, days since the last open and the last delivery, decayed volume), the four profile shares, the best slot, and whether the user opted out before the day.

**Reward.** Primary: whether the user visited on day $d$ (active day). Secondary: opens on day $d$.

**Targets** (all with uniform templates), from near to far from the logging policy:

| Id | Target | $\pi$ | Largest weight |
|---|---|---|---|
| T | one push at the best slot | deterministic | 1.6 |
| T½ | T on a seeded half of user-days, else nothing | stochastic | 2.8 |
| R | each slot with probability 1/4 | stochastic | 123 |
| N | no pushes | deterministic | 5.6 |
| F | one push at the fixed slot of 12.2 | deterministic | 69 (users whose best slot differs) |
| T2 | pushes at the two best slots | deterministic | 20 |

The smallest propensity of one slot-and-template action, $0.075/60 = 0.00125$, does not enter, since templates cancel. The smallest probability of a user-day vector is $0.225 \times 0.075^3 \approx 0.0001$ (the three other slots without the best one); only R can choose it, with weight 123, the largest of any target.

**Truth.** Each target runs online on the same 5,000 users at the same setting; its value is the mean reward per user-day. The first run (D043) averaged 20 run seeds shared by every target. The amended run (D044) uses the exact value in the control, where days are independent and templates uniform, so a day with send vector $a$ is visited with probability $1 - (1 - v_u) \prod_{s: a_s = 1} (1 - \bar p_{u,s})$, $\bar p_{u,s}$ the open probability at slot $s$ averaged over templates; at the reference it averages 200 run seeds per target, different for every target, with a t interval (D056). Each log's estimates are kept so that coverage can be recomputed.

**Settings and seeds.**
- *No-carryover control*: the reference with $\epsilon_f = \epsilon_v = \kappa_o = \kappa_r = \gamma = 0$, and each user's $p_0$ held at the mean of the first 28 items of the list, so neither behaviour nor the list position carries over and a day's reward depends only on that day's context and action; here every estimator but DM should be unbiased, which checks the implementation.
- *Reference*: the reference setting (11.5) with $\Delta = \xi = 0$. Fatigue, annoyance, opt-out and return carry over across days, so a target's own history differs from the logged one; per-day OPE cannot see this, and the size of the resulting bias is what the check measures.
- 50 log seeds per setting (run seeds 1,001 to 1,050), world seed 10,100 as in the grid of 12.6; truth run seeds 2,001 to 2,020 in the first run, $100{,}000 + 1{,}000\,i + k$ for target $i$ and $k < 200$ in the amended run.

**Validation measures**, per setting, target and estimator, over the 50 log seeds: bias $= \overline{\hat V} - V$ with a 95% interval whose variance adds that of the estimates over log seeds and that of the truth over run seeds, RMSE, and coverage, the share of seeds whose 95% bootstrap interval contains $V$, with a Wilson interval.

### 14.4 Pre-registered decision rule

- *Validated in the simulator* (per setting, target and estimator): the Wilson 95% interval of coverage contains 0.95, and the bias interval contains 0. Otherwise *not validated*, with the reason (under-coverage, bias or both) (D056).
- *Primary results*: the validation verdicts of DR and IPS for each target at the reference setting. The control setting is reported first, as an implementation check; if DR or IPS is not validated there for T, T½ or N, the simulator results are reported as an implementation failure and not interpreted.
- *Validated on OBD*: the estimate's 95% interval contains the on-policy value and the median relative error over resamples is below 0.5. The threshold is loose because of the sample size.
- Expectation stated before any run: in the control setting all estimators but DM validated for every target; at the reference, IPS and DR biased for N and T2, whose volumes differ most from the logs, and close for T and T½.
- No Holm correction: these are validation verdicts, not comparisons between policies; every verdict is reported, none is dropped.

**References.**
- Dudík, M., Langford, J., Li, L. (2011). Doubly Robust Policy Evaluation and Learning. *ICML 2011*. https://arxiv.org/abs/1103.4601
- Kish, L. (1965). *Survey Sampling*. Wiley.
- Swaminathan, A., Joachims, T. (2015). The Self-Normalized Estimator for Counterfactual Learning. *NeurIPS 2015*.
- Saito, Y., Aihara, S., Matsutani, M., Narita, Y. (2021). Open Bandit Dataset and Pipeline: Towards Realistic and Reproducible Off-Policy Evaluation. *NeurIPS 2021 Datasets and Benchmarks*. https://arxiv.org/abs/2008.07146
- Romano, J. P., Wolf, M. (2005). Exact and Approximate Stepdown Methods for Multiple Hypothesis Testing. *Journal of the American Statistical Association* 100(469), 94–108.
- Montiel Olea, J. L., Plagborg-Møller, M. (2019). Simultaneous Confidence Bands: Theory, Implementation, and an Application to SVARs. *Journal of Applied Econometrics* 34(1), 1–17.

**Code.** `push_lab_ope.estimators` (`ope/src/push_lab_ope/estimators.py`), `ope/obd.py`, `ope/simulator.py` (`python -m push_lab.ope.simulator`, writes `results/ope_simulator.json`), `report/evidence.py` (`results/evidence.json`) (D056). **Tests.** The estimator tests of 14.1; the BTS probabilities sum to 1 per position and match a direct Monte Carlo of the prior; logged user-day probabilities match the product formula and empirical frequencies; in a synthetic no-carryover world, IPS and DR cover the online truth at about the nominal rate; fixed seeds give identical results.

### 14.5 Evidence matrix

`results/evidence.json` lists every headline claim of the project with its tier, the results file and key it comes from, the estimate and its interval, and what the tier cannot support (SPEC Section 5). It is built by code from the results files, so its numbers cannot drift from them; the HTML report (M8) renders it.

### 14.6 Sensitivity sweep of the simulator check

Added after the results of 14.3 (D046, D047): simulator results are reported only with a sweep, and the direction of the per-day bias depends on which carryover dominates. (D048: in the sweep, annoyance alone sets the direction.)

- *Grid*: one parameter at a time over annoyance $\epsilon_v$, fatigue elasticity $\epsilon_f$, opt-out $\kappa_o$, return boost $\kappa_r$ and novelty penalty $\gamma$, at 5 evenly spaced points of each range of 11.5, the other parameters at the reference and $\Delta = \xi = 0$; 24 distinct settings, since the annoyance and fatigue midpoints are both the reference.
- *Seeds*: 10 log seeds per setting (3,001 to 3,010), not used by any earlier run; 100 independent truth runs per target (the first 100 seeds of each target in the amended scheme of 14.3); world seed 10,100; the 5,000 evaluation users.
- *Measures*: for every setting, target and estimator (IPS and DR, visit reward), the bias with its interval and the verdict of 14.4; coverage over 10 seeds has a coarse resolution and is reported without being read. Bias resamples draw the log seeds and the truth runs with replacement, 10,000 times.
- *Flips* (descriptive): along each grid, for the DR and IPS bias of T½, N and T2, by the rule of 12.7: a crossing counts only where adjacent points have intervals that exclude 0 with opposite signs.
- *Reading*, fixed before the run: a direction of the per-day bias is stated only with the grid ranges where it holds, for example "per-day OPE overestimates two pushes a day above an annoyance elasticity of x". Expectation: the bias of T2 grows with annoyance and fatigue and falls with return boost.

**Code.** `ope/carryover.py` (`python -m push_lab.ope.carryover`, writes `results/ope_carryover.json`; each log's estimates go to `results/runs/ope_carryover/`).

### 14.7 Long-horizon estimators and exploration designs

Added after the carryover sweep (D047, D048) and pre-registered in D066. Everything here is Tier C: simulator results, which SPEC Section 5 allows only together with the settings that drive them (below).

**Problem.** In the carryover sweep, per-day DR ranks no pushes against one push a day the wrong way at 23 of 24 settings, and IPS at 21 (D048, post hoc): per-day weights cannot see that recent volume lowers later organic visits (annoyance, 11.4). This section asks whether estimators that carry a state across days, or another logging design, recover the sign of the true difference between push volumes, with what bias, interval width and coverage, and how much of that survives a wrong state.

**Targets and estimands.** Four targets of 14.3, each with uniform templates and run from day 0: N (no pushes), T½ (T on a seeded half of user-days), T (one push a day at the user's best slot under the policy profile) and T2 (pushes at the two best slots). The value $V(\pi)$ is the mean active-day share per user-day over the 28 days, on the 5,000 evaluation users of 14.3. Estimands: $D_X = V(X) - V(T)$ for X in {N, T½, T2}; $D_N$ and $D_{T2}$ are primary.

**Truth.** Per setting, 200 online runs of each target with run seeds 300,000 + k (k < 200), the same seeds for all four targets, so $D_X$ is the mean of 200 paired differences, with a 95% interval of ±1.96 times their standard deviation over $\sqrt{200}$. In the control, where days are independent, the exact values of 14.3 (D044) are used instead. A truth whose interval contains 0 has no sign.

**Logging designs**, each over the 28 days on the same users, with uniform templates as in 14.3:
- E1, the current design: the exploration policy of 11.7, logged as in 14.3 (send probability 0.775 at the user's best slot and 0.075 at each other slot). A round is a user-day; its action is the send vector, the set of slots that send.
- E2, weekly arms: at the start of each week every user's arm is drawn uniformly from {N, T½, T, T2} (stream purpose 7, keyed by the log seed and the week), and that target's rule sends for the week. A round is a user-week; its action is the arm, with probability $b = 1/4$. Each rule decides from the day, the slot and the user's best slots only (T½ from a coin per user-day), so a user whose four arms are all X receives exactly the sends of X run from day 0.
- E3, a four-arm A/B test: one arm per user for all 28 days, drawn uniformly (purpose 7, keyed by the log seed).

Under E1 a user-day sends nothing with probability $0.225 \times 0.925^3 \approx 0.18$ and sends at exactly the two best slots with probability $0.775 \times 0.075 \times 0.925^2 \approx 0.05$, so a user-week that follows N or T2 throughout has probability about $6 \times 10^{-6}$ or $8 \times 10^{-10}$, and the E1 logs hold almost none. Estimators on E1 must extrapolate to those targets; E2 and E3 log them.

**Estimators.** Users $u = 1, \dots, n$ ($n = 5{,}000$) and rounds $t = 0, \dots, H - 1$ ($H = 28$ days on E1, 4 weeks on E2); weight $w_{u,t} = \pi(a_{u,t} \mid x_{u,t}) / b(a_{u,t} \mid x_{u,t})$; reward $r_{u,t}$, the active-day share of the round. Each estimator gives $\hat V$ for every target from the same log, and $\hat D_X = \hat V(X) - \hat V(T)$.
- *Per-day DR* (14.1) on E1, with the context and outcome model of 14.3 and the visit reward: the baseline of D048.
- *PDIS*, per-decision importance sampling (Precup et al. 2000): $\hat V = \frac{1}{nH} \sum_u \sum_t \rho_{u,t}\, r_{u,t}$ with $\rho_{u,t} = \prod_{t' \le t} w_{u,t'}$. Unbiased at any carryover when the logged probabilities are the true ones. On E1 and, as *PDIS-week*, on E2, where the largest $\rho$ is $4^4 = 256$.
- *SMIS*, state-marginalized importance sampling (Xie et al. 2019, Eq. 3.1 and 3.2, here divided by $H$), with a discrete state $s_{u,t}$ at the start of each round: $\hat\omega_0 \equiv 1$, since every target starts from the logged users in their logged initial states; $c_{u,t} = \hat\omega_t(s_{u,t})\, w_{u,t}$; $\hat\omega_{t+1}(s) = \sum_{u:\, s_{u,t+1} = s} c_{u,t} \,/\, |\{u : s_{u,t+1} = s\}|$; $\hat V = \frac{1}{nH} \sum_t \sum_u c_{u,t}\, r_{u,t}$. $\hat\omega_t(s)$ estimates the ratio of the target's share of users in state $s$ at round $t$ to the logs' share. It is consistent when the state holds everything that carries over and every action the target takes in a state is logged there. On E1 and, as *SMIS-week*, on E2.
- *FQE*, fitted Q evaluation (Le et al. 2019, Algorithm 3), finite horizon: $\hat Q_H \equiv 0$; for $t = H - 1$ down to 0, $\hat Q_t$ is a LightGBM regression (base model of Section 8 with 100 rounds) fitted on the rounds of step $t$, of $r_{u,t} + \hat V_{t+1}(x_{u,t+1})$ on the state features and the action, with $\hat V_t(x) = \sum_a \pi(a \mid x)\, \hat Q_t(x, a)$; $\hat V = \frac{1}{nH} \sum_u \hat V_0(x_{u,0})$. On E1, 28 fits per target and state; as *FQE-week* on E2, 4.
- On E3: *arm means*, each target's mean reward over the users of its arm (the self-normalized IPS with weight 4), unbiased by construction; and a *surrogate index* (Athey et al. 2019): a LightGBM regression $h$ (base model, 100 rounds) of a user's 28-day active-day share on the user's active days and opens in week one and three user covariates (the policy visit rate and the score of the first list item, 12.1, and the largest share of the policy profile, 11.1), fitted per setting on one E3 log kept apart (log seed 7,000). A target's estimate is the mean of $h$ over its arm's users, from week-one data only; it asks whether a one-week test predicts the 28-day ordering.

Diagnostics, reported beside every estimate, explain a label and never change it: for PDIS, the Kish effective size of the last-round weights, $(\sum_u \rho_{u,H-1})^2 / \sum_u \rho_{u,H-1}^2$, and the largest $\rho$; for SMIS, the mass $\frac1n \sum_u c_{u,H-1}$, near 1 when the target stays within the logged states and actions.

**State**, read at the start of a round by SMIS and FQE:
- *S0* (primary): the user's deliveries, opens and active days over the previous 7 days (fewer at the start of the log). SMIS bins them as deliveries {0, 1 to 3, 4 to 6, 7 to 9, 10 or more}, opens {0, 1, 2 or more} and active days {0 to 2, 3 to 4, 5 to 6, 7}: 60 states. FQE uses the three counts as features together with, on E1, the context of 14.3 less its decayed volume and, on E2, the three user covariates of the surrogate index; the action is a further feature. S0 uses no simulator constant.
- *Controls*, for SMIS and FQE on E1 and E2; each keeps the 7-day active days. *S-oracle* replaces the deliveries and opens with the simulator's own carryover state, the decayed volume $F$ at the setting's fatigue half-life (11.2) and the return stock $R$ at its return half-life (11.4): it knows the simulator's memory and serves as a ceiling. *S-half* and *S-double* replace the deliveries with the decayed volume at half and at twice the setting's fatigue half-life and keep the opens: the right form with the wrong memory. *S-none* drops the 7-day deliveries and opens: SMIS then has 4 states, and FQE keeps its other features. SMIS bins a decayed volume as $F / F_{\text{ref}}$ in {below 0.25, 0.25 to 0.75, 0.75 to 1.25, 1.25 to 1.75, 1.75 or more}, with $F_{\text{ref}}$ the volume just before a push under one push a day at that half-life (11.2), and $R$ as {below 0.25, 0.25 to 1, 1 or more}; each bin includes its lower edge.

**Intervals.** Per log, 95% percentile intervals over 1,000 bootstrap resamples of users (stream purpose 8, keyed by the log seed); each resample recomputes $\hat D_X$ with both of its targets on the same resampled users. PDIS, SMIS with its state ratios, arm means and per-day DR (with $\hat q$ fixed, 14.1) are recomputed in full. FQE and the surrogate index keep their fitted models and resample only the users whose predictions they average, which leaves fitting noise out, as for DM in 14.1. FQE on E1 keeps this interval, since a refit there costs 28 fits per target, so its coverage is expected to fall short, and a *not validated* for under-coverage alone is read first as this cause. At the reference, FQE-week instead gets $\hat D_X \pm 1.96$ times the standard deviation of $\hat D_X$ over 50 refits on resampled users. The surrogate model is fitted once per setting and shared by its logs, so its error is common to them and appears in the bias, not in the intervals.

**Settings and seeds.** World seed 10,100 and no profile misspecification ($\Delta = \xi = 0$ in 12.5). Eight settings: the no-carryover control of 14.3; the reference (11.5, with annoyance elasticity $\epsilon_v = 0.05$ and fatigue half-life $h_f = 7$ days); $\epsilon_v$ in {0, 0.025, 0.075, 0.1}; and $h_f$ in {3, 14} days, the others at the reference. Log seeds 5,001 to 5,050 (E1), 6,001 to 6,050 (E2) and 7,001 to 7,050 (E3) at the reference, and the first 10 of each elsewhere; none was used before. The state controls run on the first 10 log seeds at the reference and at the two fatigue half-life settings.

**Measures**, per setting, design, estimator, state and $D_X$:
- *Bias*: the mean of $\hat D_X$ over log seeds minus the truth, with a 95% interval whose variance adds the variance of the estimates over log seeds, divided by their number, and the truth's (as 14.3); RMSE; the mean width of the per-log intervals; *coverage*, the share of logs whose interval contains the truth's point value, with a Wilson 95% interval.
- *Validated*, as 14.4: the bias interval contains 0 and, at the reference (50 logs), the Wilson interval of coverage contains 0.95; at the other settings (10 logs) the bias interval alone decides, as in 14.6. Otherwise *not validated*, with the reason (bias, under-coverage or over-coverage).
- *Direction*: the mean of $\hat D_X$ over log seeds with a 95% t interval, against the truth: *correct* if both intervals exclude 0 with the same sign, *reversed* if with opposite signs, otherwise *not resolved*.
- *One-log separation*: the share of logs whose $\hat D_X$ lies on the truth's side of 0 by more than 1.96 standard deviations of $\hat D_X$ over log seeds. The spread over logs includes fitting noise, so FQE and the surrogate index are measured on equal terms with the rest; the measure asks whether one log, with an interval of the right width, would show the truth's sign.
- *Label*, in this order: *reverses* if the direction is reversed; *recovers the ordering* if validated, the direction is correct and separation is at least 0.8; *validated, does not separate* if validated otherwise; otherwise *not validated*, with the reason and the direction. Against a truth without a sign, the label is *validated* or *not validated*, with the share of logs whose interval excludes 0.

**Decision rules.**
- *Implementation check*, read first: PDIS-week and arm means are unbiased by construction. Their bias intervals for $D_N$, $D_{T½}$ and $D_{T2}$ in the control and at the reference (12 intervals) are taken at level $1 - 0.05/12$, so a correct implementation fails the check with probability at most 0.05. If any of them excludes 0, no result of this section is interpreted; a bug found afterwards is fixed under a new decision, the whole section is rerun on log and truth seeds not used before, and both runs are reported.
- *Primary results*: the labels at the reference with S0 for $D_N$ and $D_{T2}$ of SMIS and FQE on E1, of PDIS-week, SMIS-week and FQE-week on E2, and of arm means on E3: 12 labels. A design *recovers the ordering* if one of its primary estimators recovers both $D_N$ and $D_{T2}$; otherwise its labels are reported as they are. Everything else is secondary. No Holm correction: these are validation verdicts, as in 14.4.
- *State reading*, fixed now: at a setting, an estimator *depends on knowing the simulator's memory* if with S-oracle its bias interval contains 0 and its direction is correct, and with none of S0, S-half and S-double. It is read at the reference and at the two fatigue half-life settings, where the 7-day window of S0 is near and far from the simulator's memory.
- Descriptive: the half-width of the arm-mean interval, projected to all 27,285 users by the square root of the ratio of users.
- *Expectation*, stated before any run: on E1 no estimator recovers $D_N$ or $D_{T2}$: PDIS loses its effective size, SMIS loses mass and FQE extrapolates toward the logged volume. On E2, PDIS-week is unbiased and too wide to separate, SMIS-week is wide, and FQE-week is narrow and shrunk toward 0. On E3, arm means are unbiased and, at 5,000 users, too wide to separate $D_N$ or $D_{T2}$ from 0; the surrogate index loses the sign of $D_N$. So no design is expected to recover the ordering at this sample size, which is itself a finding.

**References.**
- Precup, D., Sutton, R. S., Singh, S. (2000). Eligibility Traces for Off-Policy Policy Evaluation. *ICML 2000*.
- Xie, T., Ma, Y., Wang, Y.-X. (2019). Towards Optimal Off-Policy Evaluation for Reinforcement Learning with Marginalized Importance Sampling. *NeurIPS 2019*. https://arxiv.org/abs/1906.03393
- Le, H. M., Voloshin, C., Yue, Y. (2019). Batch Policy Learning under Constraints. *ICML 2019*. https://arxiv.org/abs/1903.08738
- Athey, S., Chetty, R., Imbens, G. W., Kang, H. (2019). The Surrogate Index: Combining Short-Term Proxies to Estimate Long-Term Treatment Effects More Rapidly and Precisely. NBER Working Paper 26463. https://doi.org/10.3386/w26463
- Yuan et al. (2022; references of Section 11) use state-marginalized weighting, with a reduced and binned state, to evaluate LinkedIn notification policies offline (Sections IV-B and V-B in the numbering of arXiv:2202.03867).

**Code.** `ope/horizon.py` (`python -m push_lab.ope.horizon`, writes `results/ope_horizon.json`; per-log estimates under `results/runs/ope_horizon/`, ignored). **Tests**, each able to fail for the reason it names:
- on a small tabular chain whose value is known exactly and whose reward depends on an earlier action: the mean of PDIS over 200 seeds lies within 3 standard errors of the value; SMIS and FQE with the chain's true state lie within 0.01 of it, and SMIS with a state that omits the carried-over variable does not;
- with the target equal to the logging policy, every PDIS weight and SMIS ratio is 1 and the SMIS mass is 1; the mass falls below 1 when the target takes, in some state, an action the logs never take there;
- E2 draws a new arm each week and E3 one per user, with shares within 4 binomial standard deviations of 1/4; a user whose four E2 arms are all X receives the same sends as X on the same run seed;
- the truth uses the same run seeds for every target, and the control's exact values equal those of 14.3;
- the implementation check fails on a planted bias in the arm means;
- fixed seeds give identical results.

---

## 15. Duolingo notification logs

Pre-registered in D067. Tier A (SPEC Section 5, as changed by D067): randomized real data, here logs of push notifications; see "Tier" below.

**Problem.** The only public logs of a real recurring notification system with randomized choices: practice reminders whose template was drawn uniformly from the eligible ones (Yancey and Settles 2020, Section 3.1). Three questions:
- DL1: do the paper's offline results (its Tables 5 to 7) replicate with the estimators of 14.1?
- DL2: how does 2-hour completion depend on the days since a template was last sent to the user, and do the paper's half-life $h = 15$ days, which its Section 3.1.2 says was guessed, and its recency weight $\gamma = 0.017$ fit these data?
- DL3: what are the offline values of the project's template policies RD, D0 and U (13.4, D037) on these logs?

**Data.** Harvard Dataverse doi:10.7910/DVN/23ZWVI, version 1.0, CC BY-NC 4.0: six tar.gz files, three for training and three for test (9,348,915,292 bytes), with the MD5 checksums Dataverse publishes pinned in `sources.py`. Each archive holds Parquet data; every Parquet member is converted, whatever their number. Columns (the dataset's readme): `datetime` (days since the start of the log), `ui_language`, `eligible_templates` (letters A to L), `history` (template and days before; over the prior 30 days, per the paper's Section 3.1), `selected_template`, `session_end_completed` (a session completed within 2 hours: the reward). There is no user id: the schema of training part 1, read on 2026-11-14, has these six columns only, and the schema of every part is checked at conversion. The split is the one the files give, the paper's (15 training and 19 test days in the paper; 87,665,839 and 114,486,159 rows in the readme), and it is not changed. A round $t$ is a row: eligible set $A_t$, logged template $a_t$ with $b_t = 1/|A_t|$, reward $r_t$, language $\ell_t$ and, for each template $a$, its recency $d_{a,t}$, the smallest days-before of $a$ in the history ($\infty$ if absent). A *day* is the integer part of `datetime`.

**Logging check**, computed first, from the eligible sets and the selected templates only: for each template $a$, the ratio of the rounds that selected it to its expected count $\sum_{t:\, a \in A_t} 1/|A_t|$, over all rows and per eligible-set size, with conservative intervals (below). The logs are taken as uniform unless the conservative interval of some template's ratio over all rows lies wholly outside 0.995 to 1.005; a departure of that size would move an IPS value by about as much. If they are not uniform, no result of this section is interpreted, and the ratios are reported.

**Dependence and intervals.** The rows of one user cannot be linked, so they cannot be resampled together. Two bounds take the place of user resampling:
- Within a day: $j_t$ is the number of history entries that fell earlier on the same day as round $t$ (days-before smaller than the fractional part of `datetime`). A user with $k$ rows in a day contributes $j$ values that sum to $k(k-1)/2$, so with $\bar j_d$ the mean of $j_t$ on day $d$, $1 + 2\bar j_d$ is the variance inflation of a day's mean when a user's rows in it are perfectly correlated and of equal variance, for any number of rows per user. Standard errors within day $d$ are multiplied by $\sqrt{1 + 2\bar j_d}$. Where the rows' variances differ, as for IPS terms whose weight grows with $|A_t|$, the factor is an approximation and can understate the inflation; this is a limit of every interval in this section, reported with $\bar j_d$.
- Across days: an estimate $\hat\theta$, a mean or a smooth function of means, is linearized, each row getting its influence $\psi_t$ (delta method), and $SE_d$ is the standard error of the day-$d$ mean of $\psi$, inflated as above. With $n_d$ rows on day $d$ and $N$ in the period, the *conservative* standard error $\sum_d (n_d/N)\, SE_d$ holds for any correlation between days, such as a user's rows on different days, and the *independent-days* one is $\sqrt{\sum_d (n_d/N)^2 SE_d^2}$.

Both 95% intervals, $\hat\theta \pm 1.96\, SE$, are reported, and decisions use the conservative one, which is conservative across days only. It is wider by up to the square root of the number of days, about 4.4 on the 19 test days; this is the price of having no user id. Point estimates use all rows of the period.

**DL1 Replication.**
- Arm scores, from all training rounds as in the paper's offline setup (its Sections 2 and 3.1; the training days lie within its one to five weeks of arm history, D037): for arm $a$, over training rounds with $a \in A_t$ and $|A_t| > 1$ (the threshold $\theta = 0.005$ of 13.4 excludes only $b_t = 1$), $\bar\mu^+_a$ and $\bar\mu^-_a$ are the weighted means of 13.4 (weight $1/b_t$ on rounds that chose $a$, $1/(1 - b_t)$ on the others) without shrinkage toward a prior ($m = 0$, as in the paper's offline setup), and $\hat s_a = (\bar\mu^+_a - \bar\mu^-_a)/\bar\mu^-_a$. An arm with no round on either side, or with $\bar\mu^-_a = 0$, scores 0. Arms are templates (*Template*) or template and language pairs (*Template+UI*).
- Policies on the test rounds, each a distribution over $A_t$: *Baseline*, uniform; *Template* and *Template+UI*, the argmax of $\hat s_a$, ties to the earliest letter; *Reuse Last Template*, the eligible template with the smallest recency, with ties and rounds where no eligible template is in the history uniform (the paper gives neither rule); *Template+UI with recency penalty*, the argmax of $\hat s_a - \gamma\, 0.5^{d_{a,t}/h}$ with $\gamma = 0.017$, $h = 15$ and no penalty for a template not in the history, and its softmax over $A_t$, $\pi(a) \propto \exp\big((\hat s_a - \gamma\, 0.5^{d_{a,t}/h})/\tau\big)$, with $\tau$ in {0.02, 0.01, 0.005, 0.0025} (Table 7).
- Estimators of 14.1 on the test rounds: IPS (the paper's, primary) and SNIPS on every round; DM and DR on a random 10% of test rounds (stream purpose 10), with IPS on the same rounds beside them. $\hat q(x, a)$ is a LightGBM classifier (base model of Section 8) fitted on a random 5% of training rounds (purpose 10), on language, template, $|A_t|$, the template's recency, the time of day (the fractional part of `datetime`), the days since the previous notification and the history length. Training and test days do not overlap, so no cross-fitting is needed.
- Known before this registration, from the paper: IPS averages Baseline 0.1295, Template 0.1311 (+1.2%), Template+UI 0.1318 (+1.8%) (Table 5, "±0.00015"); Reuse Last 0.1289 (−0.5%) and Template+UI with recency penalty 0.1320 (+1.9%) (Table 6); softmax $\tau$ = 0.02, 0.01, 0.005, 0.0025 and argmax 0.1306, 0.1311, 0.1316, 0.1319 and 0.1320 (Table 7); $\gamma$ near 0.017 maximizes the average reward given $h = 15$ (Figure 5).
- Checks: the IPS of Baseline equals the mean test reward exactly, since every weight is 1; if it does not, the code is wrong and nothing is reported until it is fixed. If the mean test reward differs from the paper's 0.1295 by more than its rounding (0.00005), every DL1 row carries the note that the test data differ from the paper's.
- Decision rule: for each of the eight policies other than Baseline, the lift $L = \hat V_{\text{IPS}}(\pi)/\bar r - 1$, with $\bar r$ the mean test reward on the same rounds, has a conservative 95% interval. A row is *replicated* if the paper's lift lies inside that interval and *differs* otherwise, with the difference; the paper's lift is its printed percentage or, where it prints only a level, that level over 0.1295 minus 1. Levels are reported beside, without a label. DL1 is answered *replicated* if all eight rows are; otherwise the rows that differ are named. SNIPS, DM and DR are reported beside IPS with the inconclusive flag of 14.1.

**DL2 Recency.**
- Model: if completion follows $P(r_t = 1 \mid t, a) = \mu_t\, e^{u_{a,t}}$, with $\mu_t$ anything common to the templates of round $t$ (user, language, time, history) and $u_{a,t}$ the template's own term, then, because the choice is uniform, a completed round chose $a$ with probability $e^{u_{a,t}} / \sum_{b \in A_t} e^{u_{b,t}}$, and $\mu_t$ cancels. Each round thus compares its eligible templates on the same user at the same time, each with its own recency. The fits use the completed rounds with $|A_t| > 1$ of all training and test rows, by maximum likelihood (`scipy.optimize.minimize`, L-BFGS-B), with $c_a$ one parameter per template pooled over languages and $c_A = 0$. Each round's score, multiplied by the inverse Hessian, is its influence on the parameters, and standard errors follow as in "Dependence and intervals". The model assumes that a template's effect is a fixed multiple of completion within every round.
- Curve (descriptive): $u_{a,t} = c_a + \beta_{k(a,t)}$, with $k$ the recency bin of $a$ in round $t$ (days before: [0, 1.5], (1.5, 2.5], (2.5, 3.5], (3.5, 5], (5, 7], (7, 10], (10, 14], (14, 21], (21, 30], and not in the history, where $\beta = 0$); $e^{\beta_k} - 1$ is the relative change in 2-hour completion when the template was last sent in bin $k$. A bin no eligible template falls in is left out.
- The paper's form: $u_{a,t} = c_a - \gamma\, 0.5^{d_{a,t}/h}$, with no penalty for a template not in the history, from $c = 0$, $\gamma = 0.017$ and $h = 15$, with $h$ bounded to [0.25, 365] days and $\gamma$ free. To first order $e^{u} \approx 1 + c_a - \gamma\, 0.5^{d/h}$, the paper's scale of relative lift. The interval of $\hat h$ is formed on $\log h$.
- Reading, fixed now, from the conservative intervals:
  - $\gamma$: if the interval of $\hat\gamma$ contains 0, *decay not detected*, and $h$ is not read. If it lies below 0, *a recent showing raises completion*, and $h$ is not read. If it lies above 0 with a half-width above 0.0085 (half the paper's value), *$\gamma$ not determined*; otherwise $\gamma = 0.017$ is *consistent with these data* if inside the interval and *not consistent* if outside.
  - $h$, when $\hat\gamma$ lies above 0: if the fit stops at a bound or the interval's upper end exceeds 4 times its lower end, *$h$ not determined*; otherwise $h = 15$ is *consistent* if inside the interval and *not consistent* if outside.
  - $\hat\gamma$ measures how much a recent showing lowers a template's completion against the other templates of the same round. The paper's $\gamma$ is a policy weight chosen by offline search, which its footnote 8 says may be underestimated, so *consistent* means that the data show a penalty of that size, not that 0.017 is the best weight for a policy.
- Secondary, the paper's own criterion (Figure 5): test-round IPS of the argmax of $\hat s_a - \gamma\, 0.5^{d_{a,t}/h}$ with Template+UI scores, over $\gamma$ in {0, 0.005, 0.01, 0.017, 0.03, 0.05, 0.1} and $h$ in {1, 3, 7, 15, 30}, each as a paired difference against (0.017, 15); descriptive.
- Known: Section 3.1.2 says $h = 15$ was guessed from earlier A/B tests and $\gamma$ grid-searched given it; footnote 8 says $\gamma$ may be underestimated and that production A/B tests raising it "even to as much as 3.4" did not significantly impact business metrics. METHODS 11.2 uses these values as the simulator's reference. In the simulator, the registered label of the recency penalty (B2, RD against D0, D040) is "depends on the setting", read there as no detectable effect on average.

**DL3 Project policies.**
- Policies (13.4), each a distribution over $A_t$: *U*, uniform; *RD*, the recovering difference softmax, $\pi(a) \propto \exp\big((\hat s_a - \gamma_b\, 0.5^{d_{a,t}/h_b})/\tau\big)$, with both means of each arm shrunk toward its mean reward by the prior strength $m$; *D0*, RD without the penalty ($\gamma_b = 0$). Fixed values of 13.4: $\gamma_b = 0.017$, $h_b = 15$ days, $\tau = 0.005$, $\theta = 0.005$, and $m$ by its method of moments, computed once from the training rounds (13.4 recomputes it each day). Arms are the 12 templates pooled over languages, and scores are computed once from the training rounds as in DL1 but with this shrinkage, so DL1 and DL3 scores differ.
- Estimators: IPS (primary), SNIPS, and DR with the $\hat q$ and the 10% sample of DL1. Comparisons in 2-hour completion per round, on the same test rounds: DL3a, RD − U, and DL3b, RD − D0. Each is two-sided at level 0.025 (Bonferroni over the two, as 13.5), with the conservative standard error and a normal p-value: *RD better* if the difference is positive and rejected, *RD worse* if negative and rejected, *no detectable difference* otherwise.
- Secondary: RD with the paper's $\tau = 0.0025$; the paper's best policy (Template+UI with recency penalty) for reference.
- Expected before any run: RD − U positive and below 0.0021, the gain over Baseline of the paper's softmax at $\tau = 0.005$ with Template+UI scores (Table 7: 0.1316 against 0.1295), since pooled templates did worse in Table 5; RD − D0 near the 0.0002 the paper's recency penalty adds at argmax (Table 6: 0.1320 against 0.1318).

**Tier.** METHODS 14 gives Tier B to off-policy estimates only after their estimator passes a check against a known answer on real data. These logs are a randomization by design: each round's template was drawn uniformly from its eligible set, with probabilities known exactly and checked in the data (logging check above). A policy's value for one round is then a randomized comparison, the computation by which Section 10 scores targeting rules on randomized trials (Tier A), and needs no estimator validated elsewhere; so the DL results are Tier A, limited to the value of one notification under a template policy given the logged histories. IPS on the uniform logs of OBD is the same kind of comparison, and D046 reads its ratios as Tier A results about the estimators, not policy values: the estimate was compared with the click rate of the deployed BTS, which was not the fixed-prior target, so the shortfall on the Men's campaign may come from the estimator or from that mismatch; two other campaigns show none (D065). DL1 and DL3 name this check among their limits. Like every Tier A result, the DL results do not cover a policy as deployed: its own choices would change later histories, for RD the recency of its favourite templates, which these logs cannot show (the paper's Section 3.1.2), so they say nothing about long-run or deployed values, or about fatigue from volume. SPEC Section 5 changes with D067: its Tier A row gains these logs, and push outside them, volume fatigue and long-term effects stay outside Tier A.

**Code.** `data/duolingo.py` (conversion), `ope/duolingo.py` (`python -m push_lab.ope.duolingo`, writes `results/duolingo.json`). **Tests**, on a synthetic tar.gz with the same schema:
- conversion handles several Parquet members, computes each template's recency and $j_t$ from the history, and refuses a schema with another column and a member path outside the target folder;
- the logging check passes on uniform synthetic choices and fails when one template is chosen 2% more often than uniform;
- IPS of the uniform policy equals the mean reward;
- with $\gamma = 0.05$ and $h = 7$ planted under the model of DL2 in 2,000,000 synthetic rounds whose $\mu_t$ varies with the recency of the round's templates, the conservative 95% intervals of the fit contain both; with no effect planted, the interval of $\hat\gamma$ contains 0;
- the conservative standard error is at least the independent-days one and equals the single-day one for one day; the within-day factor is 1 when every $j_t$ is 0 and equals the inflation of hand-computed cases with two and three rows of equal variance from one user;
- arm scores match a hand-computed two-arm example.

---

## 16. Contextual template policy on the Duolingo logs

Pre-registered in D083. Tier A, with the limits of METHODS 15 ("Tier"): the logs of Section 15, and the value of one notification given the logged histories.

### 16.1 Policy

**Problem.** The paper's best offline policy, *PB* (Template+UI with recency penalty, argmax; DL1 of 15), scores each template within each language and subtracts a penalty for recent showings; it reads nothing else about the round. The paper's Section 3.1.1 names contextual bandits as future work. The question is whether a policy that also reads the time of day, the eligible-set size and the history length has room above PB on these logs.

**P1, a conditional logit.** Under the model of DL2, $P(r_t = 1 \mid t, a) = \mu_t\, e^{u_{a,t}}$, a completed round chose $a$ with probability $e^{u_{a,t}} / \sum_{b \in A_t} e^{u_{b,t}}$ and $\mu_t$, the user's completion rate at that time, cancels. P1 takes
$$u_{a,t} = c_{\ell_t, a} + \beta_a \cdot z_t - 0.017 \cdot 0.5^{d_{a,t}/15},$$
with $c_{\ell,a}$ a template-by-language term, $z_t$ the round's context (indicators of five of six four-hour bins of the time of day, the first bin the reference; $\log |A_t|$; $\log(1 + \text{history length})$), $\beta_a$ the template's response to it, and PB's penalty with PB's values as a fixed offset. The earliest template that occurs is the reference, with $c = 0$ and $\beta = 0$ in every language, and a template that never occurs has no term (as D077). The fit maximizes the conditional likelihood of the completed rounds with $|A_t| > 1$ plus normal priors of standard deviation 0.1 on every $c$ and $\beta$, which keep a rare language-template pair finite (L-BFGS-B, `scipy.optimize.minimize`); the likelihood is concave, so the optimum does not depend on the start. If the largest gradient over the free parameters, on the scale of the mean log-likelihood, exceeds $10^{-4}$ at the end, the fit did not reach its optimum and the pilot stops without a result; L-BFGS-B can report a failed line search at the limit of the float32 arithmetic of the likelihood, so its own flag is reported, not read. In round $t$ P1 takes the eligible template with the largest $\hat u_{a,t}$; among templates tied at the largest value, PB's choice if it is one of them and otherwise the earliest letter.

**The first candidate.** The plan of this pilot named first the argmax of the outcome model $\hat q$ of 15, the direct method as `QLearner` in Open Bandit Pipeline (Saito et al. 2021), with the same tie rule. It fell short in the known-answer check below (D083), before any data were downloaded, and is not run on the logs.

**PB.** As 15 implements it: the argmax of $\hat s_{a,\ell} - 0.017 \cdot 0.5^{d_{a,t}/15}$ with Template+UI scores $\hat s_{a,\ell}$, ties to the earliest letter, the scores computed from every round of days 0 to 9 (16.2).

### 16.2 Pilot on the training days

**Data.** The three training archives only. `download --only duolingo --train-only` fetches them and the readme; `prepare --only duolingo --train-only` converts them, checks the readme's training row count and writes a conversion report that holds the training split only. No test archive is fetched, opened or read: the pilot stops on a report with a test split, on a training time of 15 days or later in the report, and on such a row in the files. D080 read the test days once; the pilot reads none.

**Split.** Days 0 to 9 (integer part of `datetime` below 10) fit; days 10 to 14 compare. No row of days 10 to 14 enters P1 or PB's scores.

**Fit.** PB's Template+UI sums from every round of days 0 to 9; P1 from every completed round of days 0 to 9 with more than one eligible template.

**Comparison.** On every round of days 10 to 14, IPS with weight $w_t = \mathbb{1}[a_t = \pi(t)]\, |A_t|$ for each argmax policy, and P1 − PB as the difference of the two IPS means on the same rounds, a paired difference, with its conservative 95% interval as in 15 ("Dependence and intervals").

**Decision rule, fixed before the download.** The pilot *passes* if P1 − PB is at least +0.0005 and the lower end of its conservative interval is above 0.
- Pass: S1 registers P1, fitted under the same rules on all 15 training days, in a Section 16.3 written before S1 reads a test row.
- Fail: the work stops, D084 records the negative result, and S1 does not start.
- D084 records the result either way.

**Reported, not read.** SNIPS of P1 and PB and their difference; P1 − U and PB − U by IPS; the shares of rounds where P1 and PB differ and where P1's utilities tie at the top; the largest $\bar j_d$; the fit's stop message and largest gradient; and a forecast of S1's power, $\Phi(\hat d / SE - 1.96)$ with the pilot's difference $\hat d$ and conservative standard error $SE$, the probability that an interval as wide lies above 0 when the true difference is $\hat d$. S1's interval is expected about as wide, since the conservative standard error is a weighted mean of daily ones and does not shrink with more days.

**Checks.** IPS of U equals the mean reward of days 10 to 14 exactly (as DL1); the logging check of 15 on the training rows. If either fails, nothing is read.

**Known-answer check, before any download.** Synthetic worlds at the real sizes test whether a candidate finds a gain that exists and invents none that does not:
- World: $P(r_t = 1 \mid a) = \mu_t\, e^{u_{a,t}}$. $\mu_t$, shared by the templates of a round, rises with the history length, is higher within a day of the previous notification and varies with the time of day and the language (mean completion about 0.12). $u_{a,t} = c_{\ell,a} - 0.013 \cdot 0.5^{d_{a,t}/10.9} + \delta \sin(2\pi(\text{time} - \phi_a))$: template-by-language effects (standard deviations 0.012 across templates and 0.008 within languages, about the spread of the scores in D080), the penalty D080 measured (DL2), and a planted template-by-time interaction, smooth in the time of day, with phases $\phi_a$. Eight languages; eligible sets of 1, 2, 3, 4, 9 or 10 templates as in the logs, with assumed shares; I never eligible and C only alone (D080).
- Planted worlds: $\delta$ is set by bisection so that the oracle, the argmax of the true $u_{a,t}$, beats PB with its infinite-sample scores by 0.0010 in true value. Null worlds: $\delta = 0$.
- Each world: PB's scores and the candidate from 58.4 million rounds of days 0 to 9 ($\hat q$ from their 10% sample), true values of the candidate, PB and the oracle on 2 million rounds of days 10 to 14, computed from the world's probabilities without reward noise.
- A candidate passes if its true gain over PB is at least 0.0007 in each of 3 planted worlds and at most 0.0001 in each of 2 null worlds, and the IPS comparison on 29.2 million rounds of the first planted world, computed by the pilot's code, has a conservative interval that covers that world's true gain on the same rounds. If P1 failed too, the pilot would stop before any download.

**Time.** The committed code is timed on 8 million synthetic rows and scaled to the readme's training rows (as D071); D083 records the projection. The pilot counts the conversion's seconds first and stops at 1.5 times the projection, also at each evaluation of the likelihood (as D074).

**Code.** `ope/duolingo_pilot.py` (`python -m push_lab.ope.duolingo_pilot`, writes `results/runs/duolingo_pilot/pilot.json`, not committed; on 3 worker processes by default; `--synthetic cl` and `--synthetic q` write the known-answer checks of P1 and of the first candidate beside it). **Tests:**
- in synthetic logs whose days 10 to 14 carry the opposite template-by-time interaction, strong enough to win a fit on all days, P1 fitted by the pilot's first pass picks the templates of days 0 to 9;
- the train-only download requests exactly four files; the train-only conversion leaves an unreadable test archive unopened and writes a report with the training split only; the pilot stops on a test split and on a time of 15 days or later, in the report or in the rows;
- IPS, SNIPS and the paired difference match a hand-computed six-round case with set sizes 1, 2 and 3, and IPS of U equals the mean reward;
- with utilities that tie exactly, P1 takes PB's choice; the fit refuses rounds not sorted by language, which its gradient needs, and the pilot stops on a fit short of its optimum;
- in a planted world of 200,000 rounds, P1 beats PB in true value;
- 0.0005 with a lower end of 0.00001 passes, 0.00049 or a lower end of 0 fails;
- the first pass does not depend on the batch size, the pilot runs on a converted synthetic archive, and the known-answer check runs at a small size for both candidates.

---

## 17. Fine-ranker variants after C2

Pre-registered in D085. Tier A: click GAUC on the evaluation half of the random exposures, as Section 6.

**Problem.** C2 found the fused fine ranker 5.3 points of click GAUC below the two-tower score it refines (0.545 against 0.598, D020). D020 names two candidate causes and runs neither remedy. Its review refit without the tower score (0.544) shows that the score adds nothing on its evaluation scale, and does not show what it would add on the scale the ranker was trained on. *Scale:* the tower is refitted at each cutoff, and on the same standard-log rows its score has median −0.03 with the $c_1$ tower and −0.40 with the $c_2$ tower; the 95th percentile of the score on the evaluation rows (−0.388) lies below the 5th percentile on the ranker's training rows (−0.220). Counts are rescaled per day (Section 1); the score is not. *Exposure bias:* the smoothed rates are learned on impressions the production recommender chose, with 53% clicks against 17.7% on random exposures; alone on the random exposures the item, user × author and user × tag rates score 0.500 to 0.524, the user's own rates are constant within a user, and in each head's top-10 gains the rates have at least 18 times the gain of the impressions per day and the popularity rank (`ranking.json`). Two questions:
- C2-V1: with the tower score normalized per cutoff, does the fused ranker rank random exposures better than, as well as or worse than the two-tower score?
- C2-V2: and with the six smoothed rates also removed?

**Normalization.** At cutoff $c$, with the tower of Section 3 fitted at $c$, $m_c$ and $s_c$ are the mean and standard deviation of $s(u, i)$ over every pair of a user in the user table and a catalog item. The pairs are the same at both cutoffs and carry no label or date, so $m_c$ and $s_c$ move only with the tower. With $n$ users, $m$ items, $\bar f$ and $\bar g$ the mean user and item vectors, $S_f = \frac{1}{n} \sum_u f(x_u) f(x_u)^\top$ and $S_g = \frac{1}{m} \sum_i g(x_i) g(x_i)^\top$:
$$m_c = \bar f^\top \bar g, \qquad s_c^2 = \operatorname{tr}(S_f S_g) - m_c^2 .$$
The feature $(s(u, i) - m_c)/s_c$, in float64 from the float32 score, replaces $s(u, i)$: at $c_1$ on the training and validation rows, at $c_2$ on the evaluation rows. The map is increasing within a cutoff, so the two-tower score's own GAUC does not change.

**Variants.** One tower per cutoff, fitted as in Section 3 and in the order of `rank.evaluate` ($c_2$ first), serves T and every variant. Label rows, hyperparameters, early stopping, seeds, both heads and $w = 0.5$ are those of Section 5.
- V0: the fine ranker of Section 5, refitted in the same run.
- V1: V0 with the normalized tower score.
- V2: V1 without the six smoothed rates of Section 5: the user's click and long-view rates, the item's click and long-view rates, and the user's click rates on the item's author and first tag. Counts per day, the popularity rank and every other feature stay.
- T: the two-tower score of the same run. The tower is refitted in every run and fits differently across machines (D053), so V1 and V2 are compared with this T, not with the committed 0.598.

**Comparisons.** Per-user click GAUC on the evaluation half (Section 6), paired over the same 1,000 user resamples (seed 0) as C1 and C2:

| Id | Comparison | Metric |
|---|---|---|
| C2-V1 | V1 against T | GAUC (click) |
| C2-V2 | V2 against T | GAUC (click) |

Holm's procedure across the two at family-wise level 0.05; C1 and C2 stand as registered. A comparison is *better* if its difference is positive and rejected, *worse* if negative and rejected, and *no detectable difference* otherwise.

**Readings, fixed now.**
- C2-V1 better: with its score input normalized per cutoff, the fine ranker refines the two-tower score on random exposures, so C2's reversal came from the score's scale.
- C2-V1 no detectable difference: the normalization removes the deficit, and the ranker adds nothing detectable.
- C2-V1 worse: this normalization does not remove the reversal.
- C2-V2: the same three readings for the normalization together with removing the rates. If C2-V1 is worse and C2-V2 is not, the smoothed rates carry what remains of the reversal. If C2-V1 is not worse and C2-V2 is worse, the normalized ranker needs the smoothed rates to keep up with T. If both are worse, D020's lesson stands with both named causes tested: a ranker fitted on logged impressions ranks random candidates worse than the retrieval score it refines.

**Expected before any run:** both worse. On the ranker's own validation rows the tower score alone scores 0.515 (D020), so the trees have little reason to weight it on any scale; without the rates, the strongest features left besides the tower score, among those scored alone on the random exposures, are the popularity rank (0.573) and the item's impressions per day (0.569); and the refits of D020's review (0.541, 0.544) and of D058 (0.554) stayed below T.

**Reported, not read.** V0 − T beside C2's committed values; V1 − V0 and V2 − V1 with intervals; for T, V0, V1 and V2, the impression-weighted click GAUC, the long-view GAUC and NDCG@5; $m_c$ and $s_c$ at both cutoffs; the quantiles of Section 1 for the normalized score on the training rows, the evaluation rows and the validation rows under both towers; each variant's best rounds and top-10 gains.

**Check.** T's per-user click AUC equals that of the normalized score for every evaluation user; if not, the code is wrong, the run stops before writing its file and nothing is read.

**Run.** Once, at a commit on origin/main that contains this section, on 4 threads; the results record the commit. A run that ends before writing its file has read nothing.

**Code.** `rank/features.py` (the normalization, off by default, so `rank.evaluate` is unchanged), `rank/fine.py` (a fit without given features), `rank/variants.py` (`python -m push_lab.rank.variants`, writes `results/ranking_variants.json`). **Tests:**
- $m_c$ and $s_c$ equal a brute-force mean and standard deviation over a 50 × 40 grid;
- with stub towers whose scores are $a\,s + b$ ($a > 0$) of one tower's, with different $a$ and $b$ at the two cutoffs, the normalized features and the fine ranker's predictions equal those with $a = 1$, $b = 0$;
- the per-user AUC of the normalized score equals the raw one; a pair's normalized value does not depend on the other pairs built with it; rows dated at or after the cutoff change nothing;
- V2's boosters hold V1's features without exactly the six rates;
- on synthetic fixtures, V0 and T equal those of `rank.evaluate` per user, and with clicks planted on even items in the standard logs and for evaluation-half users, odd for the simulator half, the GAUC of V0, V1 and V2 exceeds 0.95 and C2-V1 and C2-V2 equal the differences of their GAUC from T's;
- labels and Holm decisions match hand-computed cases, and the check stops on a changed AUC.
