"""Contextual template policy on the Duolingo logs: the pilot on the training days (METHODS 16,
D083).

``python -m push_lab.ope.duolingo_pilot`` reads a training-only conversion of
``data/processed/duolingo`` (``prepare --only duolingo --train-only``), fits on days 0 to 9 and
compares two policies on days 10 to 14 by IPS: P1, the eligible template with the largest
utility under a conditional logit fitted on the completed rounds, ties to PB's choice, and PB,
the paper's best policy (Template+UI with recency penalty, argmax). It writes
``results/runs/duolingo_pilot/pilot.json``. The run refuses a conversion with a test split or a
time of 15 days or later, so no test row is read.

``--synthetic cl`` runs the known-answer check of METHODS 16.2 in planted worlds and writes
``synthetic-cl.json`` beside it; ``--synthetic q`` checks the argmax of the outcome model q of
METHODS 15, the first candidate, which failed it (D083).
"""

import argparse
import json
import multiprocessing as mp
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.stats import norm

from push_lab.data import duolingo, paths
from push_lab.ope import duolingo as dl
from push_lab.ope.duolingo import DayMoments, Rounds
from push_lab.runtime import Deadline, code_commit, one_thread_per_process, write_json
from push_lab.sim.world import DUOLINGO_PILOT_STREAM, stream

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

K = dl.K
# Days 0 to 9 fit q and PB's scores; days 10 to 14 compare the policies
FIT_DAYS = 10
# Every training time is earlier (D080: 0 to 14.99999); a later one would be a test row
TRAIN_END = 15.0
# The sample of q in the known-answer check: 10% of the rounds of days 0 to 9
SAMPLE_SHARE = 0.10
THRESHOLD = 0.0005
# Rows per batch read from a row group
BATCH = 100_000
RUN_DIR = Path("runs") / "duolingo_pilot"
PILOT_FILE = "pilot.json"
# Per row: reward, then the IPS terms w r of U, P1 and PB, then the weights w of P1 and PB
REWARD, U_TERM, P1_TERM, PB_TERM, P1_WEIGHT, PB_WEIGHT = range(6)


def pb_choice(r: Rounds, ui: FloatArray) -> IntArray:
    """PB as DL1 implements it: the argmax of the Template+UI score minus 0.017 0.5^(d/15),
    ties to the earliest letter. ``ui`` is [language * K + template]."""
    score = ui.reshape(-1, K)[r.language] - dl.penalty(r.recency, dl.GAMMA, dl.HALF_LIFE)
    out: IntArray = dl.argmax_policy(r, score).argmax(axis=1)
    return out


def p1_choice(q: FloatArray, eligible: BoolArray, pb: IntArray) -> tuple[IntArray, BoolArray]:
    """P1: the eligible template with the largest q; among tied templates PB's choice if it is
    one of them, else the earliest letter. Also returns the rows with a tie."""
    masked = np.where(eligible, q, -np.inf)
    tied = masked == masked.max(axis=1, keepdims=True)
    rows = np.arange(len(pb))
    out: IntArray = np.where(tied[rows, pb], pb, tied.argmax(axis=1))
    return out, tied.sum(axis=1) > 1


def outcome_matrix(r: Rounds, model: lgb.Booster) -> FloatArray:
    """q(x, a) for every eligible template [row, template], 0 elsewhere, on one thread: the
    workers fill the cores."""
    rows, cols = np.nonzero(r.eligible)
    out = np.zeros(r.eligible.shape)
    out[rows, cols] = model.predict(dl.features(r.take(rows), cols), num_threads=1)
    return out


def terms(r: Rounds, p1: IntArray, pb: IntArray) -> FloatArray:
    """Per row: reward, the IPS terms w r of U, P1 and PB, and the weights of P1 and PB, with
    w = pi(a_t) / b_t = 1[a_t = choice] |A_t| for P1 and PB and 1 for U."""
    y = r.reward
    w_u = dl.logged(r, dl.uniform_policy(r)) * r.size
    w_1 = (r.selected == p1) * r.size.astype(np.float64)
    w_b = (r.selected == pb) * r.size.astype(np.float64)
    return np.column_stack([y, w_u * y, w_1 * y, w_b * y, w_1, w_b])


@dataclass
class Counts:
    rows: int = 0
    differ: int = 0
    ties: int = 0

    def add(self, other: Counts) -> None:
        self.rows += other.rows
        self.differ += other.differ
        self.ties += other.ties


def evaluate(
    r: Rounds, q: FloatArray, ui: FloatArray, moments: DayMoments, counts: Counts
) -> tuple[IntArray, IntArray]:
    """Adds the terms of P1 and PB on ``r`` to ``moments`` and ``counts``; returns both
    choices."""
    pb = pb_choice(r, ui)
    p1, tie = p1_choice(q, r.eligible, pb)
    moments.add(r.day, terms(r, p1, pb), r.j)
    counts.add(Counts(len(r), int(np.sum(p1 != pb)), int(tie.sum())))
    return p1, pb


# Conditional logit, the registered candidate after the outcome model failed the known-answer
# check (METHODS 16.1, D083): the DL2 likelihood with template-by-language terms, PB's recency
# penalty as a fixed offset, and template-by-context terms
TIME_BINS = 6
# Context per round: time-of-day bins 1 to 5 (bin 0 is the reference), log |A_t| and
# log(1 + history length)
CONTEXT = TIME_BINS - 1 + 2
PRIOR_SD = 0.1
# A fit whose largest gradient over the free parameters, on the scale of the mean
# log-likelihood, exceeds this did not reach its optimum, and the pilot stops (D083)
MAX_GRADIENT = 1e-4
# Rounds per block of the likelihood
BLOCK = 500_000
Float32Array = npt.NDArray[np.float32]


def context(time_of_day: FloatArray, size: IntArray, length: IntArray) -> FloatArray:
    """The template-by-context features of each round [row, CONTEXT]."""
    b = np.minimum((time_of_day * TIME_BINS).astype(np.int64), TIME_BINS - 1)
    bins = b[:, None] == np.arange(1, TIME_BINS)
    return np.column_stack([bins, np.log(size), np.log1p(length)]).astype(np.float64)


def offset(r: Rounds) -> FloatArray:
    """PB's penalty, -0.017 0.5^(d/15), on eligible templates and -inf elsewhere."""
    out: FloatArray = np.where(r.eligible, -dl.penalty(r.recency, dl.GAMMA, dl.HALF_LIFE), -np.inf)
    return out


@dataclass(frozen=True)
class Choices:
    """Completed rounds with |A_t| > 1, sorted by language within a block: language, selected
    template, offset [row, template] and context [row, CONTEXT]."""

    language: npt.NDArray[np.int16]
    selected: npt.NDArray[np.int8]
    offset: Float32Array
    context: Float32Array

    @classmethod
    def of(cls, r: Rounds) -> Choices:
        completed = np.flatnonzero((r.reward == 1) & (r.size > 1))
        s = r.take(completed[np.argsort(r.language[completed], kind="stable")])
        return cls(
            s.language.astype(np.int16),
            s.selected.astype(np.int8),
            offset(s).astype(np.float32),
            context(s.time, s.size, s.length).astype(np.float32),
        )

    @classmethod
    def concat(cls, parts: Sequence[Choices]) -> Choices:
        fields = cls.__dataclass_fields__
        joined = [np.concatenate([getattr(p, f) for p in parts]) for f in fields]
        order = np.argsort(joined[0], kind="stable")
        return cls(*(a[order] for a in joined))

    def __len__(self) -> int:
        return len(self.selected)


class Blocks:
    """Completed rounds joined into blocks of about BLOCK rounds as they arrive, so that the
    likelihood loops over few large arrays and the rounds are never held twice."""

    def __init__(self) -> None:
        self.done: list[Choices] = []
        self.pending: list[Choices] = []

    def add(self, c: Choices) -> None:
        self.pending.append(c)
        if sum(map(len, self.pending)) >= BLOCK:
            self.done.append(Choices.concat(self.pending))
            self.pending = []

    def parts(self) -> list[Choices]:
        if self.pending:
            self.done.append(Choices.concat(self.pending))
            self.pending = []
        return self.done


@dataclass(frozen=True)
class Logit:
    """u_{a,t} = c_{l,a} + beta_a . context_t - 0.017 0.5^(d_{a,t} / 15)."""

    c: FloatArray  # [language, template]
    beta: FloatArray  # [template, CONTEXT]

    def utility(self, r: Rounds) -> FloatArray:
        out: FloatArray = (
            self.c[r.language]
            + context(r.time, r.size, r.length) @ self.beta.T
            - dl.penalty(r.recency, dl.GAMMA, dl.HALF_LIFE)
        )
        return out


def _block_terms(
    c: FloatArray, beta: FloatArray, b: Choices
) -> tuple[float, FloatArray, FloatArray]:
    """Log-likelihood of one block and its gradient in c and beta: float32 arithmetic, sums in
    float64."""
    language = b.language.astype(np.int64)
    if np.any(np.diff(language) < 0):
        raise ValueError("the rounds of a block must be sorted by language")
    u = c.astype(np.float32)[language] + b.context @ beta.T.astype(np.float32) + b.offset
    top = u.max(axis=1, keepdims=True)
    e = np.exp(u - top)
    total = e.sum(axis=1, keepdims=True)
    rows, chosen = np.arange(len(b)), b.selected.astype(np.int64)
    loglik = float(np.sum(u[rows, chosen] - top[:, 0] - np.log(total[:, 0]), dtype=np.float64))
    diff = -e / total
    diff[rows, chosen] += 1
    starts = np.r_[0, np.flatnonzero(np.diff(language)) + 1]
    grad_c = np.zeros_like(c)
    grad_c[language[starts]] = np.add.reduceat(diff, starts, axis=0, dtype=np.float64)
    grad_beta = diff.T.astype(np.float64) @ b.context.astype(np.float64)
    return loglik, grad_c, grad_beta


def fit_logit(
    parts: Sequence[Choices], languages: int, deadline: Deadline | None = None
) -> tuple[Logit, dict[str, Any]]:
    """Maximum a posteriori fit (L-BFGS-B) with normal priors of sd PRIOR_SD on every c and
    beta. The earliest template that occurs is the reference, with c = 0 and beta = 0 in every
    language, and a template that never occurs has no parameter (as D077)."""
    occurs = np.zeros(K, dtype=bool)
    rounds = 0
    for b in parts:
        occurs |= np.isfinite(b.offset).any(axis=0)
        rounds += len(b)
    free = occurs.copy()
    free[np.flatnonzero(occurs)[0]] = False
    n_c = languages * K
    fixed = (0.0, 0.0)
    bounds: list[tuple[float | None, float | None]] = [
        (None, None) if free[a] else fixed for _ in range(languages) for a in range(K)
    ]
    bounds += [(None, None) if free[a] else fixed for a in range(K) for _ in range(CONTEXT)]

    def objective(theta: FloatArray) -> tuple[float, FloatArray]:
        if deadline is not None:
            deadline.check()
        c, beta = theta[:n_c].reshape(languages, K), theta[n_c:].reshape(K, CONTEXT)
        loglik, grad = 0.0, np.zeros_like(theta)
        for b in parts:
            ll, gc, gb = _block_terms(c, beta, b)
            loglik += ll
            grad[:n_c] += gc.ravel()
            grad[n_c:] += gb.ravel()
        loglik -= float(theta @ theta) / (2 * PRIOR_SD**2)
        grad -= theta / PRIOR_SD**2
        return -loglik / rounds, -grad / rounds

    result = minimize(
        objective,
        np.zeros(n_c + K * CONTEXT),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 1_000, "ftol": 1e-10, "gtol": 1e-6},
    )
    logit = Logit(result.x[:n_c].reshape(languages, K), result.x[n_c:].reshape(K, CONTEXT))
    # L-BFGS-B may end in a failed line search at the limit of float32 precision; the largest
    # gradient over the free parameters says how far the fit is from the optimum
    movable = np.array([bound != fixed for bound in bounds])
    return logit, {
        "rounds": rounds,
        "max_gradient": float(np.max(np.abs(result.jac[movable]))),
        "converged": bool(result.success),
        "iterations": int(result.nit),
        "evaluations": int(result.nfev),
        "message": str(result.message),
    }


def passes(diff: dict[str, Any]) -> bool:
    """The registered threshold: P1 - PB at least 0.0005 and its conservative lower bound above
    0 (D083)."""
    return bool(diff["value"] >= THRESHOLD and diff["conservative"]["ci_low"] > 0)


def s1_power(diff: dict[str, Any]) -> float:
    """Probability that a conservative 95% interval as wide as this one lies above 0 when the
    true difference equals this estimate; a forecast for S1, whose interval is expected about as
    wide (METHODS 16.2)."""
    return float(norm.cdf(diff["value"] / diff["conservative"]["se"] - dl.Z))


def compare(m: DayMoments, counts: Counts) -> dict[str, Any]:
    """IPS of U, P1 and PB, the paired difference P1 - PB with its threshold, SNIPS and the
    descriptive numbers; stops if the IPS of U differs from the mean reward."""
    mean = m.mean()
    if mean[U_TERM] != mean[REWARD]:
        raise AssertionError(
            "IPS of the uniform policy differs from the mean reward: expected "
            f"{float(mean[REWARD])!r}, found {float(mean[U_TERM])!r}"
        )
    diff = m.estimate(lambda mu: float(mu[P1_TERM] - mu[PB_TERM]))
    return {
        "IPS": {
            "U": m.estimate(lambda mu: float(mu[U_TERM])),
            "P1": m.estimate(lambda mu: float(mu[P1_TERM])),
            "PB": m.estimate(lambda mu: float(mu[PB_TERM])),
        },
        "P1 - PB": diff | {"threshold": THRESHOLD, "passes": passes(diff)},
        "SNIPS": {
            "P1": m.estimate(lambda mu: float(mu[P1_TERM] / mu[P1_WEIGHT])),
            "PB": m.estimate(lambda mu: float(mu[PB_TERM] / mu[PB_WEIGHT])),
            "P1 - PB": m.estimate(
                lambda mu: float(mu[P1_TERM] / mu[P1_WEIGHT] - mu[PB_TERM] / mu[PB_WEIGHT])
            ),
        },
        "P1 - U": m.estimate(lambda mu: float(mu[P1_TERM] - mu[U_TERM])),
        "PB - U": m.estimate(lambda mu: float(mu[PB_TERM] - mu[U_TERM])),
        "rows": counts.rows,
        "differ_share": counts.differ / counts.rows,
        "tie_share": counts.ties / counts.rows,
        "s1_power": s1_power(diff),
    }


Job = tuple[int, Path, int, list[str]]


def batches(path: Path, group: int, languages: Sequence[str]) -> Iterator[Rounds]:
    """A row group in batches of ``BATCH`` rows, so that a worker holds one batch at a time; a
    time of 15 days or later stops the run."""
    with pq.ParquetFile(path) as file:
        for batch in file.iter_batches(batch_size=BATCH, row_groups=[group]):
            r = dl.rounds_of(pa.Table.from_batches([batch]), languages)
            late = int(np.sum(r.day >= TRAIN_END))
            if late:
                raise ValueError(f"{path}: {late} rows at {TRAIN_END:g} days or later, test rows")
            yield r


def fit_job(job: Job) -> dict[str, Any]:
    """Days 0 to 9 of one row group: PB's Template+UI sums, the completed rounds of the
    conditional logit and the logging moments; days 10 to 14 are left to ``evaluate_job``."""
    _, path, group, languages = job
    ui = np.zeros((8, len(languages) * K))
    logging: dict[str, DayMoments] = {}
    choices: list[Choices] = []
    rows = 0
    for whole in batches(path, group, languages):
        r = whole.take(whole.day < FIT_DAYS)
        if not len(r):
            continue
        rows += len(r)
        cols = np.broadcast_to(np.arange(K), r.eligible.shape)
        ui += dl.arm_sums(r, r.language[:, None] * K + cols, len(languages) * K)
        logging = dl._merge_moments([logging, dl.logging_moments(r)])
        choices.append(Choices.of(r))
    return {"ui": ui, "logging": logging, "rows": rows, "choices": choices}


def evaluate_job(job: tuple[Job, FloatArray, Logit]) -> dict[str, Any]:
    """Days 10 to 14 of one row group: the moments of P1 and PB and the logging moments."""
    (_, path, group, languages), ui, logit = job
    moments, counts = DayMoments(6), Counts()
    logging: dict[str, DayMoments] = {}
    for whole in batches(path, group, languages):
        r = whole.take(whole.day >= FIT_DAYS)
        if not len(r):
            continue
        evaluate(r, logit.utility(r), ui, moments, counts)
        logging = dl._merge_moments([logging, dl.logging_moments(r)])
    return {"moments": moments, "counts": counts, "logging": logging}


def check_report(report: dict[str, Any]) -> None:
    """The pilot reads a training-only conversion whose times all lie before 15 days."""
    if set(report) != {"train"}:
        raise ValueError(
            f"the pilot reads the training split only, the report has {sorted(report)}"
        )
    if report["train"]["datetime_max"] >= TRAIN_END:
        raise ValueError(
            f"training times reach {report['train']['datetime_max']}, test rows start at "
            f"{TRAIN_END:g} days"
        )


def run(
    processed: Path, processes: int, line: float = duolingo.PILOT_STOP_LINE_S
) -> dict[str, Any]:
    """Both passes and the comparison; stops at ``line``, counting the conversion's seconds
    first (as D074), and also at each evaluation of the likelihood."""
    start = time.perf_counter()
    report = json.loads((processed / duolingo.REPORT).read_text("utf-8"))
    check_report(report)
    train = report["train"]
    deadline = Deadline(line, train["seconds"])
    deadline.check()
    languages = sorted(train["languages"])
    jobs: list[Job] = [
        (i, path, g, languages)
        for i, path in enumerate(duolingo.files(processed, "train"))
        for g in range(pq.ParquetFile(path).num_row_groups)
    ]
    timings: dict[str, float] = {}
    # Workers inherit the thread limits set before they start (main)
    with mp.get_context("spawn").Pool(processes) as pool:
        fitted = list(deadline.results(pool.imap(fit_job, jobs)))
        timings["fit_pass_s"] = round(time.perf_counter() - start, 1)
        gathered = Blocks()
        for f in fitted:
            for c in f.pop("choices"):
                gathered.add(c)
        logit, fit = fit_logit(gathered.parts(), len(languages), deadline)
        del gathered
        if fit["max_gradient"] > MAX_GRADIENT:
            raise ValueError(f"the logit did not reach its optimum (D083): {fit}")
        ui = dl.raw_scores(sum(f["ui"] for f in fitted))
        timings["fit_s"] = round(time.perf_counter() - start, 1)
        deadline.check()
        evaluated = list(
            deadline.results(pool.imap(evaluate_job, [(job, ui, logit) for job in jobs]))
        )
        timings["evaluation_pass_s"] = round(time.perf_counter() - start, 1)
    moments, counts = DayMoments(6), Counts()
    for e in evaluated:
        moments.merge(e["moments"])
        counts.add(e["counts"])
    logging = dl.logging_check(dl._merge_moments([f["logging"] for f in fitted + evaluated]))
    out: dict[str, Any] = {
        "tier": "A",
        "note": "Days 0 to 9 fit, days 10 to 14 compare, all from the training split; value of "
        "one notification given the logged histories, as METHODS 15.",
        "conversion": {
            k: train[k]
            for k in ("commit", "seconds", "rows", "datetime_min", "datetime_max", "j_mean")
        },
        "fit_rows": sum(f["rows"] for f in fitted),
        "logit": fit,
        "logging_check": logging,
        "interpreted": logging["uniform"],
        "comparison": compare(moments, counts),
    }
    timings["total_s"] = round(time.perf_counter() - start, 1)
    return out | {"timings_s": timings, "stop_line_s": line}


# Known-answer check (METHODS 16.2). Synthetic rounds with the real sizes: the readme's training
# rows split as days 0 to 9 and 10 to 14
TRAIN_ROWS = duolingo.ROWS["train"]
FIT_ROWS = round(TRAIN_ROWS * FIT_DAYS / 15)
EVALUATION_ROWS = TRAIN_ROWS - FIT_ROWS
# Contexts on which true values are computed exactly, and rows per worker chunk
TRUTH_ROWS = 2_000_000
CALIBRATION_ROWS = 500_000
CHUNK = 250_000
# Eligible-set sizes of the logs (D080 lists 1 to 4, 9 and 10); shares assumed
SIZES = np.array([1, 2, 3, 4, 9, 10])
SIZE_SHARE = np.array([0.03, 0.25, 0.25, 0.2, 0.12, 0.15])
LANGUAGE_SHARE = np.array([0.45, 0.2, 0.1, 0.08, 0.06, 0.05, 0.03, 0.03])
LANGUAGE_EFFECT = np.linspace(-0.2, 0.2, len(LANGUAGE_SHARE))
ONLY_ALONE, NEVER = duolingo.TEMPLATES.index("C"), duolingo.TEMPLATES.index("I")
# The penalty D080 measured (DL2), against the paper's 0.017 and 15 that PB uses
TRUE_GAMMA, TRUE_HALF_LIFE = 0.013, 10.9
# Oracle over PB in true value in a planted world, and the bounds the check reads
PLANTED_GAIN = 0.0010
PLANTED_MIN, NULL_MAX = 0.0007, 0.0001
PLANTED_SEEDS, NULL_SEEDS = (1, 2, 3), (4, 5)


@dataclass(frozen=True)
class World:
    """P(r = 1 | t, a) = mu_t exp(u_{a,t}). mu_t rises with the history length, falls with the
    days since the previous notification, varies with the time of day and the language, and is
    shared by the templates of a round; u_{a,t} = c_{l,a} - 0.013 0.5^(d_{a,t} / 10.9) +
    amplitude sin(2 pi (time - phase_a)), the planted template-by-time interaction."""

    c: FloatArray  # [language, template]
    phase: FloatArray  # [template]
    amplitude: float

    @classmethod
    def draw(cls, seed: int, amplitude: float = 0.0) -> World:
        rng = stream(DUOLINGO_PILOT_STREAM, seed, 0)
        languages = len(LANGUAGE_SHARE)
        c = rng.normal(0, 0.012, K)[None, :] + rng.normal(0, 0.008, (languages, K))
        return cls(c, rng.random(K), amplitude)

    def utility(self, r: Rounds) -> FloatArray:
        out: FloatArray = (
            self.c[r.language]
            - dl.penalty(r.recency, TRUE_GAMMA, TRUE_HALF_LIFE)
            + self.amplitude * np.sin(2 * np.pi * (r.time[:, None] - self.phase))
        )
        return out

    def completion(self, r: Rounds) -> FloatArray:
        """P(r = 1) for every template [row, template]."""
        f = (
            0.6 * (np.log1p(r.length) - 2.5)
            + 0.3 * np.cos(2 * np.pi * r.time)
            + 0.3 * (r.since < 1)
            + LANGUAGE_EFFECT[r.language]
        )
        out: FloatArray = 0.12 * np.exp(f)[:, None] * np.exp(self.utility(r))
        return out


def synthetic_rounds(
    world: World, rng: np.random.Generator, n: int, days: tuple[int, int]
) -> Rounds:
    """Rounds with uniform choices and rewards drawn from ``world``. A set of more than one
    template is drawn from the ten other than C and I; a set of one is C with probability 0.3,
    as C occurs only alone and I never (D080)."""
    size = rng.choice(SIZES, n, p=SIZE_SHARE)
    keys = rng.random((n, K))
    keys[:, [ONLY_ALONE, NEVER]] = -1.0
    rank = np.argsort(np.argsort(-keys, axis=1), axis=1)
    eligible = rank < size[:, None]
    alone = (size == 1) & (rng.random(n) < 0.3)
    eligible[alone] = False
    eligible[alone, ONLY_ALONE] = True
    pick = np.floor(rng.random(n) * size).astype(np.int64)
    selected = (np.cumsum(eligible, axis=1) <= pick[:, None]).sum(axis=1)
    recency = np.where(rng.random((n, K)) < 0.45, rng.uniform(0, 30, (n, K)), np.inf)
    r = Rounds(
        day=rng.integers(*days, n),
        time=rng.random(n),
        language=rng.choice(len(LANGUAGE_SHARE), n, p=LANGUAGE_SHARE),
        eligible=eligible,
        size=size,
        selected=selected,
        reward=np.zeros(n),
        recency=recency,
        j=np.zeros(n, dtype=np.int64),
        since=recency.min(axis=1),
        length=np.isfinite(recency).sum(axis=1) + rng.poisson(6, n),
    )
    p = dl.logged(r, world.completion(r))
    if p.max() > 1:
        raise ValueError(f"a completion probability of {p.max()} exceeds 1")
    return Rounds(**{**r.__dict__, "reward": (rng.random(n) < p).astype(np.float64)})


def best(r: Rounds, score: FloatArray) -> IntArray:
    """The eligible template with the largest score, ties to the earliest letter."""
    out: IntArray = np.where(r.eligible, score, -np.inf).argmax(axis=1)
    return out


def population_scores(world: World, r: Rounds) -> FloatArray:
    """The Template+UI scores PB would get from infinitely many rounds like ``r``: under uniform
    choices the plus side of 13.4 averages P(r = 1 | t, a) and the minus side its mean over the
    other eligible templates, over rounds with a eligible and |A_t| > 1."""
    p = world.completion(r)
    many = r.eligible & (r.size[:, None] > 1)
    others = ((p * r.eligible).sum(axis=1, keepdims=True) - p) / np.maximum(r.size - 1, 1)[:, None]
    arm = r.language[:, None] * K + np.arange(K)
    arms = len(LANGUAGE_SHARE) * K
    count = np.bincount(arm[many], minlength=arms)
    plus = np.bincount(arm[many], weights=p[many], minlength=arms)
    minus = np.bincount(arm[many], weights=others[many], minlength=arms)
    with np.errstate(divide="ignore", invalid="ignore"):
        out: FloatArray = np.where(count > 0, (plus - minus) / minus, 0.0)
    return out


def calibrate(seed: int) -> tuple[World, float]:
    """The amplitude at which the oracle beats PB with population scores by PLANTED_GAIN in true
    value, by bisection on CALIBRATION_ROWS contexts; returns the world and the gap reached."""
    base = World.draw(seed)
    r = synthetic_rounds(
        base, stream(DUOLINGO_PILOT_STREAM, seed, 1), CALIBRATION_ROWS, (FIT_DAYS, 15)
    )
    rows = np.arange(len(r))

    def gap(amplitude: float) -> float:
        world = World(base.c, base.phase, amplitude)
        p = world.completion(r)
        oracle = best(r, world.utility(r))
        pb = pb_choice(r, population_scores(world, r))
        return float(np.mean(p[rows, oracle] - p[rows, pb]))

    low, high = 0.0, 0.2
    for _ in range(30):
        mid = (low + high) / 2
        low, high = (mid, high) if gap(mid) < PLANTED_GAIN else (low, mid)
    amplitude = (low + high) / 2
    return World(base.c, base.phase, amplitude), gap(amplitude)


def _chunks(total: int) -> list[int]:
    return [min(CHUNK, total - start) for start in range(0, total, CHUNK)]


def known_answer(job: tuple[str, int, bool, bool]) -> dict[str, Any]:
    """One world at the real sizes, in one process: PB's scores from FIT_ROWS synthetic rounds of
    days 0 to 9 and the candidate fitted on them, "q" the argmax of the outcome model fitted on
    one thread on their 10% sample, "cl" the conditional logit on their completed rounds; true
    values of the candidate, PB and the oracle on TRUTH_ROWS rounds of days 10 to 14; with
    ``ips`` the IPS comparison on EVALUATION_ROWS rounds as the pilot computes it, with its true
    gain on the same rounds."""
    candidate, seed, planted, ips = job
    start = time.perf_counter()
    world, calibrated = calibrate(seed) if planted else (World.draw(seed), 0.0)
    sizes = _chunks(FIT_ROWS)
    keep = [
        stream(DUOLINGO_PILOT_STREAM, seed, 3, i).random(n) < SAMPLE_SHARE
        for i, n in enumerate(sizes)
        if candidate == "q"
    ]
    # Filled in place, so that a worker never holds the sample twice
    x = np.empty((sum(int(k.sum()) for k in keep), 7))
    y = np.empty(len(x))
    gathered = Blocks()
    ui = np.zeros((8, len(LANGUAGE_SHARE) * K))
    at = 0
    for i, n in enumerate(sizes):
        r = synthetic_rounds(world, stream(DUOLINGO_PILOT_STREAM, seed, 2, i), n, (0, FIT_DAYS))
        cols = np.broadcast_to(np.arange(K), r.eligible.shape)
        ui += dl.arm_sums(r, r.language[:, None] * K + cols, len(LANGUAGE_SHARE) * K)
        if candidate == "q":
            k = int(keep[i].sum())
            x[at : at + k] = dl.features(r.take(keep[i]), r.selected[keep[i]])
            y[at : at + k] = r.reward[keep[i]]
            at += k
        else:
            gathered.add(Choices.of(r))
    out: dict[str, Any] = {
        "candidate": candidate,
        "seed": seed,
        "planted": planted,
        "amplitude": world.amplitude,
        "calibrated_gap": calibrated,
    }
    if candidate == "q":
        model = dl.fit_outcome_model(x, y, 1)
        out |= {"outcome_model_rows": len(y), "mean_completion": float(y.mean())}

        def score(r: Rounds) -> FloatArray:
            return outcome_matrix(r, model)
    else:
        logit, fit = fit_logit(gathered.parts(), len(LANGUAGE_SHARE))
        out["logit"] = fit
        score = logit.utility
    del x, y, gathered
    scores = dl.raw_scores(ui)
    # True values of P1, PB and the oracle, rows where P1 and PB differ, rows with a tie
    sums = np.zeros(5)
    for i, n in enumerate(_chunks(TRUTH_ROWS)):
        r = synthetic_rounds(world, stream(DUOLINGO_PILOT_STREAM, seed, 5, i), n, (FIT_DAYS, 15))
        pb = pb_choice(r, scores)
        p1, tie = p1_choice(score(r), r.eligible, pb)
        p, rows = world.completion(r), np.arange(n)
        oracle = best(r, world.utility(r))
        sums += [*(p[rows, c].sum() for c in (p1, pb, oracle)), np.sum(p1 != pb), tie.sum()]
    value = dict(zip(("P1", "PB", "oracle"), (sums[:3] / TRUTH_ROWS).tolist(), strict=True))
    gain = value["P1"] - value["PB"]
    out |= {
        "true_value": value,
        "true_gain": gain,
        "oracle_gain": value["oracle"] - value["PB"],
        "differ_share": float(sums[3] / TRUTH_ROWS),
        "tie_share": float(sums[4] / TRUTH_ROWS),
        "passes": gain >= PLANTED_MIN if planted else gain <= NULL_MAX,
    }
    if ips:
        moments, counts, truth = DayMoments(6), Counts(), 0.0
        for i, n in enumerate(_chunks(EVALUATION_ROWS)):
            r = synthetic_rounds(
                world, stream(DUOLINGO_PILOT_STREAM, seed, 4, i), n, (FIT_DAYS, 15)
            )
            p1, pb = evaluate(r, score(r), scores, moments, counts)
            p, rows = world.completion(r), np.arange(n)
            truth += float(np.sum(p[rows, p1] - p[rows, pb]))
        comparison = compare(moments, counts)
        diff = comparison["P1 - PB"]["conservative"]
        out["ips"] = comparison | {
            "true_gain": truth / counts.rows,
            "covers": diff["ci_low"] <= truth / counts.rows <= diff["ci_high"],
        }
    return out | {"seconds": round(time.perf_counter() - start, 1)}


def synthetic(processes: int, folder: Path, commit: str, candidate: str) -> dict[str, Any]:
    """The known-answer check of ``candidate``, one world per worker: its true gain over PB at
    least PLANTED_MIN in every planted world and at most NULL_MAX in every null world, and the
    IPS comparison of the first planted world covers its true gain. Each world is saved to
    ``folder`` when done and reused at the same commit, so a stopped check resumes."""
    jobs = [(candidate, seed, True, seed == PLANTED_SEEDS[0]) for seed in PLANTED_SEEDS]
    jobs += [(candidate, seed, False, False) for seed in NULL_SEEDS]
    worlds: dict[int, dict[str, Any]] = {}
    for _, seed, _, _ in jobs:
        path = folder / f"world-{candidate}-{seed}.json"
        if path.exists() and (saved := json.loads(path.read_text("utf-8")))["commit"] == commit:
            worlds[seed] = saved
    todo = [job for job in jobs if job[1] not in worlds]
    with mp.get_context("spawn").Pool(min(processes, max(len(todo), 1))) as pool:
        for w in pool.imap_unordered(known_answer, todo):
            worlds[w["seed"]] = {"commit": commit} | w
            write_json(folder / f"world-{candidate}-{w['seed']}.json", worlds[w["seed"]])
            print(f"world {w['seed']}: gain {w['true_gain']:.6f}, {w['seconds']} s", flush=True)
    ordered = [worlds[seed] for _, seed, _, _ in jobs]
    covers = next(w["ips"]["covers"] for w in ordered if "ips" in w)
    return {
        "candidate": candidate,
        "planted_gain": PLANTED_GAIN,
        "bounds": {"planted_min": PLANTED_MIN, "null_max": NULL_MAX},
        "worlds": ordered,
        "passes": all(w["passes"] for w in ordered) and covers,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pilot of a contextual template policy.")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository root")
    # 3 keeps the pilot near 2.5 GiB (D083)
    parser.add_argument("--processes", type=int, default=3)
    parser.add_argument(
        "--synthetic",
        choices=("q", "cl"),
        help="the known-answer check of a candidate in planted worlds, not the pilot",
    )
    args = parser.parse_args(argv)
    one_thread_per_process()
    commit = code_commit(args.root)
    if args.synthetic:
        folder = args.root / paths.RESULTS / RUN_DIR
        result = {"commit": commit} | synthetic(args.processes, folder, commit, args.synthetic)
        target = folder / f"synthetic-{args.synthetic}.json"
    else:
        processed = paths.processed_dir(args.root, "duolingo")
        result = {"commit": commit} | run(processed, args.processes)
        target = args.root / paths.RESULTS / RUN_DIR / PILOT_FILE
    write_json(target, result)
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
