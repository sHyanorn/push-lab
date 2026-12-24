"""``ope/examples/push_log.py``, run as USAGE.md says."""

import csv
import re
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from push_lab_ope import estimators, logs

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "push_log.py"
Log = list[dict[str, str]]


def _run(*args: str) -> str:
    done = subprocess.run(
        [sys.executable, "-W", "error", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assert done.stderr == ""
    return done.stdout


def _file(folder: Path, log: Log) -> str:
    path = folder / "push_log.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(log[0]))
        writer.writeheader()
        writer.writerows(log)
    return str(path)


@pytest.fixture(scope="module")
def example() -> dict[str, Any]:
    return runpy.run_path(str(SCRIPT))


@pytest.fixture(scope="module")
def push_log(example: dict[str, Any]) -> Log:
    log: Log = example["synthetic_log"]()
    return log


def test_the_example_ends_at_a_verdict_with_and_without_a_model(
    push_log: Log, tmp_path: Path
) -> None:
    out = _run()
    # A line for each segment, whose mean weights are near 1 since the probabilities are right
    assert re.match(
        r"active users got streak in 2\d\.?\d?% of pushes, and the log says 25%: mean weight "
        r"(0\.9|1\.0)\d\d, warns beyond 0\.\d+ from 1 \(\d{4} pushes, \d{3} users\)\n"
        r"casual users got streak .*\nnew users got tips .*\n"
        r"mean weight of the target: 1\.0\d\d \(0\.9\d\d to 1\.0\d\d\)\n"
        r"mean weight of the current policy: 1\.000 \(1\.000 to 1\.000\)\nwith an outcome model: ",
        out,
    )
    found = re.findall(r"^(with|without) an outcome model: (\w+)$", out, re.M)
    assert found == [("with", "target_better"), ("without", "target_better")]
    # The differences that the verdict reads, all above 0
    read = re.findall(
        r"^  difference a push, (\w+): \+0\.\d{4} \(\+0\.\d{4} to \+0\.\d{4}\)$", out, re.M
    )
    assert read == ["IPS", "SNIPS", "DR", "IPS", "SNIPS"]
    # The same log read from a file gives the same output
    header, first = ",".join(push_log[0]), ",".join(push_log[0].values())
    assert f"    {header}\n    {first}\n" in SCRIPT.read_text("utf-8")
    assert _run(_file(tmp_path, push_log)) == out


def test_the_example_prints_the_warnings(push_log: Log, tmp_path: Path) -> None:
    # 40 users, fewer than the 50 clusters below which the output warns
    out = _run(_file(tmp_path, [push for push in push_log if push["user"] < "u0040"]))
    assert out.count("an outcome model: unreadable\n") == 2
    assert out.count("\n  warning: 40 clusters: intervals over fewer than 50 ") == 2
    # Segments of so few users give no warning, and their lines say so
    assert re.match(r"(\w+ users got .*, too few users to warn \(.*\)\n){3}mean weight of", out)


def test_the_example_prints_what_the_log_lacks(push_log: Log, tmp_path: Path) -> None:
    # A log in which 10 pushes were opened
    opened = [i for i, push in enumerate(push_log) if push["opened"] == "1"][:10]
    log = [push | {"opened": str(int(i in opened))} for i, push in enumerate(push_log)]
    out = _run(_file(tmp_path, log))
    assert out.count("an outcome model: cannot_tell\n") == 2
    found = "About 3 times as much log would hold enough. Now it holds about 8 rewards other "
    assert out.count(found) == 2


def test_the_example_prints_the_note(push_log: Log, tmp_path: Path) -> None:
    # Every probability is written 12% too high, and one low one makes the bound of the warning wide
    log = [push | {"probability": repr(1.12 * float(push["probability"]))} for push in push_log]
    log[0]["probability"] = "0.05"
    out = _run(_file(tmp_path, _without_chances(log)))
    assert "\n  warning: " not in out
    said = r"^  note: the mean weight of the target policy is 0\.\d+ on the whole log.* and chance "
    assert len(re.findall(said, out, re.M)) == 2


def test_the_example_prints_a_difference_without_an_interval(push_log: Log, tmp_path: Path) -> None:
    # Three users got the template of TARGET, and some resamples hold none of them
    target = runpy.run_path(str(SCRIPT))["TARGET"]
    got = sorted({push["user"] for push in push_log if push["template"] == target[push["segment"]]})
    log = [
        push
        for push in push_log
        if push["user"] in got[:3] or push["template"] != target[push["segment"]]
    ]
    out = _run(_file(tmp_path, log))
    found = re.findall(r"^  difference a push, SNIPS: [+-]0\.\d{4} \(no interval\)$", out, re.M)
    assert len(found) == 2


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"opened": ""}, "line 4, opened: missing; write 0 where nothing was opened or bought"),
        ({"opened": "yes"}, "line 4, opened: expected a number, found 'yes'"),
        ({"segment": " "}, "line 4, segment: missing; write the group by which the sender picked"),
        ({"segment": "vip"}, "line 4, segment: 'vip' has no line in TARGET, which has new, casual"),
        ({"user": ""}, "line 4, user: missing; write the user's id"),
        ({"probability": ""}, "line 4, probability: missing; write the probability with which"),
        ({"cost": ""}, "line 4, cost: missing; write 0 where the push cost nothing"),
    ],
)
def test_the_example_names_the_line_and_the_column_of_a_bad_value(
    push_log: Log, tmp_path: Path, change: dict[str, str], message: str
) -> None:
    log = [push | {"cost": "0.01"} for push in push_log[:5]]
    log[2] |= change
    done = subprocess.run(
        [sys.executable, str(SCRIPT), _file(tmp_path, log)], capture_output=True, text=True
    )
    assert done.returncode == 1 and done.stdout == ""
    assert done.stderr.startswith(f"push_log.py: {message}")


def test_the_example_names_a_column_that_the_log_lacks(push_log: Log, tmp_path: Path) -> None:
    log = [{("revenue" if k == "opened" else k): v for k, v in p.items()} for p in push_log[:5]]
    done = subprocess.run(
        [sys.executable, str(SCRIPT), _file(tmp_path, log)], capture_output=True, text=True
    )
    assert done.returncode == 1
    assert "has no column opened. Its columns are time, user, segment, template, " in done.stderr
    assert "revenue, p_reminder" in done.stderr and "Traceback" not in done.stderr


def _joined(log: Log) -> Log:
    """``log`` with amounts in place of opens, joined with a table of order lines: an order of the
    template of ``TARGET`` has three lines, each with the order's total."""
    prices = ("9.99", "19.99", "24.5")
    out = []
    for i, push in enumerate(log):
        push = push | {"opened": prices[i % 3] if push["opened"] == "1" else "0"}
        target = {"new": "tips", "casual": "streak", "active": "streak"}[push["segment"]]
        out += [push] * (3 if push["opened"] != "0" and push["template"] == target else 1)
    return out


def test_orders_written_once_for_each_line_stop_the_script(push_log: Log, tmp_path: Path) -> None:
    log = _joined(push_log)
    first = next(i for i, push in enumerate(log) if push == log[i + 1] and push["opened"] != "0")
    done = subprocess.run(
        [sys.executable, str(SCRIPT), _file(tmp_path, log)], capture_output=True, text=True
    )
    assert done.returncode == 1 and done.stdout == ""
    # The header is line 1
    assert done.stderr.startswith(
        f"push_log.py: lines {first + 2} and {first + 3} have the same user, time and template, "
        "and both have a reward: one push written twice. In all "
        f"{len(log) - len(push_log):,} rewards count once more that way, "
    )
    assert "the order's total once, or the sum where each line has an amount of its" in done.stderr


def test_an_id_of_the_push_tells_two_pushes_of_one_day_apart(push_log: Log, tmp_path: Path) -> None:
    # The five pushes of a user on one day, with a date for a time
    log = [push | {"time": "2026-12-01", "push": str(i)} for i, push in enumerate(push_log)]
    path = _file(tmp_path, log)
    done = subprocess.run([sys.executable, str(SCRIPT), path], capture_output=True, text=True)
    assert done.returncode == 1 and "name a column with an id of the push in TIME. " in done.stderr
    # Done as the message says, the same log goes through
    script = tmp_path / "push_log.py"
    script.write_text(
        SCRIPT.read_text("utf-8").replace('CHANCE = "time",', 'CHANCE = "push",'), "utf-8"
    )
    command = [sys.executable, str(script), path]
    assert subprocess.run(command, capture_output=True, text=True, check=True).stdout == _run()
    # A join after the ids were given still stops it
    command[-1] = _file(tmp_path, _joined(log))
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 1 and " have the same user, push and template, " in done.stderr


def test_pushes_that_look_alike_by_chance_do_not_stop_the_script(
    push_log: Log, tmp_path: Path
) -> None:
    # A second push within the minute: one in fifty of those without an open, and none with one
    log = []
    for i, push in enumerate(push_log):
        log += [push] * (2 if push["opened"] == "0" and i % 50 == 0 else 1)
    assert len(log) > len(push_log) + 100
    assert _run(_file(tmp_path, log)).startswith("active users got streak in ")
    # With an open in both the script says so, and goes on where they are few
    opened = [push for push in push_log if push["opened"] == "1"]
    out = _run(_file(tmp_path, log + opened[:5]))
    assert out.startswith(
        "5 rewards stand in a line with the user, time and template of another reward: if two such "
        "lines are one push, keep one of them\nactive users got streak in "
    )


def test_a_time_under_another_name_stops_the_script(push_log: Log, tmp_path: Path) -> None:
    path = _file(tmp_path, [{"sent_at": p["time"], **_without_time(p)} for p in _joined(push_log)])
    done = subprocess.run([sys.executable, str(SCRIPT), path], capture_output=True, text=True)
    assert done.returncode == 1 and done.stdout == ""
    assert done.stderr.startswith(
        f"push_log.py: {path} has no column time. Its columns are sent_at, "
    )
    assert done.stderr.endswith(
        ": set the names at the top of push_log.py. If the log has no time and no id of the push, "
        'set TIME = "" there\n'
    )


def test_a_log_without_a_time_says_what_goes_unseen(push_log: Log, tmp_path: Path) -> None:
    script = tmp_path / "push_log.py"
    script.write_text(
        SCRIPT.read_text("utf-8").replace('CHANCE = "time",', 'CHANCE = "",'), "utf-8"
    )
    # A first column without a name, as pandas writes its index, is no time
    log = [{"": str(i), **_without_time(push)} for i, push in enumerate(push_log)]
    command = [sys.executable, str(script), _file(tmp_path, log)]
    done = subprocess.run(command, capture_output=True, text=True, check=True)
    assert done.stdout == (
        "without a time a push written twice goes unseen, as after a join with a table of order "
        "lines\n" + _run()
    )


def _without_time(push: dict[str, str]) -> dict[str, str]:
    return {name: value for name, value in push.items() if name != "time"}


def test_probabilities_under_other_names_are_named(push_log: Log, tmp_path: Path) -> None:
    # A probability that is wrong once widens the lines of the segments unless the columns are read,
    # and leaves that of the reminder without a match
    rare = _rare(push_log)
    expected = _run(_file(tmp_path, rare))
    log = [{k.replace("p_", "prob_"): v for k, v in push.items()} for push in rare]
    path = _file(tmp_path, log)
    said, _, rest = _run(path).partition("\n")
    form = 'CHANCE = "prob_{}"'
    assert said == (
        "prob_streak, prob_tips: probabilities of a template that are not read; "
        f"set {form} at the top of push_log.py"
    )
    # Done as the line says, they are read
    text = SCRIPT.read_text("utf-8")
    script = tmp_path / "push_log.py"
    script.write_text(
        text.replace('TIME, CHANCE = "time", "p_{}"', f'TIME = "time"\n{form}'), "utf-8"
    )
    done = subprocess.run([sys.executable, str(script), path], capture_output=True, text=True)
    assert done.stdout == expected != rest
    # A column that only has a template in its name is none
    log = [push | {"tips_seen": "1"} for push in _without_chances(rare)]
    assert _run(_file(tmp_path, log)) == rest


def test_the_example_takes_the_cost_off_the_amounts(
    example: dict[str, Any], push_log: Log, tmp_path: Path
) -> None:
    # An open is worth 2.5, and only the target's templates cost something
    sent = [push["template"] == example["TARGET"][push["segment"]] for push in push_log]
    log = [
        push | {"opened": str(2.5 * int(push["opened"])), "cost": "0.1" if target else "0"}
        for push, target in zip(push_log, sent, strict=True)
    ]
    out = example["evaluate"](example["rounds"](example["read"](_file(tmp_path, log)), True))
    opens = example["evaluate"](example["rounds"](push_log, True))
    # A push of the target costs 0.1, and one of the sender the share that got its template
    paid = 0.1 - 0.1 * sum(sent) / len(sent)
    for name in ("SNIPS", "DM"):
        found, plain = (x["estimates"][name]["difference"]["value"] for x in (out, opens))
        assert found == pytest.approx(2.5 * plain - paid, abs=2e-3)


def _warnings(out: str) -> list[str]:
    """The warnings of an output, one with the outcome model and one without."""
    return re.findall(r"^  warning: (.*)$", out, re.M)


def test_shares_of_the_log_as_probabilities_make_the_verdict_unreadable(
    push_log: Log, tmp_path: Path
) -> None:
    # The sender picks streak for new users most of the time and the log states each template's
    # share of all pushes
    rng = np.random.default_rng(0)
    by_segment = {"new": (0.1, 0.1, 0.8), "casual": (0.5, 0.3, 0.2), "active": (0.7, 0.25, 0.05)}
    templates = ("reminder", "tips", "streak")
    sent = [
        push | {"template": templates[rng.choice(3, p=by_segment[push["segment"]])]}
        for push in push_log
    ]
    count = {t: sum(push["template"] == t for push in sent) for t in templates}
    shares = {f"p_{t}": repr(n / len(sent)) for t, n in count.items()}
    log = [push | shares | {"probability": shares[f"p_{push['template']}"]} for push in sent]
    out = _run(_file(tmp_path, log))
    assert out.count("an outcome model: unreadable\n") == 2
    for warning in _warnings(out):
        assert "the mean weight of the target policy should be about 1 and is " in warning
        assert all(f" in segment {name} (" in warning for name in by_segment)
    # The line of a segment gives the share sent beside the one stated
    pushes = [push["template"] for push in log if push["segment"] == "new"]
    share, stated = pushes.count("tips") / len(pushes), count["tips"] / len(log)
    said = f"new users got tips in {100 * share:.3g}% of pushes, and the log says"
    assert f"{said} {100 * stated:.3g}%: mean weight {share / stated:.3f}, " in out
    # The current policy wrote the log, so its weights are 1 whatever the log states
    assert "mean weight of the current policy: 1.000 (1.000 to 1.000)" in out


def _never(push_log: Log, streak: str) -> Log:
    """The log of a sender that picks reminder or tips for active users, whose log states
    ``streak`` as the probability of streak for them."""
    stated = {"p_reminder": "0.75", "p_tips": "0.25", "p_streak": streak}
    log = []
    for push in push_log:
        if push["segment"] == "active":
            push = push | stated | {"template": push["template"].replace("streak", "reminder")}
            push["probability"] = push[f"p_{push['template']}"]
        log.append(push)
    return log


def _without_chances(log: Log) -> Log:
    return [{k: v for k, v in push.items() if not k.startswith("p_")} for push in log]


NEVER = "active users never got streak, the template of TARGET: mean weight 0.000, warns beyond "


def test_a_template_of_the_target_that_a_segment_never_got_is_named(
    push_log: Log, tmp_path: Path
) -> None:
    # The log has no column for the probability of every template
    log = _without_chances(_never(push_log, "0"))
    out = _run(_file(tmp_path, log))
    assert out.startswith(NEVER)
    assert out.count("an outcome model: unreadable\n") == 2
    # The whole log shows it too, and no other segment is named
    assert all(" users) and 0 in segment active (" in x for x in _warnings(out))
    assert all(re.findall(r" in segment (\w+) ", x) == ["active"] for x in _warnings(out))
    # One push of a rare template hides it from the warning, and the line says so
    out = _run(_file(tmp_path, _rare(log)))
    assert float(out[len(NEVER) :].split()[0]) >= 1
    assert not any(" in segment " in x for x in _warnings(out))


def _rare(log: Log) -> Log:
    """``log`` with a probability of 0.001 for its first reminder."""
    first = next(i for i, push in enumerate(log) if push["template"] == "reminder")
    return [push | {"probability": "0.001"} if i == first else push for i, push in enumerate(log)]


def test_the_probabilities_of_every_template_show_what_a_rare_one_hides(
    push_log: Log, tmp_path: Path
) -> None:
    # A cap that the sender does not know of stops streak for active users: the log states 0.25
    out = _run(_file(tmp_path, _rare(_never(push_log, "0.25"))))
    assert float(out[len(NEVER) :].split()[0]) < 0.5
    assert out.count("an outcome model: unreadable\n") == 2
    said = (
        "too few users got the target's action if propensity_target is right: 0 of 400 in segment "
    )
    assert all(f"{said}active (at least 100 expected). " in x for x in _warnings(out))


def test_a_template_that_the_sender_could_not_pick_is_named(push_log: Log, tmp_path: Path) -> None:
    out = _run(_file(tmp_path, _never(push_log, "0")))
    assert out.count("an outcome model: unreadable\n") == 2
    for warning in _warnings(out):
        assert "the sender could not pick the target's action in some rounds, " in warning
        assert " is 0: 20% on the whole log and 100% in segment active. " in warning
        assert "the mean weight of the target policy should" not in warning


def test_only_the_probabilities_of_the_targets_templates_are_read(
    push_log: Log, tmp_path: Path
) -> None:
    def without(name: str) -> str:
        log = [{k: v for k, v in push.items() if k != name} for push in push_log]
        return _run(_file(tmp_path, log))

    # The target sends no reminder, which half of the pushes got
    assert without("p_reminder") == _run()
    # Without a column for a template of the target the others are of no use, and a line says so
    said, _, rest = without("p_streak").partition("\n")
    assert said == (
        "p_reminder, p_tips: probabilities of a template that are not read; the log lacks p_streak"
    )
    assert rest == _run(_file(tmp_path, _without_chances(push_log)))


def test_a_pair_that_the_log_does_not_have_gets_the_overall_rate(
    example: dict[str, Any], push_log: Log
) -> None:
    rates = example["mean_gains"](push_log)
    opened = sum(int(push["opened"]) for push in push_log) / len(push_log)
    assert rates["active", "none"] == pytest.approx(opened)
    pair = [
        int(push["opened"])
        for push in push_log
        if (push["segment"], push["template"]) == ("active", "streak")
    ]
    assert rates["active", "streak"] == pytest.approx((sum(pair) + opened) / (len(pair) + 1))


def test_the_model_does_not_see_the_users_it_scores(example: dict[str, Any], push_log: Log) -> None:
    # Reversing one user's opens changes the predictions for other users and none of its own
    user = push_log[0]["user"]
    changed = [
        push | {"opened": str(1 - int(push["opened"]))} if push["user"] == user else push
        for push in push_log
    ]
    before, after = (example["rounds"](log, True) for log in (push_log, changed))
    model = ("q_logged", "q_target", "q_current")
    moved = {
        b["cluster"]
        for b, a in zip(before, after, strict=True)
        if any(b[name] != a[name] for name in model)
    }
    assert moved and user not in moved


def test_the_columns_describe_the_two_policies(
    example: dict[str, Any], push_log: Log, tmp_path: Path
) -> None:
    path = tmp_path / "logs.csv"
    example["write"](path, example["rounds"](push_log, True))
    out: Any = estimators.evaluate(logs.read_logs(path))
    # The current policy wrote the log, so each of its weights is 1 and its value is the opening
    # rate of the log, also for DR, with q_logged in place of q_current
    opened = sum(int(push["opened"]) for push in push_log) / len(push_log)
    current = out["current_mean_weight"]
    assert (current["value"], current["ci_low"], current["ci_high"]) == (1, 1, 1)
    for name in ("IPS", "SNIPS", "DR"):
        assert out["estimates"][name]["current"] == pytest.approx(opened)
    assert out["mean_weight"]["ci_low"] < 1 < out["mean_weight"]["ci_high"]
    assert "warning" not in out
