import multiprocessing as mp
import subprocess
import time
from pathlib import Path

import pytest

from push_lab.runtime import Deadline, RunStopped, code_commit


def test_a_deadline_stops_while_a_worker_is_busy() -> None:
    """A check made only when a result arrives would wait for the whole minute."""
    with mp.get_context("spawn").Pool(1) as pool:
        assert list(Deadline(60).results(pool.imap(abs, [-1, -2]))) == [1, 2]
        start = time.perf_counter()
        with pytest.raises(RunStopped, match="at the stop line of 2 s"):
            list(Deadline(2).results(pool.imap(time.sleep, [60])))
        assert time.perf_counter() - start < 30


def test_a_deadline_counts_the_seconds_spent_before_it() -> None:
    Deadline(10, spent=9).check()
    with pytest.raises(RunStopped):
        Deadline(10, spent=10).check()


@pytest.mark.parametrize("path", ["src/push_lab/a.py", "ope/src/push_lab_ope/b.py"])
def test_the_commit_of_a_run_refuses_changed_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """The estimators of every off-policy result live in ope/src, outside src."""

    def git(*a: str) -> None:
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)

    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "t")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "t@t")
    for name in ("src/push_lab/a.py", "ope/src/push_lab_ope/b.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x = 1\n")
    git("init", "-q")
    git("add", ".")
    git("-c", "commit.gpgsign=false", "commit", "-qm", "c")
    code_commit(tmp_path)
    (tmp_path / path).write_text("x = 2\n")
    with pytest.raises(SystemExit, match=f"changed {path}"):
        code_commit(tmp_path)
