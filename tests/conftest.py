import pytest

from push_lab.data import duolingo


@pytest.fixture(autouse=True)
def no_free_space_margin(monkeypatch: pytest.MonkeyPatch) -> None:
    """Conversions in tests write a few megabytes, so they keep no free-space margin and pass on
    a nearly full disk; the guard's own test sets the margin it checks."""
    monkeypatch.setattr(duolingo, "FREE_MARGIN", 0)
