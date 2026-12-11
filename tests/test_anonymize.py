import pytest
from conftest import UNIVERSE

from recon.anonymize import Anonymizer, LeakError, LeakLint


def test_labels_are_deterministic_per_seed_and_differ_across_seeds() -> None:
    tickers = list(UNIVERSE)
    a, b = Anonymizer(tickers, seed=1), Anonymizer(tickers, seed=1)
    assert [a.label(t) for t in tickers] == [b.label(t) for t in tickers]
    mappings = {tuple(Anonymizer(tickers, seed=s).label(t) for t in tickers) for s in range(10)}
    assert len(mappings) > 1


def test_labels_are_unique_and_reveal_nothing() -> None:
    anon = Anonymizer([f"T{i}" for i in range(50)], seed=3)
    assert anon.labels == [f"A{i:02d}" for i in range(1, 51)]


@pytest.mark.parametrize(
    "text",
    [
        "AAPL looks strong",
        "buy $V on dips",
        "Coca-Cola reverses after spikes",
        "the microsoft basket",
        "since 2020-03-16",
        "the crash of March 2020",
        "trades near $150",
    ],
)
def test_leak_lint_flags_identifying_text(text: str) -> None:
    lint = LeakLint(UNIVERSE)
    with pytest.raises(LeakError):
        lint.check(text)


@pytest.mark.parametrize(
    "text",
    [
        "A03 shows mean reversion over 5 days with vol 0.21",
        "use a 20 day MA crossover, exit after 2015 days",
        "Volatility is high; severity: low",
        "V-shaped recovery in segment 2",
    ],
)
def test_leak_lint_allows_anonymized_text(text: str) -> None:
    assert LeakLint(UNIVERSE).findings(text) == []
