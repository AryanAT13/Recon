import random
import re
from collections.abc import Mapping, Sequence

from recon.config import derive_seed

_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_GENERIC_PATTERNS = [
    ("date", re.compile(r"\b(?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}\b")),
    ("date", re.compile(rf"\b{_MONTH}\s+(?:\d{{1,2}},?\s+)?(?:19|20)\d{{2}}\b", re.IGNORECASE)),
    ("price", re.compile(r"\$\s?\d")),
]


class Anonymizer:
    """Maps real tickers to per-run random labels (A01, A02, ...)."""

    def __init__(self, tickers: Sequence[str], seed: int) -> None:
        shuffled = sorted(tickers)
        random.Random(derive_seed(seed, "anonymizer")).shuffle(shuffled)
        width = max(2, len(str(len(shuffled))))
        self._labels = {t: f"A{i:0{width}d}" for i, t in enumerate(shuffled, start=1)}

    def label(self, ticker: str) -> str:
        return self._labels[ticker]

    @property
    def labels(self) -> list[str]:
        return sorted(self._labels.values())


class LeakError(Exception):
    def __init__(self, findings: list[str]) -> None:
        super().__init__("identifying information in outbound text: " + "; ".join(findings))
        self.findings = findings


class LeakLint:
    """Flags tickers, company names, calendar dates and dollar amounts in text bound for a model."""

    def __init__(self, universe: Mapping[str, Sequence[str]]) -> None:
        self._patterns = list(_GENERIC_PATTERNS)
        for ticker, names in universe.items():
            t = re.escape(ticker)
            # short tickers (C, V, MA) collide with ordinary words, so only $-prefixed forms count
            pattern = rf"\b{t}\b" if len(ticker) >= 3 else rf"\${t}\b"
            self._patterns.append(("ticker", re.compile(pattern)))
            for name in names:
                self._patterns.append(
                    ("name", re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.IGNORECASE))
                )

    def findings(self, text: str) -> list[str]:
        return [
            f"{kind} {match.group(0)!r}"
            for kind, pattern in self._patterns
            for match in pattern.finditer(text)
        ]

    def check(self, text: str) -> None:
        if found := self.findings(text):
            raise LeakError(found)
