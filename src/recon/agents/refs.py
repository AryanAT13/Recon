"""Placeholders that bind written claims to ledger events; syntax is in the README."""

import math
import re
from collections.abc import Collection, Iterator, Mapping
from typing import Any

from recon.ledger import Ledger, LedgerError

PLACEHOLDER = re.compile(r"\{\{(ref|cmp|rule):([^{}]*)\}\}")
STATISTIC = re.compile(r"\d+(?:\.\d+)?\s?%|\d+\.\d+")
DIGIT = re.compile(r"\d")


class RefError(ValueError):
    pass


def ref(seq: int, path: str) -> str:
    return f"{{{{ref:{seq}:{path}}}}}"


def rule(key: str) -> str:
    return f"{{{{rule:{key}}}}}"


def cmp(left: str, op: str, right: str) -> str:
    return f"{{{{cmp:{left}|{op}|{right}}}}}"


def placeholders(text: str) -> Iterator[tuple[str, str]]:
    for match in PLACEHOLDER.finditer(text):
        yield match.group(1), match.group(2)


def without_placeholders(text: str) -> str:
    return PLACEHOLDER.sub(" ", text)


def resolve(ledger: Ledger, body: str, allowed: Collection[int] | None = None) -> float:
    seq_text, _, path = body.partition(":")
    if not seq_text.strip().isdigit() or not path:
        raise RefError(f"malformed reference {body!r}; expected SEQ:path")
    seq = int(seq_text)
    if allowed is not None and seq not in allowed:
        raise RefError(f"event {seq} is not among the events you were given")
    try:
        node: Any = ledger.event(seq).payload
    except LedgerError as exc:
        raise RefError(f"event {seq} does not exist") from exc
    for part in path.split("."):
        if isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        elif isinstance(node, dict) and part in node:
            node = node[part]
        else:
            raise RefError(f"event {seq} has no value at {path!r}")
    if isinstance(node, bool) or not isinstance(node, int | float) or not math.isfinite(node):
        raise RefError(f"{body!r} is not a number")
    return float(node)


def check_placeholders(
    text: str,
    ledger: Ledger,
    allowed: Collection[int] | None = None,
    rules: Collection[str] = (),
) -> list[str]:
    errors = []
    for kind, body in placeholders(text):
        try:
            if kind == "ref":
                resolve(ledger, body, allowed)
            elif kind == "rule":
                if body not in rules:
                    raise RefError(f"unknown strategy key {body!r}")
            else:
                left, op, right = (body.split("|") + ["", ""])[:3]
                if op not in ("gt", "lt"):
                    raise RefError(
                        f"comparison {body!r} must look like {{{{cmp:SEQ:path|gt|SEQ:path}}}}"
                    )
                a, b = resolve(ledger, left, allowed), resolve(ledger, right, allowed)
                if (a > b) != (op == "gt"):
                    raise RefError(f"comparison {body!r} is false")
        except RefError as exc:
            errors.append(str(exc))
    if "{{" in without_placeholders(text):
        errors.append("broken placeholder; use {{ref:SEQ:path}}, {{cmp:...}} or {{rule:KEY}}")
    return errors


def unbound_statistics(text: str) -> list[str]:
    """Decimals and percentages must come from the ledger; integers like A07 or 20-day are fine."""
    found = STATISTIC.findall(without_placeholders(text))
    return [f"write {s!r} as a {{{{ref:...}}}} placeholder" for s in found]


def any_digits(text: str) -> list[str]:
    if DIGIT.search(without_placeholders(text)):
        return ["no digits allowed outside placeholders; cite every figure with {{ref:...}}"]
    return []


def facts(seq: int, payload: Any, root: str = "result", max_inline: int = 8) -> list[str]:
    """Numbers in an event as citable lines; long per-asset maps collapse onto one line."""
    lines: list[str] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            leaves = [v for v in node.values() if isinstance(v, int | float)]
            if len(leaves) == len(node) > max_inline:
                values = ", ".join(f"{k}={v}" for k, v in node.items())
                lines.append(f"{ref(seq, path + '.<key>')} for keys: {values}")
                return
            for key, value in node.items():
                walk(value, f"{path}.{key}")
        elif isinstance(node, list):
            for index, value in enumerate(node):
                walk(value, f"{path}.{index}")
        elif isinstance(node, int | float) and not isinstance(node, bool):
            lines.append(f"{ref(seq, path)} = {node}")

    walk(payload[root] if root else payload, root)
    return lines


def render(text: str, ledger: Ledger, rules: Mapping[str, str] | None = None) -> str:
    """Fills placeholders for display; the Claim Verifier will own this for the final memo."""

    def fill(match: re.Match[str]) -> str:
        kind, body = match.group(1), match.group(2)
        try:
            if kind == "ref":
                return f"{resolve(ledger, body):.4g}"
            if kind == "rule":
                return (rules or {}).get(body, f"[strategy {body}]")
            left, op, right = body.split("|")
            return "above" if resolve(ledger, left) > resolve(ledger, right) else "below"
        except (RefError, ValueError):
            return f"[unresolved {kind}:{body}]"

    return PLACEHOLDER.sub(fill, text)
