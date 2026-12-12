"""Shared machinery: versioned prompts, leak-linted calls, validation with repair, safe fallback."""

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import resources
from string import Template
from typing import Any

from pydantic import BaseModel, ValidationError

from recon.anonymize import LeakLint
from recon.ledger import Ledger
from recon.llm.router import BudgetExhausted, ModelRouter, ModelUnavailable, Reply

PROMPT_SEPARATOR = "\n---\n"


@dataclass(frozen=True)
class Prompt:
    name: str
    system: str
    template: str

    @property
    def version(self) -> str:
        return hashlib.sha256(
            f"{self.system}{PROMPT_SEPARATOR}{self.template}".encode()
        ).hexdigest()[:12]

    def render(self, fields: Mapping[str, str]) -> str:
        return Template(self.template).substitute(fields)


def load_prompt(name: str) -> Prompt:
    """Prompt files hold the system message, a line with ---, then the user template."""
    text = (resources.files("recon.agents") / "prompts" / f"{name}.md").read_text()
    system, template = text.split(PROMPT_SEPARATOR, 1)
    return Prompt(name, system.strip(), template.strip())


@dataclass
class AgentContext:
    ledger: Ledger
    run_id: str
    router: ModelRouter
    lint: LeakLint
    max_repairs: int = 2
    max_prompt_chars: int = 30_000


@dataclass(frozen=True)
class Outcome[T: BaseModel]:
    value: T
    fallback: bool
    reason: str | None
    attempts: int
    first_try_valid: bool
    event: int


def compact_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON schema with references inlined and titles dropped, which small models handle best."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def inline(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return inline(defs[node["$ref"].rsplit("/", 1)[-1]])
            return {k: inline(v) for k, v in node.items() if k not in ("title", "default")}
        if isinstance(node, list):
            return [inline(v) for v in node]
        return node

    result: dict[str, Any] = inline(schema)
    return result


def extract_json(text: str) -> Any:
    """Tolerates reasoning tags and code fences around the JSON object."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if fenced := re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL):
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("reply contains no JSON object")
    return json.loads(text[start : end + 1])


def _validate[T: BaseModel](
    text: str, output: type[T], check: Callable[[T], list[str]]
) -> tuple[T | None, list[str]]:
    try:
        value = output.model_validate(extract_json(text))
    except ValueError as exc:
        if isinstance(exc, ValidationError):
            return None, [
                f"{'.'.join(map(str, e['loc'])) or 'reply'}: {e['msg']}" for e in exc.errors()
            ]
        return None, [f"reply is not valid JSON: {exc}"]
    return value, check(value)


def _repair_prompt(ctx: AgentContext, prompt: str, reply: str, errors: list[str]) -> str:
    shown = "(omitted: it named real-world identifiers)" if ctx.lint.findings(reply) else reply
    problems = "\n".join(f"- {e}" for e in errors[:12])
    return (
        f"{prompt}\n\nYour previous reply:\n{shown}\n\nIt was rejected for these reasons:\n"
        f"{problems}\n\nReply again with the complete corrected JSON object only."
    )


def run_structured[T: BaseModel](
    ctx: AgentContext,
    role: str,
    prompt: Prompt,
    fields: Mapping[str, str],
    output: type[T],
    check: Callable[[T], list[str]],
    fallback: Callable[[], T],
    step: str | None = None,
) -> Outcome[T]:
    """Ask, validate, feed errors back up to max_repairs times, else use the role's fallback.

    With a `step`, an output already recorded for it is returned instead of asking again.
    """
    key = None if step is None else f"{step}/{role}"
    if key is not None and (done := ctx.ledger.find(key)) is not None:
        p = done.payload
        recorded = (p["fallback"], p["reason"], p["attempts"], p["first_try_valid"], done.seq)
        return Outcome(output.model_validate(p["output"]), *recorded)
    ctx.ledger.append(
        ctx.run_id,
        "prompt",
        {
            "name": prompt.name,
            "version": prompt.version,
            "system": prompt.system,
            "template": prompt.template,
        },
        key=f"prompt:{ctx.run_id}:{prompt.name}:{prompt.version}",
    )
    text = prompt.render(fields)
    ctx.lint.check(prompt.system + text)
    schema = compact_schema(output)
    attempts, first_valid, current = 0, False, text

    def finish(value: T, reason: str | None) -> Outcome[T]:
        event = ctx.ledger.append(
            ctx.run_id,
            "agent_output",
            {
                "role": role,
                "prompt": prompt.name,
                "prompt_version": prompt.version,
                "output": value.model_dump(mode="json"),
                "fallback": reason is not None,
                "reason": reason,
                "attempts": attempts,
                "first_try_valid": first_valid,
            },
            key=key,
        )
        return Outcome(value, reason is not None, reason, attempts, first_valid, event.seq)

    if len(text) > ctx.max_prompt_chars:
        return finish(fallback(), f"prompt of {len(text)} chars exceeds the budget")
    for attempt in range(1, ctx.max_repairs + 2):
        attempts = attempt
        ctx.lint.check(current)
        try:
            reply = ctx.router.generate(prompt.system, current, schema)
        except (BudgetExhausted, ModelUnavailable) as exc:
            return finish(fallback(), f"{type(exc).__name__}: {exc}")
        value, errors = _validate(reply.text, output, check)
        _record_call(ctx, role, prompt, attempt, current, reply, errors)
        if value is not None and not errors:
            first_valid = attempt == 1
            return finish(value, None)
        current = _repair_prompt(ctx, text, reply.text, errors)
    return finish(fallback(), f"no valid reply after {attempts} attempts")


def _record_call(
    ctx: AgentContext,
    role: str,
    prompt: Prompt,
    attempt: int,
    text: str,
    reply: Reply,
    errors: list[str],
) -> None:
    ctx.ledger.append(
        ctx.run_id,
        "model_call",
        {
            "role": role,
            "prompt": prompt.name,
            "prompt_version": prompt.version,
            "attempt": attempt,
            "profile": reply.profile,
            "provider": reply.provider,
            "model": reply.model,
            "source": reply.source,
            "failover": reply.failover,
            "latency_s": reply.latency_s,
            "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens,
            "cost_usd": reply.cost_usd,
            "valid": not errors,
            "errors": errors[:12],
            "prompt_text": text,
            "reply_text": reply.text,
        },
    )
