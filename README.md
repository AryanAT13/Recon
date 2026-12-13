# Recon

A multi-agent research harness that proposes, debates and stress-tests equity trading strategies,
and is built to say "nothing here" when nothing is there. Language models propose; deterministic
code disposes.

Recon is research tooling. Its output is not investment advice.

## Setup

Requires Python 3.12+.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Runtime state (snapshots, ledger, holdout vault, model cassettes, run checkpoints and memos) lives
in `./var`, or in `$RECON_HOME` if set. Model credentials go in `.env` (git-ignored):

```bash
GEMINI_API_KEY=...
CLOUDFLARE_ACCOUNT_ID=...
CLOUDFLARE_API_TOKEN=...
```

## Layout

| Path | Purpose |
|---|---|
| `src/recon/config.py` | Run settings (brief, budgets, model, autonomy) and seed derivation |
| `src/recon/ledger.py` | Append-only, hash-chained SQLite event log |
| `src/recon/data/` | Snapshot download, validation, freezing, window split, synthetic worlds |
| `src/recon/anonymize.py` | Per-run asset labels and the outbound-text leak lint |
| `src/recon/strategy/` | Restricted strategy language, compiler (validate, canonicalize, fingerprint, describe), random sampler |
| `src/recon/evaluator/` | Isolated evaluator process: the only code that loads prices; indicators, backtester, causality check, sealed holdout and final exam |
| `src/recon/judge/` | Statistical Gatekeeper, Risk Manager's automatic objections, Arbiter rules, and the assess pipeline |
| `src/recon/bench/` | Agent-free random-search baseline |
| `src/recon/llm/` | Model providers (Gemini, OpenAI-compatible Cloudflare), pacing, retries, failover, cassettes |
| `src/recon/agents/` | Harvester, Quant, Risk Manager, Reporter; versioned prompts, repair loop, fallbacks, placeholders |
| `src/recon/orchestrator/` | LangGraph run graph, Supervisor and lessons, memo, Claim Verifier, consistency check, ledger-only progress views, `recon run` |
| `src/recon/dashboard/` | Read-only Streamlit dashboard |
| `src/recon/cli.py` | `recon` command line |
| `configs/` | Snapshot and run configuration |

## Integrity boundaries

- Only `recon.data`, `recon.evaluator.server` and the CLI may import the price-loading modules;
  `tests/test_boundaries.py` enforces this. The dashboard cannot reach the evaluator at all.
- The evaluator loads only the development window and returns anonymized, dimensionless statistics.
- The ledger rejects updates and deletes, and `recon ledger verify` detects edits made around that.
- Holdout and blind-window numbers live only in the evaluator's vault (`var/vault/<snapshot>.db`);
  only `recon.evaluator` may import the vault code.

These barriers protect against bugs, design leaks and misbehaving model output. They do not
resist a determined person with full access to the machine.

## Rules of the road

Fixed in code and not configurable by agents: a signal formed at one day's close trades at the
next day's open; a flat 10 bp cost is charged on every unit of capital traded; positions are
long-only with equal weight per basket slot; each strategy is compared against holding the same
basket under the same accounting. The evaluator refuses to backtest a strategy until it has
passed the causality check in the same session.

## How a strategy is judged

`recon strategy assess` runs one strategy through every check and records each step:

1. **Causality check**, then a **backtest** on the development window.
2. **Gatekeeper.** Structural checks (≥ 30 trades, drawdown above −35%, beats same-basket
   buy-and-hold, positive in ≥ 60% of years, still profitable at 2× costs), then two luck tests that
   count *every distinct strategy ever backtested on this snapshot, across all runs*:
   - deflated Sharpe ≥ 95%
   - White's reality check (stationary bootstrap) p ≤ 0.05

   The luck tests use *active* returns: the strategy minus a buy-and-hold of its basket held at
   the strategy's average exposure. That way a long-only rule cannot pass just by being invested
   in a rising market, but good timing still counts.
3. **Risk Manager's automatic objections** (suspiciously perfect, deep drawdown, cost-fragile, too
   few trades/assets, concentrated, complex, near-duplicate). These always run.
4. **Arbiter.** Plain rules. Stalled, vetoed or severe → end. Gate passed with no high-severity
   objection → approve. Otherwise revise until the rounds run out.

Only a strategy approved in the current run on that snapshot may spend a **holdout query**. The
answer is pass/fail only. The query is judged on edge (Sharpe minus buy-and-hold Sharpe on the same
basket), so a window that drifts up cannot pass a long-only strategy by itself. It needs
holdout edge + fixed Laplace noise ≥ max(0.2, 0.3 × dev edge). Repeating a question returns the
stored answer for free. The budget is 5 queries per run and 40 per snapshot. The **final exam** on
the blind window runs once per snapshot, only for a holdout-passing strategy, and is spent before
it runs.

Measured on synthetic worlds built from the real dev window (60 random strategies each):

| World | Gate passes | Approved | Holdout passes | Reference momentum strategy |
|---|---|---|---|---|
| null (no signal) | 0 | 0 | 0 | rejected |
| planted β = 0.3 | 6 | 5 | 3 | approved, holdout pass |
| real data | 0 | 0 | n/a | n/a |

## Models and agents

Model names live only in `configs/models.yaml`. The defaults:

| Profile | Model | Role |
|---|---|---|
| `gemini-lite` | Gemini 3.5 Flash-Lite | Primary |
| `gemini-flash` | Gemini 3.6 Flash | Stronger tier (optional) |
| `cf-qwen` | Cloudflare Qwen 3.8 27B | Backup |
| `cf-llama` | Cloudflare Llama 3.3 70B | Comparison model for Phase 7 |

Switch profiles with `RECON_PRIMARY_PROFILE` or `RECON_BACKUP_PROFILE`; set the backup to `none`
to disable it. `recon models check` makes one tiny call per profile.

Every live call works like this:

- **Pacing.** Calls are spaced by `min_interval_s` per provider (4.5 s for Gemini).
- **Retries.** Rate limits and server errors back off exponentially with jitter, honouring the
  server's retry delay.
- **Failover.** A daily quota, rejection or repeated failure moves the call to the backup. A spent
  daily quota keeps the primary off for the rest of the process.
- **Budget.** The per-cycle call budget is checked before the call is made.

**Cassettes** (`--llm-mode`, or `$RECON_LLM_MODE`) store responses under `var/cassettes/<run>/`:

| Mode | Behaviour |
|---|---|
| `live` | Calls the model and saves nothing |
| `record` | Calls the model and saves every response |
| `replay` | Uses saved responses only; a missing one fails loudly |
| `auto` (default) | Uses a saved response if there is one, otherwise calls and saves |

Prompts cite ledger event numbers, so an exact replay runs against a fresh ledger, as a
reproducibility check does.

Each agent replies in JSON that is checked against a schema and the role's own rules. Errors go
back to the model up to `max_repairs` times; after that a deterministic fallback takes over. Every
model call, prompt version (hashed) and fallback is recorded in the ledger, and every outbound
prompt is leak-linted.

| Agent | Rules it must follow | Fallback |
|---|---|---|
| Harvester | Cites the tool calls it uses; no decimals or percentages outside placeholders | Rule-based brief from the same tool results |
| Quant | The strategy must compile, stay in an open family, and answer every objection | Family template in round one; withdraws in later rounds |
| Risk Manager | Evidence must be a given event; no repeats of automatic objections; no unbound decimals; a veto needs a reason | Automatic objections only |
| Reporter | No digits at all outside placeholders; covers every candidate; cites figures; comparisons must be true | Deterministic template |

Placeholders bind words to recorded numbers, and code fills them in:

- `{{ref:SEQ:path}}` is the number at a JSON path in ledger event `SEQ`.
- `{{cmp:SEQ:path|gt|SEQ:path}}` (or `|lt|`) is a comparison that code checks, then writes as
  "above" or "below".
- `{{rule:KEY}}` is a strategy's plain-language rule.

Whole numbers such as `A07` or `20-day` are fine in internal text, so only the Reporter has the
no-digit rule.

## A full research run

`recon run start --config <run.yaml> --run <id>` records the run's settings and model profiles in
the ledger, then drives a LangGraph state machine:

```
harvest → supervisor ⇄ cycle → report → verify → approval → finish
                                           └── (verification failed) ──→ finish
```

- **Cycle.** The Quant proposes, then up to `max_rounds` debate rounds of compile, causality
  check, backtest, Gatekeeper, Risk Manager and Arbiter. An approved strategy asks the holdout,
  and the cycle ends with a one-line **lesson** that code builds from its outcome codes.
- **Supervisor** (code) stops the run when the cycle or strategy budget is spent, enough strategies
  passed the holdout, every allowed family is resting, or the Quant declines twice in a row. The
  per-cycle model-call and cost budgets reset at each cycle.
- **Report and verify.** The Reporter drafts the memo's prose; code adds a card per approved
  strategy (rule, stocks, development metrics against buy-and-hold, yearly stability, cost
  sensitivity, luck tests, objections and answers, holdout pass/fail). The **Claim Verifier**
  resolves every placeholder within this run, checks every comparison, and rejects digits in the
  Reporter's prose and unbound decimals anywhere else. The **consistency check** verifies the hash
  chain, a verdict for every strategy tried, the budgets, and that no sealed holdout figure reached
  the ledger. Any failure ends the run as `inconsistent`; it is never reported as fine.
- **Human gate.** A supervised run waits at `awaiting approval` with the draft at
  `var/runs/<id>/memo.draft.md`. `recon run approve` publishes `memo.md`; `recon run reject` ends
  the run without it. Benchmark autonomy skips the gate and records that it did. Approval never
  triggers the final exam: `recon run final-exam` is a separate, confirmed, single-use command
  that writes a fixed-template `addendum.md`.

LangGraph checkpoints the state to `var/checkpoints.db` after every step; the ledger remains the
audit trail. Every step keys its ledger events, so repeating a step after a crash reuses what it
already recorded instead of trying again or asking a model twice.

| Failure | Response |
|---|---|
| Process killed (`kill -9`, power loss) | `recon run resume` continues from the last finished step |
| `recon run pause` | Stops cleanly after the current step; `resume` continues |
| Evaluator crash or timeout | Restarted (recorded) and the step retried, up to 3 attempts |
| Causality failure | Platform bug: the run halts and is not counted as a rejected strategy |
| Model unavailable or budget spent | The agent's deterministic fallback |
| Missing cassette in replay mode | Fails loudly; resume in `auto` or `live` mode |
| Holdout budget spent | Recorded as not tested; the cycle continues |
| Corrupted ledger | Every run refuses to open |
| A second process on the same run | Refused while the first is alive |

Run status is one of `running`, `paused`, `interrupted`, `awaiting approval`, `approved`,
`rejected`, `complete` (benchmark), `inconsistent` or `halted`.

## Dashboard

`recon dashboard` opens a read-only Streamlit view at <http://localhost:8501>, served on this
machine only, with Streamlit's usage statistics off. It re-reads the ledger every five seconds:

- **Debate:** the Harvester's brief, then one lane per role for every round: the Quant's thesis and
  answers, the plain-language rule and the Gatekeeper's verdict, the Risk Manager's objections by
  severity, and the Arbiter's decision. Model-written text and fallbacks are labelled.
- **Strategies:** everything tried, filterable by decision and by failed check or objection. Pick
  one to see its development metrics, its equity curve against buy-and-hold and its yearly Sharpe.
- **Memo:** the memo with the Claim Verifier's result. Approve and reject run `recon run approve`
  or `recon run reject` itself, so the ledger ends up exactly as it would from the terminal.
- **Reliability:** per agent, first-try validity, repairs, fallbacks with reasons, failovers,
  latency and tokens.
- **All runs:** research runs and agent-free baselines side by side.

The dashboard opens the ledger read-only and reads memo files. It cannot import the evaluator,
price data, the vault, the model layer or the run graph; `tests/test_boundaries.py` walks its
imports to prove it. Run status therefore comes from the ledger alone: a supervised run records
`approval_requested` before it pauses for a human.

## Snapshots are frozen once

Yahoo returns adjusted prices with tiny (~1e-6) differences on every request, so each download
hashes differently. The frozen snapshot, not the download, is the source of truth:
`recon data freeze` refuses to create a second real snapshot with the same name, because that
would quietly reset the trial count and the single-use final exam. Back up `var/snapshots/`.

## Common commands

```bash
recon data freeze --config configs/data.yaml
recon data list
recon tools run volatility_profile --snapshot <snapshot-id>
recon strategy compile configs/strategies/trend_sma_cross.json --snapshot <snapshot-id>
recon strategy backtest configs/strategies/trend_sma_cross.json --snapshot <snapshot-id>
recon world make --base <snapshot-id> --seed 1 --beta 0.2
recon strategy assess configs/strategies/trend_sma_cross.json --snapshot <snapshot-id> --run <run-id>
recon holdout check <approved-strategy.json> --snapshot <snapshot-id> --run <run-id>
recon bench baseline --snapshot <snapshot-id> --run <run-id> --n 60
recon models check
recon agents harvest --snapshot <snapshot-id> --run <run-id>
recon agents cycle --snapshot <snapshot-id> --run <run-id>
recon agents report --snapshot <snapshot-id> --run <run-id>
recon run start --config <run.yaml> --run <run-id>
recon run status [--run <run-id>]
recon run pause --run <run-id>
recon run resume --run <run-id>
recon run inspect --run <run-id>
recon run approve --run <run-id> [--note "..."]
recon run reject --run <run-id>
recon run final-exam --run <run-id> --key <strategy-key>
recon dashboard
recon ledger verify
pytest
```
