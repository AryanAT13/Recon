# Operating Recon

Setup, commands, settings and failure handling. For what the system is and why, start with the
[README](../README.md).

**Contents:**
[Setup](#setup) ·
[Data and worlds](#data-and-worlds) ·
[Judging one strategy](#judging-one-strategy) ·
[Models](#models) ·
[Placeholders](#placeholders) ·
[A research run](#a-research-run) ·
[When things fail](#when-things-fail) ·
[Dashboard](#dashboard) ·
[Experiments](#experiments) ·
[The real-market run](#the-real-market-run) ·
[All commands](#all-commands) ·
[Guarantees](#guarantees-and-where-they-live)

## Setup

Python 3.12 or newer.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

All runtime state lives in `./var`, or in `$RECON_HOME` if it is set:

| Path under `var/` | Contents |
|---|---|
| `snapshots/<id>/` | Frozen prices and their manifest |
| `ledger.db` | The hash-chained event log |
| `vault/<id>.db` | Holdout and final-exam numbers; only the evaluator opens it |
| `cassettes/<run>/` | Recorded model replies |
| `checkpoints.db` | LangGraph state, for resuming |
| `runs/<run>/` | `memo.draft.md`, `memo.md`, `addendum.md` |
| `experiments/` | One complete home per benchmark run |

Model credentials go in `.env`, which git ignores. A variable already exported in the shell wins over
`.env`, so unset stale ones first.

```bash
GEMINI_API_KEY=...
CLOUDFLARE_ACCOUNT_ID=...
CLOUDFLARE_API_TOKEN=...
```

## Data and worlds

```bash
recon data freeze --config configs/data.yaml
recon world make --base <snapshot-id> --seed 1 --beta 0.3
recon data list
```

**A real snapshot is frozen once.** Yahoo returns adjusted prices with differences around one part in
a million on every request, so each download hashes differently. The frozen snapshot is the source
of truth. `recon data freeze` refuses to make a second real snapshot under the same name, because
that would quietly reset the trial count and the single-use final exam. Back up `var/snapshots/`.

**Worlds** are synthetic snapshots built from the development window. β = 0 has no signal. Above
that, short-term momentum is planted. They behave like any other snapshot, so use them for
everything except the one real run.

## Judging one strategy

```bash
recon strategy compile configs/strategies/trend_sma_cross.json --snapshot <snapshot-id>
recon strategy assess configs/strategies/trend_sma_cross.json --snapshot <snapshot-id> --run <run-id>
```

`assess` runs the same path as a debate round, without models, and records each step:

1. Causality check, then a backtest on the development window.
2. Gatekeeper: five quality checks and two luck tests ([mathematics](mathematics.md)).
3. Automatic objections, which always run:

   | Objection | Trigger | Severity |
   |---|---|---|
   | `suspiciously_perfect` | Sharpe above 3, or a win rate above 85% | severe |
   | `deep_drawdown` | Worse than −25% | high |
   | `cost_fragile` | Edge gone at triple costs | high |
   | `too_few_trades` | Fewer than 30 | high |
   | `too_few_assets` | Fewer than 3 traded | high |
   | `concentrated` | Over 60% of gains from three assets | medium |
   | `complex` | Complexity above 10 | medium |
   | `near_duplicate` | Same skeleton as an earlier attempt | medium |

4. Arbiter. Stalled, vetoed or severe ends the cycle. A passed gate with no high-severity objection
   approves. Anything else is revised until the rounds run out.

Only a strategy approved in the current run on that snapshot may spend a holdout query.

## Models

Model names live only in [`configs/models.yaml`](../configs/models.yaml):

| Profile | Model | Use |
|---|---|---|
| `gemini-lite` | Gemini 3.5 Flash-Lite | Primary |
| `gemini-flash` | Gemini 3.6 Flash | Stronger, optional |
| `cf-qwen` | Cloudflare Qwen 3.8 27B | Backup |
| `cf-llama` | Cloudflare Llama 3.3 70B | Comparison |

```bash
recon models check                              # one tiny call per profile
RECON_PRIMARY_PROFILE=cf-llama recon run start --config <run.yaml> --run <run-id>
RECON_BACKUP_PROFILE=none recon run start --config <run.yaml> --run <run-id>
```

A profile's `options` are added to every request sent to an OpenAI-compatible provider. Qwen's
thinking is switched off this way: on long prompts it outlasted the 90-second timeout and spent its
whole output budget before writing any JSON.

Every live call goes through the same steps:

- **Leak check.** The prompt is scanned for tickers, company names, calendar dates and dollar amounts.
- **Budget.** The per-cycle call budget is checked before the call is made.
- **Pacing.** Calls are spaced per provider, 4.5 seconds apart for Gemini.
- **Retries.** Rate limits and server errors back off exponentially with jitter, and honour the
  delay the server asks for.
- **Failover.** A spent daily quota, a rejection or repeated failures move the call to the backup. A
  spent quota keeps the primary off until the process ends.

Replies are JSON, checked against a schema and the role's own rules. Errors go back to the model up to
`max_repairs` times. After that a deterministic fallback takes over.

### Recorded replies

Set with `--llm-mode` or `$RECON_LLM_MODE`:

| Mode | Behaviour |
|---|---|
| `auto` (default) | Use a saved reply if there is one, otherwise call and save |
| `live` | Call the model and save nothing |
| `record` | Call the model and save every reply |
| `replay` | Use saved replies only; a missing one fails loudly |

Prompts cite ledger event numbers, so an exact replay needs a fresh ledger: point `$RECON_HOME` at a
new folder that holds the snapshot and the cassettes. A replay takes the same path as the live run. A
recorded outage is replayed as an outage, and replayed calls count against the budget.

## Placeholders

| Syntax | Filled with |
|---|---|
| `{{ref:SEQ:path}}` | The number at a JSON path in ledger event `SEQ` |
| `{{cmp:SEQ:path\|gt\|SEQ:path}}` (or `\|lt\|`) | "above" or "below", if the comparison is true |
| `{{rule:KEY}}` | A strategy's rule in plain language |

Whole numbers such as `A07` or `20-day` are allowed in internal text. Decimals and percentages are
not, outside a placeholder. The Reporter may not write any digit.

## A research run

Copy [`configs/run.example.yaml`](../configs/run.example.yaml) and set its `snapshot`.

```bash
recon run start --config <run.yaml> --run <run-id>
recon run status --run <run-id>
recon run inspect --run <run-id>
recon run approve --run <run-id> --note "read it, agreed"
```

| Setting | Meaning |
|---|---|
| `autonomy` | `supervised` waits for a human; `benchmark` skips the gate and records that it did |
| `brief` | Themes, allowed strategy families and preferences shown to the agents |
| `budgets.max_cycles`, `max_strategies`, `max_rounds` | Limits on the search |
| `budgets.max_model_calls_per_cycle`, `max_cost_per_cycle_usd` | Limits on spending, reset each cycle |
| `budgets.promote_target` | Stop after this many holdout passes |
| `seed` | Drives asset labels, bootstrap and noise |

The Supervisor stops a run when a budget is spent, the promotion target is reached, every allowed
family is resting, or the Quant declines twice in a row. A family rests for three cycles after two in
a row that led nowhere.

Verification must succeed before anyone is asked to approve. The Claim Verifier fills and checks every
placeholder. The consistency check confirms the hash chain, one verdict per strategy tried, the
budgets, and that no sealed holdout figure reached the ledger. A failure ends the run as
`inconsistent`.

**Statuses:** `running`, `paused`, `interrupted`, `awaiting approval`, `approved`, `rejected`,
`complete` (benchmark), `inconsistent`, `halted`.

## When things fail

| Failure | Response |
|---|---|
| Process killed or power lost | `recon run resume` continues from the last finished step |
| `recon run pause` | Stops after the current step; `resume` continues |
| Evaluator crash or timeout | Restarted and recorded; the step is tried up to 3 times |
| A causality failure | Treated as a platform bug: the run halts, and no strategy is blamed |
| Model unavailable or budget spent | The agent's deterministic fallback |
| Missing recording in replay mode | Fails loudly; resume in `auto` or `live` |
| Holdout budget spent | Recorded as not tested; the cycle continues |
| Corrupted ledger | Every run refuses to open |
| A second process on the same run | Refused while the first is alive |

## Dashboard

```bash
recon dashboard --port 8501
```

Served on this machine only, with Streamlit's usage statistics off. It opens the ledger read-only and
refreshes every five seconds while **Live** is on. The run picker lists this home's runs and every
research run under `experiments/`.

| View | Shows |
|---|---|
| Operations | Provenance ring, gauntlet, search discipline, decision trace, flight recorder |
| Debate | The brief, then every round across Quant, Gatekeeper, Risk Manager and Arbiter |
| Strategies | Everything tried, with filters; equity, rule, gate readout, luck tests, costs, yearly results |
| Trace | The run as a one-line-per-decision log, with a text filter and download |
| Memo | The memo, the verifier's result, every cited figure, and the approve and reject buttons |
| Reliability | Per agent: first-try validity, repairs, fallbacks with reasons, latency, tokens |
| Benchmarks | Rates with intervals, and one mark per benchmark run |
| All runs | Research runs and random-search baselines side by side |

Approve and reject call `recon run approve` and `recon run reject`, so the ledger ends up exactly as it
would from the terminal. Approval never starts the final exam.

## Experiments

An experiment is a YAML file in [`configs/experiments/`](../configs/experiments): synthetic worlds
crossed with arms. An arm is a research run or random search, optionally changed in one way. Every run
gets its own home with its own ledger and vault, so no run affects another's trial count.

```bash
recon experiment run configs/experiments/null_world.yaml
recon experiment report configs/experiments/{null_world,planted_power,debate_ablation,model_reliability,reproducibility}.yaml --out RESULTS.md
```

Those five make up [RESULTS.md](../RESULTS.md). `smoke` is left out of it.

| Config | Question |
|---|---|
| `null_world` | How often is something found when nothing is there? |
| `planted_power` | How strong must a signal be before it is found? |
| `debate_ablation` | What does the debate add? |
| `model_reliability` | How does each model do alone? |
| `reproducibility` | Do two replays give identical ledgers and the original conclusions? |
| `smoke` | Does everything work end to end? |

Running the same command again resumes. A step that reached no model at all, such as during a quota
outage, is reported apart and left out of validity rates. A run where at least half the steps reached
no model is left out of the summary: delete its folder and run it again once the quota resets.

A research run in the benchmark made 4 to 25 model calls, 12 on average, at free-tier pacing. Recorded replies
make every rerun free.

### Redrawing the figures

```bash
python docs/evidence.py
```

Needs the five experiments above and the real-market run, recorded as `real-v1`. Reads
`$RECON_HOME`, runs the timing, forecast and look-ahead measurements on synthetic worlds, and
writes `docs/assets/*.svg` and [`docs/evidence.json`](evidence.json). It opens ledgers read-only and
asks nothing of the holdout. The dashboard screenshots are taken by hand.

## The real-market run

A human's job, done once, after the experiments:

1. `recon run start` on the real snapshot, with `autonomy: supervised`.
2. Read the memo, then approve or reject it.
3. Only if it was approved and a strategy passed the holdout, take the single
   `recon run final-exam` and read its addendum.

The trial count, the 40 holdout queries and the final exam belong to the snapshot and are shared by
every run on it, which is why experiments always use synthetic worlds.

## All commands

```bash
recon data freeze --config configs/data.yaml
recon data list
recon data verify <snapshot-id>
recon world make --base <snapshot-id> --seed 1 --beta 0.2
recon world reference
recon tools list
recon tools run volatility_profile --snapshot <snapshot-id>
recon config check <run.yaml>
recon strategy compile <strategy.json> --snapshot <snapshot-id>
recon strategy backtest <strategy.json> --snapshot <snapshot-id>
recon strategy assess <strategy.json> --snapshot <snapshot-id> --run <run-id>
recon holdout check <approved-strategy.json> --snapshot <snapshot-id> --run <run-id>
recon holdout exam <approved-strategy.json> --snapshot <snapshot-id> --run <run-id>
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
recon experiment run <experiment.yaml>
recon experiment report <experiment.yaml>... --out RESULTS.md
recon ledger show [--run <run-id>] [--kind <kind>]
recon ledger verify
recon dashboard
```

## Guarantees and where they live

| Failure mode | Guarantee | Where |
|---|---|---|
| Invented numbers | Prose cites ledger figures by placeholder; code fills and checks them | `agents/refs.py`, `orchestrator/memo.py` |
| Malformed or unsafe output | A restricted language, schema checks, repairs, fallbacks | `strategy/`, `agents/base.py` |
| Look-ahead | Next-open execution, and a causality check for every strategy | `evaluator/causality.py` |
| Data leakage | Only the evaluator reads prices; the holdout says only pass or fail | `evaluator/`, `tests/test_boundaries.py` |
| P-hacking | Every trial counted per snapshot; two luck tests | `judge/gatekeeper.py` |
| Memorized tickers and dates | Random labels, day counts, a leak check on every prompt | `anonymize.py` |
| Runaway loops | Budgets checked before each call; stall detection; resting families | `orchestrator/supervisor.py` |
| Rewriting history | An append-only, hash-chained ledger | `ledger.py` |
| Fragility | Checkpoints, idempotent steps, resume, a final consistency check | `orchestrator/graph.py` |
| Over-trusting a model | Code decides every verdict; a human approves the memo | `judge/arbiter.py`, approval step |

The evaluator has no memory cap. These barriers protect against bugs, design leaks and misbehaving
model output. They do not resist a determined person with full access to the machine.
