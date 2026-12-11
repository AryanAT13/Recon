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

Runtime state (snapshots, ledger) lives in `./var`, or in `$RECON_HOME` if set.

## Layout

| Path | Purpose |
|---|---|
| `src/recon/config.py` | Run settings (brief, budgets, model, autonomy) and seed derivation |
| `src/recon/ledger.py` | Append-only, hash-chained SQLite event log |
| `src/recon/data/` | Snapshot download, validation, freezing, window split, synthetic worlds |
| `src/recon/anonymize.py` | Per-run asset labels and the outbound-text leak lint |
| `src/recon/strategy/` | Restricted strategy language, compiler (validate, canonicalize, fingerprint, describe), random sampler |
| `src/recon/evaluator/` | Isolated evaluator process: the only code that loads prices; indicators, backtester, causality check |
| `src/recon/cli.py` | `recon` command line |
| `configs/` | Snapshot and run configuration |

## Integrity boundaries

- Only `recon.data`, `recon.evaluator.server` and the CLI may import the price-loading modules;
  `tests/test_boundaries.py` enforces this.
- The evaluator loads only the development window and returns anonymized, dimensionless statistics.
- The ledger rejects updates and deletes, and `recon ledger verify` detects edits made around that.

These barriers protect against bugs, design leaks and misbehaving model output. They do not
resist a determined person with full access to the machine.

## Rules of the road

Fixed in code and not configurable by agents: a signal formed at one day's close trades at the
next day's open; a flat 10 bp cost is charged on every unit of capital traded; positions are
long-only with equal weight per basket slot; each strategy is compared against holding the same
basket under the same accounting. The evaluator refuses to backtest a strategy until it has
passed the causality check in the same session.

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
recon ledger verify
pytest
```
