<p align="center">
  <img src="docs/assets/hero.svg" width="100%" alt="Recon. Models propose, code disposes. A recorded research run drawn as a ring of 165 ledger events.">
</p>

<p align="center">
  <a href="pyproject.toml"><img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-3f97bd?style=flat-square&labelColor=0f1113"></a>
  <a href="src/recon/orchestrator/graph.py"><img alt="Orchestrated with LangGraph" src="https://img.shields.io/badge/orchestration-LangGraph-3f97bd?style=flat-square&labelColor=0f1113"></a>
  <a href="RESULTS.md"><img alt="50 benchmark runs" src="https://img.shields.io/badge/benchmark-50%20runs-c98a30?style=flat-square&labelColor=0f1113"></a>
  <a href="#limitations"><img alt="Research only, not investment advice" src="https://img.shields.io/badge/research%20only-not%20advice-8f959b?style=flat-square&labelColor=0f1113"></a>
</p>

<p align="center">
  <a href="#the-problem">Problem</a> ·
  <a href="#what-happened-when-we-measured-it">Results</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#the-agents">Agents</a> ·
  <a href="#the-mathematics">Mathematics</a> ·
  <a href="#the-real-market-run">Real-market run</a> ·
  <a href="#the-dashboard">Dashboard</a> ·
  <a href="#run-it">Run it</a> ·
  <a href="#limitations">Limitations</a>
</p>

Recon is a research desk made of language models. One describes the market, one invents trading
strategies, one attacks them, and one writes the memo. None of them can decide anything. Every
number, verdict, budget and stop belongs to deterministic code, and every step is recorded on a
hash-chained ledger that can be replayed exactly.

It is built to do one thing that is hard for both people and models: **say "nothing here" when
nothing is there.**

## The problem

Test enough trading strategies and one will look brilliant by luck. Language models make this
worse in three ways: they produce ideas without tiring, they argue convincingly for bad ones, and
they invent numbers.

We measured the first problem. We took markets with no signal in them at all, tried 60 random
strategies in each, and kept any whose Sharpe ratio was positive and beat buy-and-hold. That is a
common way to read a backtest. It found a "winner" in **10 out of 10** searches.

Recon runs the same searches through a chain of checks that each answer one question:

| Question | Who answers it |
|---|---|
| Is this rule even valid, and have we seen it before? | [Compiler](src/recon/strategy/compiler.py) |
| Did it use information from the future? | [Causality proof](src/recon/evaluator/causality.py) |
| Is it good after costs, in most years, against doing nothing? | [Five quality checks](src/recon/judge/gatekeeper.py) |
| Could the best of everything tried so far look this good by luck? | [Two luck tests](src/recon/judge/gatekeeper.py) |
| What is wrong with it? | [Risk Manager](src/recon/judge/risk.py), then the [Arbiter](src/recon/judge/arbiter.py) |
| Does it hold up on data nobody has seen? | [Sealed holdout](src/recon/evaluator/holdout.py) |
| Is every number in the write-up real? | [Claim Verifier](src/recon/orchestrator/memo.py) |

## What happened when we measured it

The benchmark is 50 runs on synthetic markets where the truth is known by construction. A *null*
world has no signal. A *planted* world hides short-term momentum of strength β. On a null world
any acceptance is a false discovery. On a planted world it is a detection.

<p align="center"><img src="docs/assets/benchmark.svg" width="100%" alt="Share of runs that accept a strategy, by world and by rule, with 95 percent intervals"></p>

| | False discoveries, no signal | Detections, β = 0.3 |
|---|---|---|
| **Recon's crew of models** | **0 of 15** runs (95% CI 0–20%) | **12 of 15** runs (55–93%) |
| Random search through Recon's gates | 0 of 10 | 2 of 2 |
| Naive rule on the crew's strategies | 6 of 15 | 15 of 15 |
| Naive rule on random search | 10 of 10 | 2 of 2 |

The filter that rejects everything in noise still lets a real signal through. The next figure
shows where strategies die. In noise, 40 of 661 pass every ordinary quality check. None pass the
luck tests.

<p align="center"><img src="docs/assets/funnel.svg" width="100%" alt="Strategies left after each layer in three markets: no signal, planted signal, real market"></p>

<details>
<summary><b>Every run in the benchmark</b></summary>
<br>
<p align="center"><img src="docs/assets/runs.svg" width="100%" alt="One mark per benchmark run, showing whether anything passed the holdout"></p>

Worlds repeat across experiments, so pooled runs are not fully independent and the intervals are
somewhat optimistic. Full tables, failures included, are in [RESULTS.md](RESULTS.md).
</details>

**What the benchmark does not show.** A full debate did no better than a single round with no risk
review: both detected 2 of 2 planted signals, and neither raised a false alarm. Two runs per arm
cannot settle the question, but nothing here proves the debate earns its cost. The protection comes
from the gates. What the models add is aim: the crew tried 1 to 7 strategies per run, where random
search tried 60.

## Architecture

<p align="center"><img src="docs/assets/architecture.svg" width="100%" alt="System architecture: hosted models behind a router, an orchestrator process, an isolated evaluator process, a hash-chained ledger, a dashboard and a human"></p>

**Follow one idea through it.**

1. The evaluator computes statistics of the market and returns them without names, dates or prices.
   Assets are called `A07`, and the labels depend on the run's seed.
2. The **Harvester** turns them into a brief, citing the tool call behind each figure.
3. The **Quant** proposes a thesis and a rule, written as data in a restricted language.
4. The **Compiler** validates it, reduces it to a canonical form and gives it a fingerprint.
5. The **causality proof** recomputes every signal with the future removed. Only then is a backtest
   allowed.
6. The **backtester** returns statistics to the orchestrator. Prices never cross that line.
7. The **Gatekeeper** applies five quality checks and two luck tests.
8. The **Risk Manager** adds objections on top of automatic ones it cannot remove.
9. The **Arbiter** decides by fixed rules. An approved strategy may ask the sealed **holdout**,
   which answers with one bit.
10. The outcome becomes a one-line lesson, and the **Supervisor** starts another cycle or stops.
11. When the budgets or the ideas run out, the **Reporter** is asked for a memo.
12. It writes prose with placeholders where numbers belong.
13. The **Claim Verifier** fills each one from the ledger and checks it. A human signs or rejects
    the result.

Three boundaries carry the design:

- **Process.** Only the evaluator opens price files. The orchestrator speaks to it in JSON lines
  over a pipe. [`tests/test_boundaries.py`](tests/test_boundaries.py) walks the import graph to
  check that no other module can reach the prices.
- **Authority.** A model's output is always a proposal. It is parsed, checked against a schema and
  the role's own rules, sent back for repair up to twice, and then replaced by a deterministic
  fallback.
- **Memory.** The ledger is the only source of truth. The dashboard, the memo and the recorded
  results on this page all read from it.

### The run as a state machine

```mermaid
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#0f1113", "primaryTextColor": "#f1efe9", "primaryBorderColor": "#3f97bd", "lineColor": "#8f959b", "edgeLabelBackground": "#0f1113", "tertiaryColor": "#0f1113"}}}%%
flowchart LR
    H[harvest]:::model --> S{supervisor}
    S -->|next cycle| C[debate cycle]:::model
    C -->|lesson| S
    S -->|stop| R[report]:::model
    R --> V[verify]
    V -->|all claims hold| A[approval]:::human
    V -->|any claim fails| F([finish])
    A --> F
    classDef default color:#f1efe9
    classDef model stroke:#c98a30,color:#f1efe9,fill:#0f1113
    classDef human stroke:#f1efe9,color:#f1efe9,fill:#0f1113
```

It is a LangGraph graph with a SQLite checkpoint after every step
([`graph.py`](src/recon/orchestrator/graph.py)). Each step writes its events under fixed keys, so a
run killed at any point resumes without asking a model twice or counting a trial twice.

## The agents

| Agent | Writes | Rules it must follow | If it keeps failing |
|---|---|---|---|
| [Harvester](src/recon/agents/harvester.py) | A market brief | Cite the tool call behind each figure | A rule-based brief |
| [Quant](src/recon/agents/quant.py) | A thesis and a rule | It must compile, stay in an open strategy family, and answer every objection | A family template, then withdrawal |
| [Risk Manager](src/recon/agents/risk_manager.py) | Objections with evidence | Cite real events; no unbound decimals; a veto needs a reason | Automatic objections only |
| [Reporter](src/recon/agents/reporter.py) | The memo's prose | No digits at all outside placeholders | A fixed template |

### One debate round

```mermaid
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#0f1113", "primaryTextColor": "#f1efe9", "primaryBorderColor": "#3f97bd", "lineColor": "#8f959b", "actorBkg": "#0f1113", "actorTextColor": "#f1efe9", "actorBorder": "#3f97bd", "signalColor": "#8f959b", "signalTextColor": "#8f959b", "labelBoxBkgColor": "#0f1113", "labelBoxBorderColor": "#3f97bd", "labelTextColor": "#f1efe9", "loopTextColor": "#8f959b"}}}%%
sequenceDiagram
    participant Q as Quant
    participant C as Compiler
    participant E as Evaluator
    participant G as Gatekeeper
    participant R as Risk Manager
    participant A as Arbiter
    loop up to 3 rounds
        Q->>C: thesis and rule as JSON
        C-->>Q: errors to repair, if any
        C->>E: canonical rule
        E->>E: causality proof, then backtest
        E->>G: statistics
        G->>R: verdict and automatic objections
        R->>A: objections bound to evidence
        A-->>Q: revise, and answer every objection
    end
    A->>E: approved, so ask the holdout
    E-->>A: pass or fail
```

The Arbiter is plain code. This is the heart of [`arbiter.py`](src/recon/judge/arbiter.py):

```python
if stalled:
    return Decision(action="end", reason="stalled: the proposal did not meaningfully change")
if veto:
    return Decision(action="end", reason="vetoed by the Risk Manager")
if severe:
    return Decision(action="end", reason=f"severe objection: {', '.join(severe)}")
if gate_passed and not blocking:
    return Decision(action="approve", reason="clean pass: gate passed with no blocking objections")
```

The Risk Manager can end an idea. It can never approve one.

### A recorded exchange

Cycle 3 of the benchmark run `crew-b030-s2`, in a market with a hidden momentum effect that no agent
was told about. The model text is shortened; the numbers are as recorded.

| Speaker | Source | On the ledger |
|---|---|---|
| Quant | model | *"Given the strong positive correlation between volume spikes and absolute returns across the universe, combining a price breakout to new 50-day highs with high relative volume […] ensures participation only in authenticated momentum moves."* |
| Compiler | code | Enter when the close is above the prior 50-day high and volume relative to its 10-day average is above 1.5. Exit when the prior 15-day low is above the close. Stop out 3 average true ranges below the entry price. Exit after at most 30 days. |
| Evaluator | code | Causal. Sharpe 1.85 against −0.01 for buy-and-hold, 631 trades, worst drawdown −7.4% |
| Gatekeeper | code | **Pass.** Deflated Sharpe P > 0.999 after 7 trials, reality check p = 0.002 |
| Risk Manager | model | *"The strategy maintains a very low exposure of* `{{ref:66:result.exposure}}`*, indicating capital is underutilized […]"* |
| Arbiter | code | **Approve.** Gate passed with no blocking objections |
| Holdout | code | **Pass** |

### Why a model cannot invent a result

Agents never type a result. They cite it, and code fills it in:

| Placeholder | Meaning |
|---|---|
| `{{ref:66:result.metrics.sharpe}}` | The number at that path in ledger event 66 |
| `{{cmp:66:result.metrics.sharpe\|gt\|66:result.benchmark.sharpe}}` | A comparison that code checks, then writes as "above" or "below" |
| `{{rule:9e0b6657bc20c662}}` | That strategy's rule in plain language |

Two real rejections, as recorded:

```text
real-v1 #104         risk_manager   gemini-3.5-flash-lite
  wrote      "... a deflated Sharpe confidence of 0.005 ..."
  rejected   objections.0.message: write '0.005' as a {{ref:...}} placeholder

llama-b000-s1 #74    reporter       llama-3.3-70b-instruct
  compared   72:failures.beats_buy_and_hold  gt  72:failures.beats_buy_and_hold
  rejected   comparison is false
```

Each model also worked alone on the same three worlds:

| Model | Steps valid first time | Replies rejected for an unbound or false figure | Fallbacks |
|---|---|---|---|
| Gemini 3.5 Flash-Lite | 13 of 20 | 1 of 27 | 0 |
| Qwen 3.8 27B | 17 of 26 | **16 of 42** | 5 |
| Llama 3.3 70B | 27 of 33 | 1 of 42 | 3 |

All nine memos still verified. A less reliable model cost more repairs and fallbacks, but no
unverified figure reached a memo.

## The mathematics

Every formula, its assumptions and the function that implements it are in
[docs/mathematics.md](docs/mathematics.md). This is the path from prices to a verdict:

```mermaid
%%{init: {"theme": "base", "themeVariables": {"primaryColor": "#0f1113", "primaryTextColor": "#f1efe9", "primaryBorderColor": "#3f97bd", "lineColor": "#8f959b", "edgeLabelBackground": "#0f1113"}}}%%
flowchart LR
    P[prices] --> I[indicators]
    I --> K{causality<br/>proof}
    K --> B[net daily<br/>returns]
    B --> X[active<br/>returns]
    X --> D[deflated<br/>Sharpe]
    X --> W[reality<br/>check]
    N[(every trial<br/>ever made)] --> D
    N --> W
    B --> Q[five quality<br/>checks]
    D --> G{gate}
    W --> G
    Q --> G
```

### Proving a signal does not see the future

Let $x_t(D)$ be any indicator, entry or exit series computed on data $D$. For nine cut days $c$ it
is recomputed twice: once with everything after $c$ deleted, and once with everything after $c$
replaced by an unrelated random walk $\eta$. Nothing up to $c$ may change:

```math
x_t(D) \;=\; x_t\big(D_{\le c}\big) \;=\; x_t\big(D_{\le c} \oplus \eta_{> c}\big)
\qquad \text{for every } t \le c
```

A strategy that fails cannot be backtested at all ([`causality.py`](src/recon/evaluator/causality.py)).

It is a test at chosen days, not a formal proof, so we attacked it. We broke the indicators on
purpose, in 14 ways, and measured what each bug did to a backtest:

<p align="center"><img src="docs/assets/lookahead.svg" width="100%" alt="Fourteen injected look-ahead bugs: effect on backtest Sharpe and whether the causality check caught them"></p>

This was the most useful surprise in the project. Only 2 of the 14 bugs made a simple test rule look
clearly better. The rest changed little or made it look worse, so an alarm for "suspiciously good
results" would have missed them. The causality check caught all 14.

### Returns a strategy has to earn

Signals formed at one day's close trade at the next day's open, and every unit of capital traded
pays 10 basis points. A long-only rule in a rising market earns money by existing, so the luck
tests use *active* returns: the strategy minus its average exposure $\bar e$ to the same basket.

```math
a_t \;=\; r_t - \bar e \, b_t
```

### Deflated Sharpe: is it better than the luckiest of N?

If none of $N$ strategies has skill, the best of them still shows a positive Sharpe. Over $T$ days
its expected value is

```math
\mathrm{SR}_0 \;=\; \sqrt{\tfrac{1}{T}}\,
\Big[(1-\gamma)\,\Phi^{-1}\!\big(1-\tfrac{1}{N}\big) + \gamma\,\Phi^{-1}\!\big(1-\tfrac{1}{Ne}\big)\Big]
```

where $\gamma$ is Euler's constant. The probability that the true Sharpe beats that bar, corrected
for skew $\gamma_3$ and kurtosis $\gamma_4$, is

```math
P \;=\; \Phi\!\left(\frac{(\widehat{\mathrm{SR}}-\mathrm{SR}_0)\,\sqrt{T-1}}
{\sqrt{1-\gamma_3\,\widehat{\mathrm{SR}}+\tfrac{\gamma_4-1}{4}\,\widehat{\mathrm{SR}}^{\,2}}}\right)
\;\ge\; 0.95
```

$N$ counts every distinct strategy ever tried on that market, across all runs. Trying again makes
the bar higher, not lower. In [`gatekeeper.py`](src/recon/judge/gatekeeper.py):

```python
first = _NORMAL.inv_cdf(1 - 1 / n_trials)
second = _NORMAL.inv_cdf(1 - 1 / (n_trials * math.e))
return math.sqrt(variance) * ((1 - EULER_GAMMA) * first + EULER_GAMMA * second)
```

Does the formula describe real luck? We ran ten separate searches of 60 random strategies on noise.
The formula puts the luckiest at 0.84. The searches ended between 0.27 and 0.95, and two of the ten
finished above the bar. Most fall short because trading costs pull skill-free strategies below zero,
so in practice the test leans strict.

<p align="center"><img src="docs/assets/luck.svg" width="100%" alt="Best Sharpe found so far in ten searches of noise and two of planted signal, against the expected-maximum formula"></p>

### Reality check: is it better than the luckiest resample?

The second test assumes less. It removes every strategy's average return, resamples the calendar in
blocks of about ten days so that volatility clusters survive, and records the best t-statistic among
all $N$ strategies in each of $B = 500$ resamples:

```math
p \;=\; \frac{1 + \#\{\, b : \max_{i \le N} t^{*}_{i,b} \ge t \,\}}{B+1} \;\le\; 0.05
```

All strategies share the same resampled days, so their correlations are kept. The test follows
[White (2000)](https://doi.org/10.1111/1468-0262.00152), with the stationary bootstrap of Politis
and Romano (1994). The deflated Sharpe follows Bailey and López de Prado (2014).

<p align="center"><img src="docs/assets/verdicts.svg" width="100%" alt="Both luck tests for a rejected real-market strategy and an approved planted-signal strategy"></p>

**A worked example.** The top row is the strategy with the best Sharpe that the desk found in the
real market. Its 1.12 beat buy-and-hold's 1.07, and it passed all five quality checks. But it was
invested 93% of the time, and against holding 93% of the basket it lost:

| Step | Value |
|---|---|
| Days $T$, trials $N$, exposure $\bar e$ | 2,816, 11, 0.928 |
| Active Sharpe, daily (yearly) | −0.0172 (−0.27) |
| Skew $\gamma_3$, kurtosis $\gamma_4$ | −1.42, 211.4 |
| Luck bar, daily (yearly) | 0.0306 (0.49) |
| $z$, then $P$ | −2.54, then **0.005** |
| Reality check | t = −0.91, **p = 1.000** |

### A holdout that gives away one bit

The holdout compares edge, meaning Sharpe minus buy-and-hold Sharpe, and adds noise that is fixed
for each strategy. Asking twice returns the same answer, and a near miss looks like any other:

```math
\text{pass} \iff E_{\text{holdout}} + \varepsilon \;\ge\; \max\big(0.2,\; 0.3\,E_{\text{dev}}\big),
\qquad \varepsilon \sim \mathrm{Laplace}(0,\,0.15)
```

The budget is 5 questions per run and 40 per market, ever. The numbers behind the answer never leave
the evaluator ([`holdout.py`](src/recon/evaluator/holdout.py)).

### A learned signal under the same rules

`ml_forecast` is a ridge regression across all assets on recent returns, volatility, volume and
range position. It is refit every 21 days, only on rows whose outcome was already known that day.
To the rest of the system it is one more indicator: proven causal, then judged like any other.

<p align="center"><img src="docs/assets/forecast.svg" width="100%" alt="Average realized return by forecast decile, on noise and on a planted signal"></p>

## The real-market run

After the benchmark, the desk got one supervised run on real data: 50 large US stocks over 2,816
development days, from 2010 to 2021.

<p align="center"><img src="docs/assets/gauntlet-real.svg" width="100%" alt="Every real-market strategy across seven checks; all fail both luck tests"></p>

It judged 16 strategies over 12 cycles and approved none. Fifteen had a lower Sharpe than simply
holding the basket. The sixteenth is the worked example above. The memo says so plainly, every
figure in it was verified, and a human signed it. The holdout was never asked, and the final exam is
still sealed.

For comparison, the same seven checks in a world where a signal exists:

<p align="center"><img src="docs/assets/gauntlet-planted.svg" width="100%" alt="Strategies in a planted-signal world; one is approved and passes the holdout"></p>

<details>
<summary><b>The whole run, step by step</b></summary>
<br>
<p align="center"><img src="docs/assets/provenance.svg" width="100%" alt="Provenance ring of the real-market run: 165 events and 345 links"></p>
<p align="center"><img src="docs/assets/timeline.svg" width="100%" alt="Timeline of the real-market run by agent and component"></p>
<p align="center"><img src="docs/assets/search.svg" width="100%" alt="Active Sharpe of each real-market strategy against the rising luck bar"></p>

52 model calls, 94,498 tokens in and 15,050 out, about six and a half minutes of work, then 22
minutes waiting for a human to read the memo.
</details>

## The ledger

Every event stores the hash of the one before it, so history cannot be edited quietly:

```math
h_n \;=\; \mathrm{SHA256}\big(h_{n-1},\; n,\; \text{run},\; \text{kind},\; \text{key},\; \text{payload}\big)
```

We tried to improve the best strategy's Sharpe from 1.1171 to 1.4171 on a copy of the real ledger
(commands shortened):

```console
$ recon ledger verify
ok: 165 events, head 9f28d32c2278911ebaa354666f229054861aa5b081ccd3cc2d81b52a07a14c85

$ sqlite3 ledger.db "update events set payload = ... where seq = 103"
Error: ledger is append-only

$ sqlite3 ledger.db "drop trigger events_no_update; update events set payload = ... where seq = 103"
$ recon ledger verify
LedgerCorrupted: ledger corrupted at seq 103: content does not match its hash
```

Timestamps are left out of the hash, so replaying the recorded model replies reproduces the same
chain. The benchmark replayed two runs twice each. Both pairs ended on the same final hash, with the
same conclusions as the live run.

## The dashboard

Amber and serif for what a model wrote, blue and monospace for what code computed, rose for failure.
The page re-reads the ledger every five seconds, and nothing on it is simulated.

<p align="center"><img src="docs/assets/dashboard-operations.png" width="100%" alt="Operations view: provenance ring, gauntlet, search discipline, decision trace and flight recorder"></p>

**Operations** shows the whole run at once. In the ring, each tick is an event, each needle is a
model call as long as it took, and each chord links a step to the evidence it used. Hover any mark
for its event, or click a strategy to select it.

<p align="center"><img src="docs/assets/dashboard-strategy.png" width="100%" alt="Strategy view: equity, rule, gatekeeper readout, both luck tests, costs and yearly Sharpe"></p>

**Strategies** opens any idea down to its luck tests. The reality-check histogram is recomputed from
the ledger, not stored.

<p align="center"><img src="docs/assets/dashboard-debate.png" width="100%" alt="Debate view: each round across Quant, Gatekeeper, Risk Manager and Arbiter"></p>

**Debate** lays out each round by role. **Trace**, **Memo** (with the approve and reject buttons),
**Reliability**, **Benchmarks** and **All runs** cover the rest. The dashboard is read-only and
cannot import the evaluator, the price data or the model layer.

## Run it

Python 3.12 or newer.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Put model keys in `.env`, which git ignores. The benchmark and the real-market run both used free
tiers:

```bash
GEMINI_API_KEY=...
CLOUDFLARE_ACCOUNT_ID=...
CLOUDFLARE_API_TOKEN=...
```

Start on a synthetic world, so that the real market's budgets stay untouched:

```bash
recon data freeze --config configs/data.yaml                # once: download and freeze prices
recon world make --base <snapshot-id> --seed 1 --beta 0.3   # a market with a hidden signal
recon run start --config <run.yaml> --run demo              # copy configs/run.example.yaml
recon dashboard                                             # watch it, then approve or reject
```

Model replies are saved as they arrive, so `--llm-mode replay` can run the same research again with
no network, no keys and no cost.

Every command, setting, status and recovery step is in [docs/operations.md](docs/operations.md). To
repeat the benchmark:

```bash
recon experiment run configs/experiments/null_world.yaml    # one of five; each can be resumed
python docs/evidence.py                                     # redraw this page from the ledgers
```

### Where the time goes

<p align="center"><img src="docs/assets/speed.svg" width="100%" alt="Latency of model calls and deterministic steps on a log scale"></p>

On an Apple M1 laptop with 8 GB of memory, proving, backtesting and bootstrapping a strategy takes
about a quarter of a second. One model reply takes seconds. Being careful is the cheap part.

## Code map

```text
src/recon/
├── data/           download, validate, freeze and split prices; build synthetic worlds
├── anonymize.py    random asset labels and the leak check on every prompt
├── strategy/       the restricted language, its compiler, and a random sampler
├── evaluator/      the only process that opens prices: indicators, backtester,
│                   causality proof, sealed holdout, final exam
├── judge/          Gatekeeper, automatic objections, Arbiter
├── llm/            providers, pacing, retries, failover, recorded replies
├── agents/         four roles, versioned prompts, repairs, fallbacks, placeholders
├── orchestrator/   the run graph, Supervisor, memo, Claim Verifier, ledger views
├── bench/          random search, the baseline without models
├── experiments/    declarative benchmark, resumable runner, results report
├── dashboard/      the interface, and the figures it shares with this README
└── ledger.py       append-only, hash-chained event log
```

### Decisions worth explaining

| Decision | Reason |
|---|---|
| Strategies are data, not code | Generated Python could read files or hide a look-ahead. A small typed language can be checked, compared and described exactly |
| Prices live in another process | An agent cannot leak what its process never holds |
| Every trial counts, across runs | Restarting the search must not reset the statistics |
| Small free models first | If the design is sound, it should not need a brilliant model. Switching is one line in [`models.yaml`](configs/models.yaml) |
| SQLite for everything | One file to copy, verify and replay, and no services to run |
| A failed check ends a run as `inconsistent` | A run that cannot prove its own record should never be reported as fine |

## Limitations

- **A bound number can still be the wrong number.** After the rejection of event 104 shown above,
  the same model replied with a valid citation of the wrong figure: it called a Sharpe ratio a
  "confidence". Code guarantees that each number is real and each comparison is true. It cannot
  guarantee that the sentence around it makes sense.
- **The benchmark is small.** At β = 0.1 and 0.2 there are two crew runs each, and the intervals
  show it.
- **Synthetic worlds are simple.** They keep the correlations between assets but shuffle the days,
  so they test the statistics, not whether any edge is realistic.
- **The universe is today's large companies.** Firms that failed along the way are missing, which
  flatters buy-and-hold and any long-only rule.
- **Trading is simplified.** Flat costs, equal weights, long-only, daily bars.
- **The barriers stop accidents, not an owner.** Someone with full access to the machine can read
  the vault or rebuild the ledger from scratch.
- **The final exam is weak evidence.** It covers 483 days, enough to embarrass a strategy but not to
  prove one.

Recon is research tooling. Nothing it produces is investment advice.

### Where it could go next

- Short positions, and weights that differ by asset.
- A universe that includes delisted companies.
- A check that a cited figure matches the words around it, which is the first gap above.
- Enough repeated runs to learn whether the debate is worth its tokens.

## Reading further

| Document | Contents |
|---|---|
| [docs/mathematics.md](docs/mathematics.md) | Every formula, its assumptions, and the function that implements it |
| [docs/operations.md](docs/operations.md) | Commands, settings, statuses, failure handling, experiments |
| [RESULTS.md](RESULTS.md) | The benchmark report, generated from the ledgers |
| [docs/evidence.json](docs/evidence.json) | The measurements behind the figures on this page |
