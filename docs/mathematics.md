# The mathematics of Recon

Every formula the system uses, what it assumes, and the function that implements it. The
[README](../README.md#the-mathematics) tells the story; this page is the reference.

**Contents:**
[Trading](#1-trading-and-costs) ·
[Causality](#2-causality) ·
[Active returns](#3-active-returns) ·
[Deflated Sharpe](#4-deflated-sharpe-ratio) ·
[Reality check](#5-reality-check) ·
[Holdout](#6-the-holdout-and-the-final-exam) ·
[Volatility model](#7-har_vol) ·
[Learned forecast](#8-ml_forecast) ·
[Synthetic worlds](#9-synthetic-worlds) ·
[Strategy identity](#10-strategy-identity) ·
[Ledger](#11-the-ledger-chain) ·
[Benchmark rates](#12-benchmark-rates)

## 1. Trading and costs

**Code:** [`evaluator/backtest.py`](../src/recon/evaluator/backtest.py), `simulate`, `performance`

A basket of $k$ assets has $k$ equal slots. Each slot is worth $w = s/k$, where $s$ is the strategy's
position size. A signal seen at the close of day $t$ trades at the open of day $t+1$. Let
$h_{i,t}$ be 1 if asset $i$ is held on day $t$ after that morning's trades, $o_{i,t}$ its overnight
return if it was held the night before, and $d_{i,t}$ its open-to-close return. Net daily return is

```math
r_t \;=\; w \sum_{i=1}^{k} \Big[(1+o_{i,t})(1+h_{i,t}\,d_{i,t}) - 1\Big] \;-\; c\,\tau_t,
\qquad c = 0.001
```

where $\tau_t$ is the capital bought plus the capital sold that day. The benchmark $b_t$ holds the
same basket from the first open, under the same equal weights, and pays the cost once.

The Sharpe ratio is annualized from daily returns, with a zero risk-free rate:

```math
\widehat{\mathrm{SR}}_{\text{year}} \;=\; \sqrt{252}\;\frac{\bar r}{s_r}
```

Five quality checks use these figures. All five are hard limits that no agent can change:

| Check | Bar |
|---|---|
| Number of trades | ≥ 30 |
| Worst drawdown | ≥ −35% |
| Sharpe ratio | above buy-and-hold on the same basket |
| Share of positive years | ≥ 60% |
| Sharpe ratio at twice the costs | > 0 |

## 2. Causality

**Code:** [`evaluator/causality.py`](../src/recon/evaluator/causality.py), `check_causality`

A function of price history is causal if its value on day $t$ cannot depend on anything after $t$.
For each series $x$ a strategy uses (every indicator, the entry signal, the exit signal), and each
cut day $c$, two altered histories are built:

- $D_{\le c}$ is the data with every later day deleted.
- $D_{\le c} \oplus \eta_{>c}$ keeps the length but replaces every later day with an unrelated random
  walk, with its own gaps, wicks and volume.

```math
x_t(D) \;=\; x_t\big(D_{\le c}\big) \;=\; x_t\big(D_{\le c} \oplus \eta_{>c}\big)
\qquad \text{for every } t \le c
```

```math
c \in \{5,\,20,\,60,\,120,\,250,\,\tfrac n4,\,\tfrac n2,\,\tfrac{3n}4,\,n-2\}
```

Equality is checked to a relative tolerance of $10^{-9}$, with missing values required to match.

The two histories catch different bugs. Truncation exposes anything computed over the whole sample,
such as a global mean. Noise exposes code that reads ahead but copes quietly with missing rows.
Early cuts expose errors in warm-up periods.

This is a test at chosen cuts, not a symbolic proof. It can miss a leak that affects none of them.
All 14 look-ahead bugs in [`tests/test_causality.py`](../tests/test_causality.py) are caught.

## 3. Active returns

**Code:** [`judge/gatekeeper.py`](../src/recon/judge/gatekeeper.py), `active_returns`

```math
a_t \;=\; r_t - \bar e\,b_t, \qquad \bar e = \frac1T\sum_t e_t
```

Here $e_t$ is the share of capital invested on day $t$. Subtracting the average exposure, rather than
each day's, removes the reward for simply being invested and keeps the reward for choosing when.
Both luck tests run on $a_t$.

## 4. Deflated Sharpe ratio

**Code:** [`judge/gatekeeper.py`](../src/recon/judge/gatekeeper.py), `expected_max_sharpe`,
`deflated_sharpe`. After Bailey and López de Prado, *The Deflated Sharpe Ratio* (2014).

**The bar.** Suppose all $N$ strategies are skill-free. Each daily Sharpe estimate is then noise with
variance close to $1/T$. The expected maximum of $N$ independent standard normal draws is well
approximated through extreme value theory, with $\gamma \approx 0.5772$:

```math
\mathrm{SR}_0 \;=\; \sqrt{\tfrac1T}\,
\Big[(1-\gamma)\,\Phi^{-1}\!\big(1-\tfrac1N\big)+\gamma\,\Phi^{-1}\!\big(1-\tfrac1{Ne}\big)\Big],
\qquad \mathrm{SR}_0 = 0 \text{ for } N = 1
```

**The error.** Skewed or fat-tailed returns make a Sharpe ratio less certain than the normal formula
says. With skew $\gamma_3$ and kurtosis $\gamma_4$:

```math
\sigma_{\widehat{\mathrm{SR}}} \;=\;
\sqrt{\frac{1-\gamma_3\,\widehat{\mathrm{SR}}+\frac{\gamma_4-1}{4}\,\widehat{\mathrm{SR}}^{\,2}}{T-1}}
```

**The verdict.**

```math
P \;=\; \Phi\!\left(\frac{\widehat{\mathrm{SR}}-\mathrm{SR}_0}{\sigma_{\widehat{\mathrm{SR}}}}\right)
\;\ge\; 0.95
```

$N$ is the number of *distinct* strategies ever backtested on the snapshot, in any run. Repeating a
strategy does not raise it, because strategies are identified by a canonical fingerprint
([section 10](#10-strategy-identity)).

**Assumptions.** Trials are treated as independent. Real trials are correlated, which makes the true
bar lower and the test stricter than it needs to be. In ten searches of 60 random strategies on
noise the formula gives 0.84. The best active Sharpe ratios observed were:

| Search | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Best of 60 | 0.91 | 0.72 | 0.27 | 0.95 | 0.64 | 0.38 | 0.68 | 0.31 | 0.61 | 0.56 |

## 5. Reality check

**Code:** [`judge/gatekeeper.py`](../src/recon/judge/gatekeeper.py), `bootstrap_weights`,
`null_maxima`, `reality_check`. After White, *A Reality Check for Data Snooping* (2000), with the
stationary bootstrap of Politis and Romano (1994).

Let $A$ be the $N \times T$ matrix of active returns for every trial. Each row is centred, so that no
strategy has an edge:

```math
\tilde a_{i,t} \;=\; a_{i,t} - \bar a_i
```

A resampled calendar walks forward one day at a time and, with probability $1/10$, jumps to a random
day instead. Blocks therefore last ten days on average, which preserves volatility clustering. Every
strategy uses the same calendar, which preserves the correlation between strategies. For resample
$b$ and day counts $n^{(b)}_t$:

```math
t^{*}_{i,b} \;=\; \frac{\sqrt T}{s_i}\cdot\frac1T\sum_t n^{(b)}_t\,\tilde a_{i,t},
\qquad
M_b \;=\; \max_{i \le N}\, t^{*}_{i,b}
```

The candidate's own statistic $t = \sqrt T\,\bar a / s$ is compared with the 500 maxima:

```math
p \;=\; \frac{1+\#\{b : M_b \ge t\}}{B+1} \;\le\; 0.05, \qquad B = 500
```

The added ones mean a p-value can never be exactly zero. The smallest possible value is $1/501$,
which the ledger records as 0.002.

Writing each calendar as day counts turns the whole bootstrap into one matrix product. With 60
trials it takes about 25 ms.

**Why two tests.** The deflated Sharpe has a formula for luck and handles skew, but assumes
independence. The reality check assumes no distribution and keeps correlations, but works from one
history. A strategy must pass both.

## 6. The holdout and the final exam

**Code:** [`evaluator/holdout.py`](../src/recon/evaluator/holdout.py), `SealedWindows`

The snapshot is split by time, once, when it is frozen: 70% development, 18% holdout, 12% blind. With
edge $E = \mathrm{SR}_{\text{strategy}} - \mathrm{SR}_{\text{hold}}$:

```math
\text{pass} \iff E_{\text{holdout}} + \varepsilon \;\ge\; \max\big(0.2,\;0.3\,E_{\text{dev}}\big),
\qquad \varepsilon \sim \mathrm{Laplace}(0,\,0.15)
```

- **Edge, not return,** so that a rising window cannot pass a long-only strategy by itself.
- **A bar that scales,** so that a spectacular development result must keep at least 30% of its edge.
- **Noise,** so that the answer reveals little about how close the strategy came. This borrows the idea
  behind the reusable holdout of Dwork and others (2015). It is not a formal privacy guarantee.
- **A fixed draw per strategy and snapshot,** so that asking again cannot average the noise away.
- **A budget** of 5 queries per run and 40 per snapshot, for its whole life.

The final exam uses the blind window. It runs once per snapshot, only for a strategy that passed the
holdout, and it is recorded as spent before it is computed, so a crash cannot buy a second attempt.

## 7. `har_vol`

**Code:** [`evaluator/indicators.py`](../src/recon/evaluator/indicators.py), `har_vol`. After Corsi's
heterogeneous autoregressive model (2009).

Volatility clusters over days, weeks and months. With squared daily log returns $v_t$ and their 5- and
22-day averages, tomorrow's variance for each asset is

```math
\hat v_{t+1} \;=\; \beta_0 + \beta_1 v_t + \beta_2 \bar v^{(5)}_t + \beta_3 \bar v^{(22)}_t,
\qquad
\texttt{har\_vol}_t = \sqrt{252\,\max(\hat v_{t+1},\,0)}
```

The coefficients are refit every 21 days by least squares on all pairs whose outcome is already
known. The first forecast needs 252 days of history.

## 8. `ml_forecast`

**Code:** [`evaluator/indicators.py`](../src/recon/evaluator/indicators.py), `ml_forecast`

The target is each asset's log return over the next $H$ days, $1 \le H \le 20$. The features $z$ are
a constant, log returns over 1, 5, 20 and 60 days, 20-day volatility, the log of volume against its
20-day average, and position within the 20-day range. One ridge regression is shared by all assets:

```math
\hat\beta \;=\; \Big(\sum z z^{\top} + \lambda I_0\Big)^{-1}\sum z\,y,
\qquad
\lambda \;=\; 0.01\cdot\frac{\operatorname{tr}\big(\sum z z^{\top}\big)}{8}
```

$I_0$ is the identity with a zero for the constant, which is not penalized. The model is refit every 21
days on the last 504 days of rows.

**The step that is easy to get wrong.** A row from day $s$ has an outcome that is only known on day
$s+H$. A model refit on day $t$ may therefore use rows up to $t-H$ and no later. That rule is one
named function, `last_known_row`, and a test that replaces it with $t$ must fail the causality check.

Measured for $H = 5$, as the correlation between forecast and outcome:

| World | Correlation | Lowest decile | Highest decile |
|---|---|---|---|
| No signal | −0.003 | +14 bp | +4 bp |
| Planted, β = 0.3 | +0.184 | −151 bp | +115 bp |

## 9. Synthetic worlds

**Code:** [`data/worlds.py`](../src/recon/data/worlds.py), `synthesize`

A world is built from the real development window in three steps:

1. Split every day into overnight gap, intraday move, wicks and volume, and shuffle the days. Whole
   days move together, so correlations between assets survive and any pattern over time is destroyed.
2. Remove each asset's average daily return, so that holding earns nothing on average.
3. For a planted world, add momentum to each day's intraday move, one day after another:

```math
r_{i,t} \;\leftarrow\; r_{i,t} + \beta\cdot\frac15\sum_{j=1}^{5} r_{i,t-j}
```

At β = 0 the correct answer is always "nothing here". Above it there is something to find, and its
size is known.

## 10. Strategy identity

**Code:** [`strategy/compiler.py`](../src/recon/strategy/compiler.py), `canonicalize`, `_coarsen`,
`complexity`

Counting trials honestly means knowing when two rules are the same rule.

- **Canonical form.** `a < b` becomes `b > a`, nested `and`s are flattened, arguments are sorted,
  duplicates and double negations vanish. A basket that lists every asset becomes `all`.
- **Fingerprint.** The first 16 hex digits of the SHA-256 of that form. Equal fingerprints are one trial.
- **Skeleton.** The same hash after coarsening: a window $w$ becomes $\operatorname{round}(2\log_2 w)$
  and a constant keeps one significant digit. Turning a 50-day average into a 52-day one changes the
  fingerprint but not the skeleton, so the debate is stalled.
- **Complexity.** One point per comparison, indicator, logical operator and stop. The limit is 14, and
  the Risk Manager objects above 10.

Units are checked too. A price can be compared with a moving average, never with a volatility or a
bare constant.

## 11. The ledger chain

**Code:** [`ledger.py`](../src/recon/ledger.py), `_digest`, `verify`

```math
h_n \;=\; \mathrm{SHA256}\Big(\mathrm{json}\big[\,h_{n-1},\,n,\,\text{run},\,\text{kind},\,\text{key},\,\text{payload}\,\big]\Big)
```

The JSON is canonical: sorted keys, fixed separators. The time of recording is stored but left out of
the hash, so that an exact replay yields an identical chain. Changing any past payload changes every
later hash.

## 12. Benchmark rates

**Code:** [`experiments/report.py`](../src/recon/experiments/report.py), `wilson`

Shares of runs carry 95% Wilson score intervals, which stay sensible at 0% and 100% and with few
runs. For $k$ successes in $n$ runs, with $\hat p = k/n$ and $z = 1.96$:

```math
\frac{1}{1+\frac{z^2}{n}}
\left[\hat p+\frac{z^2}{2n} \;\pm\; z\sqrt{\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}}\right]
```

So 0 false discoveries in 15 runs does not mean a rate of zero. It means the rate is probably below
20%.
