# Private Markets Analytics

![tests](https://github.com/simogenna/private-markets-analytics/actions/workflows/tests.yml/badge.svg)

Quantitative tools for Limited Partners investing in private equity, private debt,
venture capital and infrastructure funds: forecasting capital calls and distributions,
measuring liquidity risk, correcting smoothed NAV returns, benchmarking against public
markets, pricing secondary transactions and pacing new commitments.

## Why it matters

Private fund cash flows are uncertain in timing and size. An LP that under-estimates
capital calls faces liquidity shortfalls; one that over-estimates them leaves capital idle
and stays under its target allocation. Reported NAVs are appraisal-based and smoothed,
so volatility and correlations with public markets look lower than they really are.
These tools address both problems with transparent, tested models.

## Modules

| Module | What it does |
|---|---|
| `pmkt.cashflows` | Takahashi–Alexander (Yale) model: contributions, distributions, NAV, IRR, DPI, TVPI |
| `pmkt.forecast` | Calibration on observed fund flows, Monte Carlo forecasts, fan charts, liquidity-at-risk |
| `pmkt.desmoothing` | Geltner and Getmansky–Lo–Makarov de-smoothing of NAV returns |
| `pmkt.pme` | Kaplan–Schoar PME and Direct Alpha |
| `pmkt.secondaries` | Pricing an LP stake: discount to NAV, unfunded commitment, scenario grid |
| `pmkt.commitments` | Multi-vintage programme simulation and steady-state commitment pacing |

```bash
pip install -e ".[dev]"
pytest -q                      # 18 tests
python examples/jcurve.py      # J-curve chart
python examples/showcase.py    # forecast, de-smoothing, secondaries and pacing
```

## 1. Cash-flow forecasting

### Deterministic model: Takahashi–Alexander

![J-curve](docs/jcurve.png)

For a commitment $C$, the model projects annual flows as:

$$C_t = RC_t \,(C - PIC_{t-1}) \qquad D_t = RD_t \, NAV_{t-1}(1+G) \qquad NAV_t = NAV_{t-1}(1+G) + C_t - D_t$$

$$RD_t = \max\left(Y,\ (t/L)^B\right)$$

$RC_t$ is the rate of contribution on the remaining commitment, $G$ the annual NAV
growth, $Y$ a minimum yield, $L$ the fund life and $B$ the bow: the higher it is, the
later distributions arrive. With $G = 13\%$, $B = 2.5$ and $L = 12$ the fund bottoms out
at about –79% of commitment in year 4, breaks even in year 8 and ends at 1.88x TVPI.

### Calibration and uncertainty

`calibrate()` fits $G$ and $B$ to a fund's observed contributions, distributions and NAV
by least squares, so forecasts reflect the strategy and the manager rather than generic
assumptions. `simulate_paths()` adds lognormal shocks to NAV growth and to call and
distribution rates, in the spirit of Buchner, Kaserer & Wagner (2010).

![Monte Carlo forecast](docs/forecast_fan.png)

The bands answer the LP's practical question: how much cash must be available?
`liquidity_at_risk()` gives the net cash need over a horizon that is exceeded only with
a chosen probability. Here, in 95% of paths the fund calls no more than 85% of commitment,
net of distributions, over its first three years.

```python
from pmkt import TAParams, calibrate, simulate_paths, fan_chart, liquidity_at_risk

params = calibrate(history)                 # history: DataFrame of observed annual flows
paths = simulate_paths(params, n_paths=10_000)
fan_chart(paths)                            # percentiles of cumulative net cash flow
liquidity_at_risk(paths, horizon=3, level=0.95)
```

## 2. NAV de-smoothing

Appraisal-based returns follow $R^o_t = \theta_0 R_t + \theta_1 R_{t-1} + \theta_2 R_{t-2}$,
with $\sum \theta_j = 1$ (Getmansky, Lo & Makarov, 2004). The weights are estimated as an
MA(2) and inverted to recover true returns. True volatility equals reported volatility
times $1/\sqrt{\sum \theta_j^2}$. The simpler Geltner (1993) AR(1) correction is also
included.

![De-smoothing](docs/desmoothing.png)

On simulated quarterly returns the model recovers the smoothing weights and shows that true
volatility is 1.6 times the reported one. Using reported NAV volatility in an asset
allocation model would therefore over-allocate to private assets.

## 3. Public Market Equivalent

- **Kaplan–Schoar PME**: index-adjusted distributions plus final NAV, divided by
  index-adjusted contributions. Above 1 means the fund beat the index.
- **Direct Alpha** (Gredil, Griffiths & Stucke, 2014): the IRR of cash flows compounded
  at the index return, an annualised excess return over public markets.

## 4. Secondaries pricing

A buyer acquires the NAV and takes over the unfunded commitment. The price is the present
value, at the buyer's target IRR, of remaining distributions minus future capital calls,
projected with the calibrated model. Discount to NAV for a year-5 stake:

| NAV growth \ buyer target IRR | 12% | 15% | 18% |
|---|---|---|---|
| 5% | 18.4% | 24.7% | 30.3% |
| 9% | 8.3% | 15.6% | 22.0% |
| 13% | –2.9% (premium) | 5.4% | 12.8% |

The discount widens when the buyer requires a higher return or expects weaker growth. Using
the same model on both sides is how a seller can check whether a bid is fair.

## 5. Commitment pacing

`simulate_programme()` aggregates one vintage per year; `steady_state_commitment()` solves
for the constant annual commitment that holds a target NAV. With the base parameters,
holding a private markets NAV of 100 takes commitments of about 14.8 per year.

## Limitations

- Annual steps, gross of fees and carried interest.
- Parameters should be calibrated on historical data by strategy and vintage; the
  Monte Carlo shock volatilities are assumptions to be estimated in a further step.
- De-smoothing assumes stationary smoothing; appraisal practices change over time.

## Data

Simulated data and public sources only. See [`data/README.md`](data/README.md).

## References

- Takahashi, D. & Alexander, S. (2002). Illiquid Alternative Asset Fund Modeling.
  *Journal of Portfolio Management*, 28(2).
- Buchner, A., Kaserer, C. & Wagner, N. (2010). Modeling the Cash Flow Dynamics of
  Private Equity Funds. *Journal of Alternative Investments*, 12(4).
- Geltner, D. (1993). Estimating Market Values from Appraised Values without Assuming an
  Efficient Market. *Journal of Real Estate Research*, 8(3).
- Getmansky, M., Lo, A. & Makarov, I. (2004). An Econometric Model of Serial Correlation
  and Illiquidity in Hedge Fund Returns. *Journal of Financial Economics*, 74(3).
- Kaplan, S. & Schoar, A. (2005). Private Equity Performance: Returns, Persistence,
  and Capital Flows. *Journal of Finance*, 60(4).
- Gredil, O., Griffiths, B. & Stucke, R. (2014). Benchmarking Private Equity: The Direct
  Alpha Method. Working paper.

## Author

**Simone Genna**, Investment Analyst, Private Markets & Quant ·
[LinkedIn](https://www.linkedin.com/in/simone-genna)
