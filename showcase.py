"""Generate the charts and tables shown in the README (simulated data only).

Run from the repository root:  python examples/showcase.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pmkt import (
    TAParams,
    discount_grid,
    fan_chart,
    glm,
    liquidity_at_risk,
    project,
    simulate_paths,
    steady_state_commitment,
)
from pmkt.desmoothing import smooth

DOCS = Path(__file__).resolve().parents[1] / "docs"
DOCS.mkdir(exist_ok=True)
INK, TEAL, ORANGE, GREY = "#1f2933", "#2f6f73", "#c06c34", "#9aa5b1"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color=INK, lw=0.8)


# 1. Stochastic cash-flow forecast ------------------------------------------
params = TAParams()
paths = simulate_paths(params, n_paths=10_000)
fan = fan_chart(paths)
det = project(params)["net_cash_flow"].cumsum()

fig, ax = plt.subplots(figsize=(9, 4.8))
ax.fill_between(fan.index, fan["p5"], fan["p95"], color=TEAL, alpha=0.15, label="5th-95th percentile")
ax.fill_between(fan.index, fan["p25"], fan["p75"], color=TEAL, alpha=0.30, label="25th-75th percentile")
ax.plot(fan.index, fan["p50"], color=TEAL, lw=2, label="Median")
ax.plot(det.index, det, color=ORANGE, lw=2, ls="--", label="Deterministic Takahashi-Alexander")
ax.set_xlabel("Fund year")
ax.set_ylabel("Cumulative net cash flow, % of commitment")
lar = liquidity_at_risk(paths, horizon=3, level=0.95)
ax.set_title(f"Monte Carlo cash-flow forecast, 10,000 paths  |  95% liquidity-at-risk, "
             f"years 1-3: {lar:.0f}% of commitment", fontsize=10)
style(ax)
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout()
fig.savefig(DOCS / "forecast_fan.png", dpi=150)

# 2. De-smoothing -------------------------------------------------------------
rng = np.random.default_rng(7)
true = rng.normal(0.025, 0.08, 200)          # quarterly "true" returns
observed = smooth(true, (0.45, 0.35, 0.20))  # what appraisal NAVs report
res = glm(observed)

fig, ax = plt.subplots(figsize=(9, 4.2))
q = np.arange(len(observed))
ax.plot(q, np.cumprod(1 + observed), color=GREY, lw=2, label="Reported (smoothed) NAV")
ax.plot(q, np.cumprod(1 + res.unsmoothed), color=TEAL, lw=1.5, label="De-smoothed (GLM)")
ax.set_xlabel("Quarter")
ax.set_ylabel("Growth of 1")
ax.set_title(f"GLM de-smoothing  |  estimated θ = {np.round(res.theta, 2).tolist()}  |  "
             f"true volatility = {res.vol_multiplier:.2f}x reported", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(DOCS / "desmoothing.png", dpi=150)

# 3. Secondaries and pacing tables -----------------------------------------
state = project(params).loc[5]
grid = discount_grid(params, 5, state["nav"], state["paid_in"],
                     growth_scenarios=[0.05, 0.09, 0.13], target_irrs=[0.12, 0.15, 0.18])
print("Discount to NAV for a year-5 stake (rows: NAV growth, columns: buyer target IRR)")
print((grid * 100).round(1).to_string())

amount = steady_state_commitment(target_nav=100, params=params, years=20)
print(f"\nAnnual commitment to hold a NAV of 100 at steady state: {amount:.1f}")
print(f"Charts saved to {DOCS}")
