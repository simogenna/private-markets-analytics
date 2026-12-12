"""Plot the J-curve and cash-flow profile of a simulated buyout fund.

Run from the repository root:  python examples/jcurve.py
"""

from pathlib import Path

import matplotlib.pyplot as plt

from pmkt import TAParams, fund_irr, project

params = TAParams(commitment=100, life=12, growth=0.13, bow=2.5)
df = project(params)
cumulative = df["net_cash_flow"].cumsum()

fig, ax = plt.subplots(figsize=(9, 4.8))
years = df.index
ax.bar(years - 0.2, -df["contribution"], width=0.4, color="#9aa5b1", label="Contributions")
ax.bar(years + 0.2, df["distribution"], width=0.4, color="#2f6f73", label="Distributions")
ax.plot(years, df["nav"], color="#c06c34", lw=2, label="NAV")
ax.plot(years, cumulative, color="#1f2933", lw=2, ls="--", label="Cumulative net cash flow (J-curve)")
ax.axhline(0, color="#1f2933", lw=0.8)
ax.set_xlabel("Fund year")
ax.set_ylabel("% of commitment")
ax.set_title(
    f"Takahashi-Alexander projection  |  G={params.growth:.0%}, B={params.bow}, "
    f"L={params.life}  |  IRR={fund_irr(df):.1%}, TVPI={df['tvpi'].iloc[-1]:.2f}x",
    fontsize=10,
)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout()

out = Path(__file__).resolve().parents[1] / "docs" / "jcurve.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=150)
print(df.round(2).to_string())
print(f"\nSaved chart to {out}")
