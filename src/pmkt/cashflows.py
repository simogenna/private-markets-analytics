"""Takahashi-Alexander (Yale) model for private fund cash flows.

Reference: Takahashi, D. and Alexander, S. (2002), "Illiquid Alternative
Asset Fund Modeling", Journal of Portfolio Management 28(2), 90-100.

The model projects, for a single fund commitment, annual
contributions (capital calls), distributions and NAV:

    C_t   = RC_t * (Commitment - PIC_{t-1})
    D_t   = RD_t * NAV_{t-1} * (1 + G)
    NAV_t = NAV_{t-1} * (1 + G) + C_t - D_t
    RD_t  = max(Y, (t / L) ** B)

where PIC is paid-in capital, G the annual growth rate of NAV,
Y a minimum yield, L the fund life and B the "bow" that controls
how back-loaded distributions are.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import brentq


@dataclass
class TAParams:
    """Parameters of the Takahashi-Alexander model (annual steps)."""

    commitment: float = 100.0
    life: int = 12
    growth: float = 0.13
    bow: float = 2.5
    yield_: float = 0.0
    contribution_rates: list[float] = field(
        default_factory=lambda: [0.25, 1 / 3, 0.5]
    )

    def __post_init__(self) -> None:
        if self.commitment <= 0:
            raise ValueError("commitment must be positive")
        if self.life < 1:
            raise ValueError("life must be at least one year")
        if not all(0 <= r <= 1 for r in self.contribution_rates):
            raise ValueError("contribution rates must lie in [0, 1]")
        if not 0 <= self.yield_ < 1:
            raise ValueError("yield must lie in [0, 1)")

    def rc(self, t: int) -> float:
        """Rate of contribution in year t (1-indexed); last rate repeats."""
        rates = self.contribution_rates
        return rates[min(t, len(rates)) - 1]

    def rd(self, t: int) -> float:
        """Rate of distribution in year t (1-indexed)."""
        return min(1.0, max(self.yield_, (t / self.life) ** self.bow))


def project(params: TAParams) -> pd.DataFrame:
    """Project annual contributions, distributions and NAV over the fund life.

    Returns a DataFrame indexed by year (1..life) with columns
    contribution, distribution, nav, net_cash_flow (LP perspective,
    distributions minus contributions), paid_in, dpi and tvpi.
    """
    return project_from(params, start_year=0, nav=0.0, paid_in=0.0, distributed=0.0)


def project_from(
    params: TAParams,
    start_year: int,
    nav: float,
    paid_in: float,
    distributed: float = 0.0,
) -> pd.DataFrame:
    """Project the remaining life of a fund from a given state.

    `start_year` is the last completed fund year (0 = new fund); `nav`,
    `paid_in` and `distributed` describe the fund at the end of that year.
    Useful to value an existing LP stake, e.g. in a secondary sale.
    """
    if not 0 <= start_year < params.life:
        raise ValueError("start_year must lie in [0, life)")
    if paid_in > params.commitment + 1e-9:
        raise ValueError("paid_in cannot exceed the commitment")
    rows = []
    for t in range(start_year + 1, params.life + 1):
        contribution = params.rc(t) * (params.commitment - paid_in)
        grown = nav * (1 + params.growth)
        distribution = params.rd(t) * grown
        nav = grown + contribution - distribution
        paid_in += contribution
        distributed += distribution
        rows.append(
            {
                "year": t,
                "contribution": contribution,
                "distribution": distribution,
                "nav": nav,
                "net_cash_flow": distribution - contribution,
                "paid_in": paid_in,
                "dpi": distributed / paid_in if paid_in else 0.0,
                "tvpi": (distributed + nav) / paid_in if paid_in else 0.0,
            }
        )
    return pd.DataFrame(rows).set_index("year")


def irr(cash_flows: np.ndarray | list[float]) -> float:
    """Annual IRR of a cash-flow series (first flow at t=1)."""
    cf = np.asarray(cash_flows, dtype=float)
    if not (cf.min() < 0 < cf.max()):
        raise ValueError("cash flows need at least one sign change")
    years = np.arange(1, len(cf) + 1)

    def npv(rate: float) -> float:
        return float(np.sum(cf / (1 + rate) ** years))

    return brentq(npv, -0.99, 10.0)


def fund_irr(df: pd.DataFrame) -> float:
    """IRR including the residual NAV as a terminal distribution."""
    cf = df["net_cash_flow"].to_numpy().copy()
    cf[-1] += df["nav"].iloc[-1]
    return irr(cf)
