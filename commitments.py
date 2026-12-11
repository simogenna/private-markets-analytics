"""Commitment pacing for a private markets programme.

An LP that commits once a year builds a portfolio of overlapping vintages.
Because capital is called gradually and returned years later, reaching a
target allocation requires committing more than the target NAV implies.
This module aggregates vintages and solves for the constant annual
commitment that holds a target NAV.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from pmkt.cashflows import TAParams, project


def simulate_programme(commitments: list[float], params: TAParams) -> pd.DataFrame:
    """Aggregate annual flows and NAV of one vintage per year.

    `commitments[k]` is the amount committed at the start of year k+1.
    Returns contributions, distributions, net cash flow and NAV by calendar year.
    """
    horizon = len(commitments) + params.life - 1
    total = np.zeros((horizon, 3))
    for k, amount in enumerate(commitments):
        if amount <= 0:
            continue
        vintage = project(replace(params, commitment=amount))
        cols = vintage[["contribution", "distribution", "nav"]].to_numpy()
        total[k : k + params.life] += cols
    df = pd.DataFrame(total, columns=["contribution", "distribution", "nav"],
                      index=pd.RangeIndex(1, horizon + 1, name="year"))
    df["net_cash_flow"] = df["distribution"] - df["contribution"]
    return df


def steady_state_commitment(target_nav: float, params: TAParams, years: int = 20) -> float:
    """Constant annual commitment whose programme NAV converges to `target_nav`.

    The NAV is measured in year `years`, once the programme has matured.
    """
    if years < params.life:
        raise ValueError("years must be at least the fund life to reach steady state")

    def gap(amount: float) -> float:
        nav = simulate_programme([amount] * years, params)["nav"].iloc[years - 1]
        return nav - target_nav

    return float(brentq(gap, 1e-6, 10 * target_nav))
