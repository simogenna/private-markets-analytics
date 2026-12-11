"""Pricing an LP interest on the secondary market.

A buyer acquires the current NAV and takes on the unfunded commitment.
The price is the present value, at the buyer's target return, of the
remaining net cash flows (distributions minus future capital calls),
projected with the Takahashi-Alexander model. The discount to NAV is
1 - price / NAV.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from pmkt.cashflows import TAParams, project_from


def price_stake(
    params: TAParams,
    age: int,
    nav: float,
    paid_in: float,
    target_irr: float,
) -> dict[str, float]:
    """Price an LP stake at the end of fund year `age`.

    Returns price, discount to NAV, unfunded commitment and the buyer's
    expected TVPI on (price + future calls).
    """
    flows = project_from(params, start_year=age, nav=nav, paid_in=paid_in)
    net = flows["net_cash_flow"].to_numpy().copy()
    net[-1] += flows["nav"].iloc[-1]  # residual NAV at end of life
    t = np.arange(1, len(net) + 1)
    price = float(np.sum(net / (1 + target_irr) ** t))
    calls = flows["contribution"].sum()
    dists = flows["distribution"].sum() + flows["nav"].iloc[-1]
    return {
        "price": price,
        "discount_to_nav": 1 - price / nav,
        "unfunded": params.commitment - paid_in,
        "buyer_tvpi": dists / (price + calls),
    }


def discount_grid(
    params: TAParams,
    age: int,
    nav: float,
    paid_in: float,
    growth_scenarios: list[float],
    target_irrs: list[float],
) -> pd.DataFrame:
    """Discount to NAV across NAV growth scenarios (rows) and buyer target IRRs (columns)."""
    table = {
        irr_: [
            price_stake(replace(params, growth=g), age, nav, paid_in, irr_)["discount_to_nav"]
            for g in growth_scenarios
        ]
        for irr_ in target_irrs
    }
    out = pd.DataFrame(table, index=growth_scenarios)
    out.index.name = "nav_growth"
    out.columns.name = "target_irr"
    return out
