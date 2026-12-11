"""Cash-flow forecasting: calibration and stochastic projections.

The deterministic Takahashi-Alexander model gives one expected path. For
liquidity planning an LP needs two more things:

1. Calibration: estimate growth G and bow B from a fund's observed
   contributions, distributions and NAV, so forecasts reflect the
   strategy and the manager rather than generic assumptions.
2. Uncertainty: simulate many paths with random NAV growth and random
   call/distribution timing, and read percentiles of cumulative net cash
   flow, e.g. the 95th-percentile cash need in the next three years.

The stochastic version follows the spirit of Buchner, Kaserer & Wagner
(2010): random shocks on returns and on the call and distribution rates.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from pmkt.cashflows import TAParams, project


def calibrate(
    observed: pd.DataFrame,
    base: TAParams | None = None,
) -> TAParams:
    """Fit growth and bow to observed annual flows.

    `observed` has columns contribution, distribution and nav, indexed by
    fund year starting at 1, in % of commitment (or the same unit as
    `base.commitment`). Contribution rates are kept from `base`.
    Least squares on cumulative distributions and NAV.
    """
    base = base or TAParams()
    n = len(observed)
    if n < 3:
        raise ValueError("need at least three years of history")
    obs_cum_d = observed["distribution"].cumsum().to_numpy()
    obs_nav = observed["nav"].to_numpy()

    def loss(x: np.ndarray) -> float:
        g, b = x
        if not (-0.5 < g < 1.0 and 0.2 < b < 10):
            return 1e12
        fit = project(replace(base, growth=g, bow=b)).iloc[:n]
        return float(
            np.sum((fit["distribution"].cumsum().to_numpy() - obs_cum_d) ** 2)
            + np.sum((fit["nav"].to_numpy() - obs_nav) ** 2)
        )

    res = minimize(loss, x0=[base.growth, base.bow], method="Nelder-Mead",
                   options={"xatol": 1e-5, "fatol": 1e-8, "maxiter": 2000})
    g, b = res.x
    return replace(base, growth=float(g), bow=float(b))


def simulate_paths(
    params: TAParams,
    n_paths: int = 5000,
    growth_vol: float = 0.20,
    rate_vol: float = 0.25,
    seed: int | None = 42,
) -> dict[str, np.ndarray]:
    """Monte Carlo paths of contributions, distributions and NAV.

    Each year NAV growth is drawn from a lognormal with mean `params.growth`
    and volatility `growth_vol`; contribution and distribution rates are
    multiplied by lognormal shocks with volatility `rate_vol` (capped at 1).
    Returns arrays of shape (n_paths, life).
    """
    rng = np.random.default_rng(seed)
    life, commitment = params.life, params.commitment
    s2 = np.log(1 + growth_vol**2 / (1 + params.growth) ** 2)
    log_growth = rng.normal(np.log(1 + params.growth) - s2 / 2, np.sqrt(s2), (n_paths, life))
    shock_c = np.exp(rng.normal(-rate_vol**2 / 2, rate_vol, (n_paths, life)))
    shock_d = np.exp(rng.normal(-rate_vol**2 / 2, rate_vol, (n_paths, life)))

    contrib = np.zeros((n_paths, life))
    dist = np.zeros((n_paths, life))
    nav_out = np.zeros((n_paths, life))
    nav = np.zeros(n_paths)
    paid_in = np.zeros(n_paths)
    for i, t in enumerate(range(1, life + 1)):
        rc = np.minimum(1.0, params.rc(t) * shock_c[:, i])
        # last year: draw everything that is left and wind the fund up
        rd = np.ones(n_paths) if t == life else np.minimum(1.0, params.rd(t) * shock_d[:, i])
        c = rc * (commitment - paid_in)
        grown = nav * np.exp(log_growth[:, i])
        d = rd * grown
        nav = grown + c - d
        paid_in += c
        contrib[:, i], dist[:, i], nav_out[:, i] = c, d, nav
    return {"contribution": contrib, "distribution": dist, "nav": nav_out}


def fan_chart(paths: dict[str, np.ndarray],
              quantiles: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)) -> pd.DataFrame:
    """Percentiles of cumulative net cash flow by fund year."""
    cum = np.cumsum(paths["distribution"] - paths["contribution"], axis=1)
    out = pd.DataFrame(np.quantile(cum, quantiles, axis=0).T,
                       columns=[f"p{int(q * 100)}" for q in quantiles])
    out.index = pd.RangeIndex(1, cum.shape[1] + 1, name="year")
    return out


def liquidity_at_risk(paths: dict[str, np.ndarray], horizon: int, level: float = 0.95) -> float:
    """Net cash need over the first `horizon` years that is exceeded with
    probability 1 - `level` (positive number = cash the LP must hold)."""
    net = (paths["contribution"] - paths["distribution"])[:, :horizon].sum(axis=1)
    return float(np.quantile(net, level))
