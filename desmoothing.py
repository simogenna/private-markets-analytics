"""De-smoothing of appraisal-based private asset returns.

Reported NAV returns are smoothed: appraisers anchor on past values and
update slowly, so observed returns are autocorrelated and their volatility
and beta to public markets are understated.

Two methods are implemented:

* Geltner (1993): observed returns follow R^o_t = (1-a) R_t + a R^o_{t-1};
  the true return is recovered as R_t = (R^o_t - a R^o_{t-1}) / (1 - a),
  with `a` the first-order autocorrelation of observed returns.

* Getmansky, Lo & Makarov (2004): observed returns are a moving average of
  true returns, R^o_t = th0 R_t + th1 R_{t-1} + th2 R_{t-2}, with the
  weights summing to one. The weights are estimated as an MA(2) by
  conditional sum of squares and normalised.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


def autocorr(x: np.ndarray, lag: int = 1) -> float:
    """Sample autocorrelation at a given lag."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    return float(np.dot(x[lag:], x[:-lag]) / np.dot(x, x))


def geltner(observed: np.ndarray, alpha: float | None = None) -> np.ndarray:
    """Geltner de-smoothing. Returns a series one element shorter than the input.

    If `alpha` is not given it is set to the lag-1 autocorrelation of the
    observed returns.
    """
    r = np.asarray(observed, dtype=float)
    a = autocorr(r, 1) if alpha is None else alpha
    if not 0 <= a < 1:
        raise ValueError(f"smoothing parameter must lie in [0, 1), got {a:.3f}")
    return (r[1:] - a * r[:-1]) / (1 - a)


@dataclass
class GLMResult:
    theta: np.ndarray        # (th0, th1, th2), summing to one
    mu: float                # mean return
    smoothing_index: float   # sum of squared thetas: 1 = no smoothing
    unsmoothed: np.ndarray   # implied true returns

    @property
    def vol_multiplier(self) -> float:
        """Ratio of true to observed volatility: 1 / sqrt(sum theta^2)."""
        return 1.0 / np.sqrt(self.smoothing_index)


def _ma2_residuals(b: np.ndarray, x: np.ndarray) -> np.ndarray:
    eta = np.zeros_like(x)
    for t in range(len(x)):
        eta[t] = x[t]
        if t >= 1:
            eta[t] -= b[0] * eta[t - 1]
        if t >= 2:
            eta[t] -= b[1] * eta[t - 2]
    return eta


def _invertible(b: np.ndarray) -> bool:
    """MA polynomial 1 + b1 z + b2 z^2 has all roots outside the unit circle."""
    roots = np.roots(np.trim_zeros([b[1], b[0], 1.0], "f"))
    return bool(np.all(np.abs(roots) > 1.0 + 1e-6))


def glm(observed: np.ndarray) -> GLMResult:
    """Fit the Getmansky-Lo-Makarov MA(2) smoothing model."""
    r = np.asarray(observed, dtype=float)
    if len(r) < 24:
        raise ValueError("need at least 24 observations")
    mu = float(r.mean())
    x = r - mu

    def css(b: np.ndarray) -> float:
        if not _invertible(b):
            return 1e12
        eta = _ma2_residuals(b, x)
        return float(np.sum(eta[2:] ** 2))

    best = min(
        (minimize(css, x0, method="Nelder-Mead") for x0 in ([0.1, 0.0], [0.5, 0.2], [0.8, 0.4])),
        key=lambda res: res.fun,
    )
    b = best.x
    scale = 1.0 + b[0] + b[1]
    theta = np.array([1.0, b[0], b[1]]) / scale
    eta = _ma2_residuals(b, x)
    # eta_t = th0 * (R_t - mu)  =>  R_t = mu + eta_t / th0
    unsmoothed = mu + eta / theta[0]
    return GLMResult(theta=theta, mu=mu, smoothing_index=float(np.sum(theta**2)),
                     unsmoothed=unsmoothed)


def smooth(true_returns: np.ndarray, theta: tuple[float, ...]) -> np.ndarray:
    """Apply MA smoothing with weights `theta` (for simulations and tests)."""
    r = np.asarray(true_returns, dtype=float)
    th = np.asarray(theta, dtype=float)
    k = len(th)
    return np.array([np.dot(th, r[t - np.arange(k)]) for t in range(k - 1, len(r))])
