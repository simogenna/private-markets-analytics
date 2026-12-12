"""Public Market Equivalent (PME) measures.

Compare a private fund with what the same cash flows would have earned
in a public index.

* Kaplan-Schoar PME (2005): ratio of index-adjusted distributions (plus
  final NAV) to index-adjusted contributions. Above 1 = outperformance.
* Direct Alpha (Gredil, Griffiths & Stucke, 2014): the IRR of cash flows
  compounded forward with the index return; an annualised excess return.

Cash flows follow the LP sign convention: contributions and distributions
are both entered as positive amounts in separate arrays.
"""

from __future__ import annotations

import numpy as np

from pmkt.cashflows import irr


def _validate(contributions, distributions, index) -> tuple[np.ndarray, ...]:
    c = np.asarray(contributions, dtype=float)
    d = np.asarray(distributions, dtype=float)
    idx = np.asarray(index, dtype=float)
    if not (len(c) == len(d) == len(idx)):
        raise ValueError("contributions, distributions and index must have equal length")
    if (c < 0).any() or (d < 0).any():
        raise ValueError("enter contributions and distributions as positive amounts")
    if (idx <= 0).any():
        raise ValueError("index levels must be positive")
    return c, d, idx


def ks_pme(contributions, distributions, nav: float, index) -> float:
    """Kaplan-Schoar PME. `nav` is the residual value at the last date."""
    c, d, idx = _validate(contributions, distributions, index)
    growth = idx[-1] / idx  # compound every flow to the final date
    return float((np.sum(d * growth) + nav) / np.sum(c * growth))


def direct_alpha(contributions, distributions, nav: float, index,
                 periods_per_year: int = 1) -> float:
    """Annualised Direct Alpha (discrete compounding)."""
    c, d, idx = _validate(contributions, distributions, index)
    fv = (d - c) * idx[-1] / idx
    fv[-1] += nav
    per_period = irr(fv)
    return float((1 + per_period) ** periods_per_year - 1)
