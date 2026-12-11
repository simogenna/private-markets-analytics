import numpy as np
import pytest

from pmkt import (
    TAParams,
    calibrate,
    direct_alpha,
    discount_grid,
    fan_chart,
    geltner,
    glm,
    ks_pme,
    liquidity_at_risk,
    price_stake,
    project,
    project_from,
    simulate_paths,
    simulate_programme,
    steady_state_commitment,
)
from pmkt.desmoothing import autocorr, smooth

# ---------- forecasting ----------


def test_project_from_matches_full_projection():
    p = TAParams()
    full = project(p)
    state = full.loc[4]
    rest = project_from(p, start_year=4, nav=state["nav"], paid_in=state["paid_in"])
    np.testing.assert_allclose(rest["distribution"], full.loc[5:, "distribution"])


def test_calibration_recovers_parameters():
    true = TAParams(growth=0.10, bow=3.0)
    history = project(true).iloc[:8]
    fitted = calibrate(history, base=TAParams())
    assert fitted.growth == pytest.approx(0.10, abs=0.005)
    assert fitted.bow == pytest.approx(3.0, abs=0.05)


def test_stochastic_paths_respect_commitment_and_median():
    p = TAParams()
    paths = simulate_paths(p, n_paths=4000)
    assert (paths["contribution"].sum(axis=1) <= p.commitment + 1e-9).all()
    fan = fan_chart(paths)
    assert (fan["p5"] <= fan["p50"]).all() and (fan["p50"] <= fan["p95"]).all()
    deterministic = project(p)["net_cash_flow"].cumsum().iloc[3]
    assert fan["p50"].iloc[3] == pytest.approx(deterministic, abs=8)


def test_liquidity_at_risk_increases_with_confidence():
    paths = simulate_paths(TAParams(), n_paths=4000)
    assert liquidity_at_risk(paths, 3, 0.99) >= liquidity_at_risk(paths, 3, 0.50)

# ---------- de-smoothing ----------


def test_geltner_recovers_true_returns():
    rng = np.random.default_rng(0)
    true = rng.normal(0.02, 0.05, 400)
    a = 0.6
    obs = np.zeros_like(true)
    obs[0] = true[0]
    for t in range(1, len(true)):
        obs[t] = (1 - a) * true[t] + a * obs[t - 1]
    np.testing.assert_allclose(geltner(obs, alpha=a), true[1:])
    assert np.std(geltner(obs)) > np.std(obs)


def test_glm_recovers_theta():
    rng = np.random.default_rng(1)
    true = rng.normal(0.01, 0.04, 3000)
    obs = smooth(true, (0.5, 0.3, 0.2))
    res = glm(obs)
    np.testing.assert_allclose(res.theta, [0.5, 0.3, 0.2], atol=0.05)
    assert res.vol_multiplier > 1
    assert abs(autocorr(res.unsmoothed, 1)) < 0.1

# ---------- PME ----------


def test_pme_equals_one_when_fund_tracks_index():
    index = np.array([100, 110, 121, 133.1])
    c = np.array([100, 0, 0, 0])
    d = np.zeros(4)
    nav = 133.1
    assert ks_pme(c, d, nav, index) == pytest.approx(1.0)
    assert direct_alpha(c, d, nav, index) == pytest.approx(0.0, abs=1e-9)


def test_pme_detects_outperformance():
    index = np.array([100, 110, 121])
    c, d = np.array([100, 0, 0]), np.array([0, 0, 0])
    assert ks_pme(c, d, 150, index) > 1
    assert direct_alpha(c, d, 150, index) > 0

# ---------- secondaries ----------


def test_price_at_growth_rate_equals_nav_when_fully_funded():
    p = TAParams(contribution_rates=[1.0])
    state = project(p).loc[5]
    out = price_stake(p, 5, state["nav"], state["paid_in"], target_irr=p.growth)
    assert out["discount_to_nav"] == pytest.approx(0.0, abs=1e-9)


def test_higher_target_irr_means_bigger_discount():
    p = TAParams()
    s = project(p).loc[5]
    grid = discount_grid(p, 5, s["nav"], s["paid_in"], [0.08, 0.13], [0.12, 0.18])
    assert grid.loc[0.13, 0.18] > grid.loc[0.13, 0.12]
    assert grid.loc[0.08, 0.12] > grid.loc[0.13, 0.12]

# ---------- commitment pacing ----------


def test_programme_and_steady_state():
    p = TAParams()
    prog = simulate_programme([10] * 15, p)
    assert prog["contribution"].sum() == pytest.approx(150, rel=1e-3)
    amount = steady_state_commitment(100, p, years=20)
    nav = simulate_programme([amount] * 20, p)["nav"].iloc[19]
    assert nav == pytest.approx(100, rel=1e-6)
