import numpy as np
import pytest

from pmkt import TAParams, fund_irr, irr, project


def test_contributions_never_exceed_commitment():
    df = project(TAParams(commitment=100))
    assert df["contribution"].sum() <= 100 + 1e-9
    assert (df["contribution"] >= 0).all()


def test_nav_fully_distributed_at_end_of_life():
    df = project(TAParams(life=10, bow=2.0))
    # RD = (L/L)^B = 1 in the final year: all existing NAV is distributed,
    # only the (tiny) final-year contribution remains invested
    assert df["nav"].iloc[-1] == pytest.approx(df["contribution"].iloc[-1])


def test_nav_accounting_identity():
    p = TAParams()
    df = project(p)
    prev_nav = np.r_[0.0, df["nav"].to_numpy()[:-1]]
    expected = prev_nav * (1 + p.growth) + df["contribution"] - df["distribution"]
    np.testing.assert_allclose(df["nav"], expected)


def test_fund_irr_close_to_growth_rate():
    p = TAParams(growth=0.12)
    # With contributions at NAV and no fees, IRR approximates G
    assert fund_irr(project(p)) == pytest.approx(0.12, abs=0.01)


def test_higher_bow_delays_distributions():
    early = project(TAParams(bow=1.5))["distribution"].iloc[:6].sum()
    late = project(TAParams(bow=4.0))["distribution"].iloc[:6].sum()
    assert late < early


def test_irr_simple_case():
    # -100 at t=1, +110 at t=2 -> 10%
    assert irr([-100, 110]) == pytest.approx(0.10)


def test_invalid_parameters():
    with pytest.raises(ValueError):
        TAParams(commitment=-1)
    with pytest.raises(ValueError):
        TAParams(contribution_rates=[1.5])
