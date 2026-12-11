import math

import pandas as pd
import pytest
from scipy.stats import chi2

from stfig_studio.engine.stats_core import eair, relative_risk, risk_difference_mn, risk_difference_wald

REF = pd.read_csv("tests/data/mn_reference_ratesci_desctools.csv")  # R ratesci 1.1.1 (precis=12) + DescTools 0.99.60


@pytest.mark.parametrize("row", REF.to_dict("records"))
def test_mn_rd_matches_ratesci(row):
    r = risk_difference_mn(int(row["x1"]), int(row["n1"]), int(row["x0"]), int(row["n0"]))
    assert abs(r["ci_low"] - row["rd_lo"]) <= 1e-9
    assert abs(r["ci_high"] - row["rd_hi"]) <= 1e-9
    # DescTools uses uniroot with a looser tolerance
    assert abs(r["ci_low"] - row["dt_lo"]) <= 1e-6


@pytest.mark.parametrize("row", REF.dropna(subset=["rr_lo"]).to_dict("records"))
def test_mn_rr_matches_ratesci(row):
    r = relative_risk(int(row["x1"]), int(row["n1"]), int(row["x0"]), int(row["n0"]))
    assert abs(r["ci_low_mn"] - row["rr_lo"]) <= 1e-7
    if math.isfinite(row["rr_hi"]):
        assert abs(r["ci_high_mn"] / row["rr_hi"] - 1) <= 1e-7
    else:
        assert math.isinf(r["ci_high_mn"])


def test_mn_ci_properties():
    r = risk_difference_mn(30, 72, 10, 86)
    assert r["ci_low"] < r["risk_diff"] < r["ci_high"]
    swapped = risk_difference_mn(10, 86, 30, 72)
    assert swapped["ci_low"] == pytest.approx(-r["ci_high"], abs=1e-10)
    assert swapped["ci_high"] == pytest.approx(-r["ci_low"], abs=1e-10)
    wide = risk_difference_mn(30, 72, 10, 86, alpha=0.01)
    assert wide["ci_low"] < r["ci_low"] and wide["ci_high"] > r["ci_high"]


def test_mn_boundaries():
    r = risk_difference_mn(0, 20, 0, 20)
    assert r["risk_diff"] == 0 and -1 < r["ci_low"] < 0 < r["ci_high"] < 1
    r = risk_difference_mn(10, 10, 0, 10)
    assert r["ci_high"] == 1.0 and 0 < r["ci_low"] < 1


def test_invalid_counts_raise():
    with pytest.raises(ValueError):
        risk_difference_mn(5, 4, 1, 10)
    with pytest.raises(ValueError):
        risk_difference_mn(1, 0, 1, 10)


def test_wald_legacy_rounded():
    r = risk_difference_wald(2, 3, 1, 3)
    assert r["risk_diff"] == round(1 / 3, 6)


def test_eair_exact_poisson():
    r = eair(12, 30.0)
    assert r["eair"] == pytest.approx(40.0)
    assert r["ci_low"] == pytest.approx(chi2.ppf(0.025, 24) / 2 / 30 * 100)
    assert r["ci_high"] == pytest.approx(chi2.ppf(0.975, 26) / 2 / 30 * 100)
    z = eair(0, 10.0)
    assert z["ci_low"] == 0.0 and z["ci_high"] == pytest.approx(-math.log(0.025) / 10 * 100, rel=1e-9)
    with pytest.raises(ValueError):
        eair(1, 0)


def test_rr_zero_cells():
    r = relative_risk(0, 10, 3, 10)
    assert r["rr"] == 0 and r["ci_low_mn"] == 0 and math.isfinite(r["ci_high_mn"])
    r = relative_risk(3, 10, 0, 10)
    assert math.isinf(r["rr"]) and math.isinf(r["ci_high_mn"]) and r["ci_low_mn"] > 0
    r = relative_risk(0, 10, 0, 10)
    assert math.isnan(r["rr"]) and r["ci_low_mn"] == 0 and math.isinf(r["ci_high_mn"])
