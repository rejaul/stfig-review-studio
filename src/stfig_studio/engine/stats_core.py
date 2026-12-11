"""Deterministic safety statistics (Zero-LLM-Math Rule).

All functions are pure, deterministic and return plain Python floats/ints so
that they can be serialised verbatim into a CDISC Analysis Results Dataset
(ARD).  No rounding is applied inside the engine (except in the legacy
``risk_difference_wald`` helper); rounding is a *display* concern.

Implemented
-----------
* Risk difference with Wald and Miettinen-Nurminen (1985) score CIs.
* Relative risk with Katz log CI and Miettinen-Nurminen score CI.
* Exposure-adjusted incidence rate (EAIR) per 100 person-years with exact
  (Garwood) Poisson CI.

References
----------
Miettinen O, Nurminen M. Comparative analysis of two rates. Stat Med
1985;4:213-226.  Farrington CP, Manning G. Stat Med 1990;9:1447-1454
(closed-form restricted MLE for the risk difference).
"""
from __future__ import annotations

import math

from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2, norm

ROOT_XTOL = 1e-14
ROOT_RTOL = 4 * 2.220446049250313e-16


def _z(alpha: float) -> float:
    return float(norm.ppf(1.0 - alpha / 2.0))


def _check_counts(x1: int, n1: int, x0: int, n0: int) -> None:
    for x, n in ((x1, n1), (x0, n0)):
        if n <= 0:
            raise ValueError("Group size must be positive")
        if x < 0 or x > n:
            raise ValueError(f"Count {x} outside [0, {n}]")


# --------------------------------------------------------------------------
# Risk difference
# --------------------------------------------------------------------------
def risk_difference_wald(x1: int, n1: int, x0: int, n0: int, alpha: float = 0.05) -> dict[str, float]:
    """Legacy Wald CI (kept for backward compatibility; rounded to 6 dp)."""
    p1 = x1 / n1
    p0 = x0 / n0
    rd = p1 - p0
    se = math.sqrt((p1 * (1 - p1) / n1) + (p0 * (1 - p0) / n0))
    z = _z(alpha)
    return {
        "p_trt": round(p1, 6),
        "p_ctrl": round(p0, 6),
        "risk_diff": round(rd, 6),
        "ci_low": round(rd - z * se, 6),
        "ci_high": round(rd + z * se, 6),
    }


def _rd_restricted_mle(p1: float, n1: int, p0: float, n0: int, delta: float) -> tuple[float, float]:
    """Restricted MLE (p1~, p0~) under H0: p1 - p0 = delta (Farrington-Manning closed form)."""
    theta = n0 / n1
    a = 1.0 + theta
    b = -(1.0 + theta + p1 + theta * p0 + delta * (theta + 2.0))
    c = delta * delta + delta * (2.0 * p1 + theta + 1.0) + p1 + theta * p0
    d = -p1 * delta * (1.0 + delta)
    v = b ** 3 / (27.0 * a ** 3) - b * c / (6.0 * a ** 2) + d / (2.0 * a)
    disc = b * b / (9.0 * a * a) - c / (3.0 * a)
    if disc > 0:
        u = math.copysign(math.sqrt(disc), v) if v != 0 else math.sqrt(disc)
        ratio = max(-1.0, min(1.0, v / u ** 3))
        w = (math.pi + math.acos(ratio)) / 3.0
        pt1 = 2.0 * u * math.cos(w) - b / (3.0 * a)
        pt0 = pt1 - delta
        if -1e-12 <= pt0 <= 1 + 1e-12 and -1e-12 <= pt1 <= 1 + 1e-12:
            return min(max(pt1, 0.0), 1.0), min(max(pt0, 0.0), 1.0)
    # Numeric fallback: maximise the binomial log-likelihood on the feasible set.
    x1, x0 = p1 * n1, p0 * n0
    lo, hi = max(0.0, -delta), min(1.0, 1.0 - delta)

    def nll(q0: float) -> float:
        q1 = q0 + delta
        out = 0.0
        for x, n, q in ((x1, n1, q1), (x0, n0, q0)):
            if x > 0:
                out -= x * math.log(max(q, 1e-300))
            if n - x > 0:
                out -= (n - x) * math.log(max(1 - q, 1e-300))
        return out

    res = minimize_scalar(nll, bounds=(lo, hi), method="bounded", options={"xatol": 1e-13})
    return res.x + delta, res.x


def _mn_rd_score(x1: int, n1: int, x0: int, n0: int, delta: float) -> float:
    p1, p0 = x1 / n1, x0 / n0
    pt1, pt0 = _rd_restricted_mle(p1, n1, p0, n0, delta)
    big_n = n1 + n0
    var = (pt1 * (1 - pt1) / n1 + pt0 * (1 - pt0) / n0) * big_n / (big_n - 1)
    num = p1 - p0 - delta
    if var <= 0:
        return 0.0 if abs(num) < 1e-15 else math.copysign(math.inf, num)
    return num / math.sqrt(var)


def risk_difference_mn(x1: int, n1: int, x0: int, n0: int, alpha: float = 0.05) -> dict[str, float]:
    """Risk difference p1 - p0 with Miettinen-Nurminen score CI (unrounded)."""
    _check_counts(x1, n1, x0, n0)
    z = _z(alpha)
    p1, p0 = x1 / n1, x0 / n0
    rd = p1 - p0

    def f(delta: float) -> float:
        return _mn_rd_score(x1, n1, x0, n0, delta)

    eps = 1e-12
    # lower bound: f(delta) = z on (-1, rd]
    if rd <= -1 + eps or f(-1 + eps) < z:
        lower = -1.0
    else:
        lower = brentq(lambda d: f(d) - z, -1 + eps, rd, xtol=ROOT_XTOL, rtol=ROOT_RTOL, maxiter=500)
    if rd >= 1 - eps or f(1 - eps) > -z:
        upper = 1.0
    else:
        upper = brentq(lambda d: f(d) + z, rd, 1 - eps, xtol=ROOT_XTOL, rtol=ROOT_RTOL, maxiter=500)
    return {"p_trt": p1, "p_ctrl": p0, "risk_diff": rd, "ci_low": lower, "ci_high": upper}


# --------------------------------------------------------------------------
# Relative risk
# --------------------------------------------------------------------------
def _rr_restricted_mle(x1: int, n1: int, x0: int, n0: int, phi: float) -> tuple[float, float]:
    big_n = n1 + n0
    a = big_n * phi
    b = -(n1 * phi + x1 + n0 + x0 * phi)
    c = x1 + x0
    disc = max(b * b - 4 * a * c, 0.0)
    # numerically stable form of the smaller root (-b - sqrt(disc)) / (2a); b < 0
    pt0 = (2 * c) / (-b + math.sqrt(disc)) if c > 0 else 0.0
    pt1 = phi * pt0
    return pt1, pt0


def _mn_rr_score(x1: int, n1: int, x0: int, n0: int, phi: float) -> float:
    p1, p0 = x1 / n1, x0 / n0
    pt1, pt0 = _rr_restricted_mle(x1, n1, x0, n0, phi)
    big_n = n1 + n0
    var = (pt1 * (1 - pt1) / n1 + phi * phi * pt0 * (1 - pt0) / n0) * big_n / (big_n - 1)
    num = p1 - phi * p0
    if var <= 0:
        return 0.0 if abs(num) < 1e-15 else math.copysign(math.inf, num)
    return num / math.sqrt(var)


def relative_risk(x1: int, n1: int, x0: int, n0: int, alpha: float = 0.05) -> dict[str, float]:
    """Relative risk p1/p0 with Katz log-Wald and Miettinen-Nurminen score CIs.

    Undefined quantities are returned as ``nan`` (estimate) or ``0``/``inf``
    (bounds), following the usual conventions for zero cells.
    """
    _check_counts(x1, n1, x0, n0)
    z = _z(alpha)
    p1, p0 = x1 / n1, x0 / n0
    out: dict[str, float] = {"p_trt": p1, "p_ctrl": p0}
    if x1 == 0 and x0 == 0:
        # no events in either arm: estimate undefined, score interval non-informative (as in R ratesci)
        out.update(rr=math.nan, ci_low_mn=0.0, ci_high_mn=math.inf, ci_low_log=math.nan, ci_high_log=math.nan)
        return out
    rr = p1 / p0 if p0 > 0 else math.inf
    out["rr"] = rr
    if x1 > 0 and x0 > 0:
        se = math.sqrt(1 / x1 - 1 / n1 + 1 / x0 - 1 / n0)
        out["ci_low_log"] = math.exp(math.log(rr) - z * se)
        out["ci_high_log"] = math.exp(math.log(rr) + z * se)
    else:
        out["ci_low_log"], out["ci_high_log"] = math.nan, math.nan

    def g(logphi: float) -> float:
        return _mn_rr_score(x1, n1, x0, n0, math.exp(logphi))

    # g(t) is monotone decreasing in t = log(phi); bracket each root by stepping outward.
    def _solve(target: float) -> float:
        h = lambda t: g(t) - target  # noqa: E731
        a = math.log(rr) if (math.isfinite(rr) and rr > 0) else 0.0
        step = 1.0
        if h(a) > 0:
            b = a + step
            while h(b) > 0:
                a, step = b, step * 2
                b = a + step
                if b > 60:
                    raise RuntimeError("RR score root not bracketed")
            lo, hi = a, b
        else:
            b = a - step
            while h(b) <= 0:
                a, step = b, step * 2
                b = a - step
                if b < -60:
                    raise RuntimeError("RR score root not bracketed")
            lo, hi = b, a
        return math.exp(brentq(h, lo, hi, xtol=ROOT_XTOL, rtol=ROOT_RTOL, maxiter=500))

    lower = 0.0 if x1 == 0 else _solve(z)
    upper = math.inf if x0 == 0 else _solve(-z)
    out["ci_low_mn"], out["ci_high_mn"] = lower, upper
    return out


# --------------------------------------------------------------------------
# Exposure-adjusted incidence rate
# --------------------------------------------------------------------------
def eair(n_events: int, person_years: float, alpha: float = 0.05, per: float = 100.0) -> dict[str, float]:
    """Exposure-adjusted incidence rate per ``per`` person-years with exact Poisson CI."""
    if person_years <= 0:
        raise ValueError("person_years must be positive")
    rate = n_events / person_years * per
    lower = 0.0 if n_events == 0 else chi2.ppf(alpha / 2, 2 * n_events) / 2 / person_years * per
    upper = chi2.ppf(1 - alpha / 2, 2 * n_events + 2) / 2 / person_years * per
    return {"n_events": int(n_events), "person_years": float(person_years), "eair": float(rate),
            "ci_low": float(lower), "ci_high": float(upper)}
