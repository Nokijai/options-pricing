"""
greeks.py
=========
Analytical Black-Scholes Greeks for European options.

Greeks measure the sensitivity of an option's price to various parameters.
All formulas are derived analytically from the Black-Scholes PDE.

Summary of signs:
  Delta:  call ∈ (0,1),  put ∈ (-1,0)
  Gamma:  always > 0  (same for call and put)
  Theta:  almost always < 0  (time decay — option loses value as T shrinks)
  Vega:   always > 0  (more vol = more expensive, for both calls and puts)
  Rho:    call > 0,  put < 0  (calls benefit from higher rates)
"""

import numpy as np
from scipy.stats import norm

try:
    from .black_scholes import d1, d2          # package import (src as package)
except ImportError:
    from black_scholes import d1, d2           # direct import (src on sys.path)


# ---------------------------------------------------------------------------
# Delta — ∂V/∂S
# ---------------------------------------------------------------------------

def delta_call(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Delta of a European call: rate of change of call price w.r.t. spot price.

    Δ_call = N(d1)

    Parameters
    ----------
    S     : Current stock price
    K     : Strike price
    T     : Time to expiration in years
    r     : Continuously compounded risk-free rate
    sigma : Annualised volatility

    Returns
    -------
    float ∈ (0, 1)
    """
    return norm.cdf(d1(S, K, T, r, sigma))


def delta_put(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Delta of a European put: N(d1) - 1.

    Δ_put = N(d1) - 1  (always negative)

    Returns
    -------
    float ∈ (-1, 0)
    """
    return norm.cdf(d1(S, K, T, r, sigma)) - 1.0


# ---------------------------------------------------------------------------
# Gamma — ∂²V/∂S²
# ---------------------------------------------------------------------------

def gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Gamma of a European option (identical for calls and puts).

    Γ = N'(d1) / (S · σ · √T)

    where N' is the standard normal PDF.

    Parameters
    ----------
    S, K, T, r, sigma : standard Black-Scholes parameters

    Returns
    -------
    float > 0
    """
    _d1 = d1(S, K, T, r, sigma)
    return norm.pdf(_d1) / (S * sigma * np.sqrt(T))


# ---------------------------------------------------------------------------
# Theta — ∂V/∂t  (reported per calendar day by convention: divide by 365)
# ---------------------------------------------------------------------------

def theta_call(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Theta of a European call, expressed as daily decay (÷ 365).

    Θ_call = [ -S·N'(d1)·σ/(2√T) - r·K·e^{-rT}·N(d2) ] / 365

    Returns
    -------
    float  (typically negative — call loses value as time passes)
    """
    _d1 = d1(S, K, T, r, sigma)
    _d2 = d2(S, K, T, r, sigma)
    annual_theta = (
        -S * norm.pdf(_d1) * sigma / (2 * np.sqrt(T))
        - r * K * np.exp(-r * T) * norm.cdf(_d2)
    )
    return annual_theta / 365.0


def theta_put(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Theta of a European put, expressed as daily decay (÷ 365).

    Θ_put = [ -S·N'(d1)·σ/(2√T) + r·K·e^{-rT}·N(-d2) ] / 365

    Returns
    -------
    float  (typically negative; can be positive for deep ITM puts)
    """
    _d1 = d1(S, K, T, r, sigma)
    _d2 = d2(S, K, T, r, sigma)
    annual_theta = (
        -S * norm.pdf(_d1) * sigma / (2 * np.sqrt(T))
        + r * K * np.exp(-r * T) * norm.cdf(-_d2)
    )
    return annual_theta / 365.0


# ---------------------------------------------------------------------------
# Vega — ∂V/∂σ  (reported per 1% move in vol by convention: divide by 100)
# ---------------------------------------------------------------------------

def vega(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Vega of a European option (identical for calls and puts).

    ν = S · N'(d1) · √T  / 100

    Dividing by 100 expresses vega as the dollar change for a 1 vol-point
    (1 percentage point) move in implied volatility — the market convention.

    Returns
    -------
    float > 0
    """
    _d1 = d1(S, K, T, r, sigma)
    return S * norm.pdf(_d1) * np.sqrt(T) / 100.0


# ---------------------------------------------------------------------------
# Rho — ∂V/∂r  (reported per 1% move in rate: divide by 100)
# ---------------------------------------------------------------------------

def rho_call(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Rho of a European call.

    ρ_call = K · T · e^{-rT} · N(d2) / 100

    Returns
    -------
    float > 0
    """
    _d2 = d2(S, K, T, r, sigma)
    return K * T * np.exp(-r * T) * norm.cdf(_d2) / 100.0


def rho_put(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Rho of a European put.

    ρ_put = -K · T · e^{-rT} · N(-d2) / 100

    Returns
    -------
    float < 0
    """
    _d2 = d2(S, K, T, r, sigma)
    return -K * T * np.exp(-r * T) * norm.cdf(-_d2) / 100.0
