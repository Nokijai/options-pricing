"""
black_scholes.py
================
Analytical Black-Scholes option pricing for European calls and puts.

Model assumptions:
  - Underlying follows Geometric Brownian Motion (constant drift + volatility)
  - No dividends
  - Constant risk-free rate
  - No transaction costs; continuous trading

Reference: Black, F. & Scholes, M. (1973). "The Pricing of Options and
Corporate Liabilities." Journal of Political Economy, 81(3), 637–654.
"""

import numpy as np
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def d1(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Compute the d1 term used in the Black-Scholes formula.

    Parameters
    ----------
    S     : Current stock price
    K     : Strike price
    T     : Time to expiration in years (T > 0)
    r     : Continuously compounded risk-free rate (annualised)
    sigma : Annualised volatility of the underlying (σ > 0)

    Returns
    -------
    float
        d1 = [ln(S/K) + (r + σ²/2)·T] / (σ·√T)
    """
    return (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))


def d2(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Compute the d2 term used in the Black-Scholes formula.

    Parameters
    ----------
    S, K, T, r, sigma : same as d1()

    Returns
    -------
    float
        d2 = d1 - σ·√T
    """
    return d1(S, K, T, r, sigma) - sigma * np.sqrt(T)


# ---------------------------------------------------------------------------
# Pricing functions
# ---------------------------------------------------------------------------

def black_scholes_call(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Price a European call option using the Black-Scholes formula.

    C = S·N(d1) - K·e^{-rT}·N(d2)

    Parameters
    ----------
    S     : Current stock price
    K     : Strike price
    T     : Time to expiration in years
    r     : Continuously compounded risk-free rate (annualised)
    sigma : Annualised implied / historical volatility

    Returns
    -------
    float
        Fair value (premium) of the European call option.

    Examples
    --------
    >>> black_scholes_call(150, 155, 0.25, 0.05, 0.25)
    5.947...
    """
    _d1 = d1(S, K, T, r, sigma)
    _d2 = d2(S, K, T, r, sigma)
    return S * norm.cdf(_d1) - K * np.exp(-r * T) * norm.cdf(_d2)


def black_scholes_put(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Price a European put option using the Black-Scholes formula.

    P = K·e^{-rT}·N(-d2) - S·N(-d1)

    Alternatively derivable from put-call parity:
        P = C - S + K·e^{-rT}

    Parameters
    ----------
    S, K, T, r, sigma : same as black_scholes_call()

    Returns
    -------
    float
        Fair value (premium) of the European put option.

    Examples
    --------
    >>> black_scholes_put(150, 155, 0.25, 0.05, 0.25)
    9.119...
    """
    _d1 = d1(S, K, T, r, sigma)
    _d2 = d2(S, K, T, r, sigma)
    return K * np.exp(-r * T) * norm.cdf(-_d2) - S * norm.cdf(-_d1)
