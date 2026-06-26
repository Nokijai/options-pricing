"""
implied_vol.py
==============
Implied volatility (IV) extraction from observed market prices.

Implied volatility is the value of σ that, when plugged into the
Black-Scholes formula, reproduces a given market option price.

We invert the BS formula numerically using Brent's method (scipy.optimize.brentq),
which is bracketed, super-linearly convergent, and does not require derivatives.

The 'volatility smile' (or skew) refers to the phenomenon where
out-of-the-money puts and calls trade at higher implied volatilities than
at-the-money options — a direct violation of the constant-σ assumption
underlying Black-Scholes.
"""

import numpy as np
from scipy.optimize import brentq

try:
    from .black_scholes import black_scholes_call, black_scholes_put  # package import
except ImportError:
    from black_scholes import black_scholes_call, black_scholes_put   # direct import


# ---------------------------------------------------------------------------
# Single-strike IV
# ---------------------------------------------------------------------------

def implied_vol_call(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    tol: float = 1e-6,
    sigma_low: float = 1e-4,
    sigma_high: float = 10.0,
) -> float:
    """
    Find the implied volatility of a European call option.

    Solves:  BS_call(S, K, T, r, σ) - market_price = 0

    Uses scipy.optimize.brentq — a bracketed root-finding method that is
    guaranteed to converge as long as the function changes sign within
    [sigma_low, sigma_high].

    Parameters
    ----------
    market_price : Observed call premium in the market
    S            : Current stock price
    K            : Strike price
    T            : Time to expiration in years
    r            : Risk-free rate (annualised, continuously compounded)
    tol          : Convergence tolerance on σ (default 1e-6)
    sigma_low    : Lower bound of σ search bracket (default 1e-4 ≈ 0.01%)
    sigma_high   : Upper bound of σ search bracket (default 10.0 = 1000%)

    Returns
    -------
    float  — implied volatility (annualised, e.g. 0.25 = 25%)

    Raises
    ------
    ValueError if the market price is outside the no-arbitrage bounds.
    """
    # Arbitrage bounds: intrinsic value ≤ call ≤ S
    intrinsic = max(S - K * np.exp(-r * T), 0.0)
    if market_price < intrinsic - tol:
        raise ValueError(
            f"market_price={market_price:.4f} is below intrinsic value "
            f"{intrinsic:.4f} — arbitrage violation."
        )
    if market_price >= S:
        raise ValueError(
            f"market_price={market_price:.4f} exceeds stock price {S} — "
            "arbitrage violation."
        )

    objective = lambda sigma: black_scholes_call(S, K, T, r, sigma) - market_price
    return brentq(objective, sigma_low, sigma_high, xtol=tol)


def implied_vol_put(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    tol: float = 1e-6,
    sigma_low: float = 1e-4,
    sigma_high: float = 10.0,
) -> float:
    """
    Find the implied volatility of a European put option.

    Solves:  BS_put(S, K, T, r, σ) - market_price = 0

    Parameters
    ----------
    market_price : Observed put premium in the market
    S, K, T, r   : Standard Black-Scholes parameters
    tol          : Convergence tolerance on σ
    sigma_low    : Lower σ search bracket
    sigma_high   : Upper σ search bracket

    Returns
    -------
    float  — implied volatility (annualised)
    """
    # Arbitrage bounds: intrinsic value ≤ put ≤ K·e^{-rT}
    intrinsic = max(K * np.exp(-r * T) - S, 0.0)
    if market_price < intrinsic - tol:
        raise ValueError(
            f"market_price={market_price:.4f} is below intrinsic value "
            f"{intrinsic:.4f} — arbitrage violation."
        )

    objective = lambda sigma: black_scholes_put(S, K, T, r, sigma) - market_price
    return brentq(objective, sigma_low, sigma_high, xtol=tol)


# ---------------------------------------------------------------------------
# Volatility smile / surface
# ---------------------------------------------------------------------------

def vol_smile(
    strikes: np.ndarray,
    market_prices: np.ndarray,
    S: float,
    T: float,
    r: float,
    option_type: str = "call",
) -> np.ndarray:
    """
    Compute the implied volatility smile across a range of strikes.

    For each (K, market_price) pair, invert the Black-Scholes formula to
    recover the implied volatility.  The resulting 'smile' plot (IV vs. K)
    captures the market's consensus view on tail risk and skew.

    Parameters
    ----------
    strikes      : Array of strike prices  (shape N,)
    market_prices: Corresponding observed option prices  (shape N,)
    S            : Current stock price
    T            : Time to expiration in years
    r            : Risk-free rate
    option_type  : 'call' or 'put' (default 'call')

    Returns
    -------
    np.ndarray, shape (N,)
        Implied volatilities.  Failed inversions return np.nan.

    Notes
    -----
    Typically 'call' IVs and 'put' IVs give the same smile (by put-call
    parity) for European options on non-dividend-paying stocks.
    """
    option_type = option_type.lower()
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")

    iv_func = implied_vol_call if option_type == "call" else implied_vol_put
    ivs = np.empty(len(strikes))

    for i, (K, price) in enumerate(zip(strikes, market_prices)):
        try:
            ivs[i] = iv_func(price, S, K, T, r)
        except (ValueError, RuntimeError):
            # Out-of-bound prices (e.g., deep ITM/OTM with no time value)
            ivs[i] = np.nan

    return ivs
