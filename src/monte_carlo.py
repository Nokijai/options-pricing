"""
monte_carlo.py
==============
Monte Carlo simulation of Geometric Brownian Motion (GBM) for European
option pricing.

Under risk-neutral measure, the stock price follows:
    dS = r·S·dt + σ·S·dW

Discretised using the exact solution (no Euler error):
    S(t+Δt) = S(t) · exp[(r - σ²/2)·Δt + σ·√Δt·Z]   Z ~ N(0,1)

MC price = e^{-rT} · E[payoff(S_T)]  estimated by sample average.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Core simulation
# ---------------------------------------------------------------------------

def simulate_gbm(
    S0: float,
    r: float,
    sigma: float,
    T: float,
    n_steps: int,
    n_simulations: int,
    seed: int | None = None,
) -> np.ndarray:
    """
    Simulate final stock prices under GBM (risk-neutral measure).

    Uses the exact log-normal step so there is no discretisation error
    regardless of how large dt is.

    Parameters
    ----------
    S0           : Initial stock price
    r            : Continuously compounded risk-free rate (annualised)
    sigma        : Annualised volatility
    T            : Time horizon in years
    n_steps      : Number of time steps (only affects path granularity when
                   using mc_with_paths; here we take one exact step to T)
    n_simulations: Number of independent paths
    seed         : Optional random seed for reproducibility

    Returns
    -------
    np.ndarray, shape (n_simulations,)
        Simulated stock prices at time T.
    """
    if seed is not None:
        np.random.seed(seed)

    dt = T / n_steps
    # Accumulate log-returns over n_steps steps
    Z = np.random.standard_normal((n_simulations, n_steps))
    log_returns = (r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z
    # Cumulative product → final price
    S_T = S0 * np.exp(np.sum(log_returns, axis=1))
    return S_T


# ---------------------------------------------------------------------------
# Option pricing
# ---------------------------------------------------------------------------

def mc_call_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_simulations: int = 10_000,
    seed: int | None = None,
) -> float:
    """
    Price a European call option via Monte Carlo simulation.

    C ≈ e^{-rT} · mean(max(S_T - K, 0))

    Parameters
    ----------
    S            : Current stock price
    K            : Strike price
    T            : Time to expiration in years
    r            : Risk-free rate (annualised, continuously compounded)
    sigma        : Annualised volatility
    n_simulations: Number of simulated paths (default 10,000)
    seed         : Optional random seed

    Returns
    -------
    float  — estimated call premium
    """
    S_T = simulate_gbm(S, r, sigma, T, n_steps=1, n_simulations=n_simulations, seed=seed)
    payoffs = np.maximum(S_T - K, 0.0)
    return np.exp(-r * T) * np.mean(payoffs)


def mc_put_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_simulations: int = 10_000,
    seed: int | None = None,
) -> float:
    """
    Price a European put option via Monte Carlo simulation.

    P ≈ e^{-rT} · mean(max(K - S_T, 0))

    Parameters
    ----------
    Same as mc_call_price().

    Returns
    -------
    float  — estimated put premium
    """
    S_T = simulate_gbm(S, r, sigma, T, n_steps=1, n_simulations=n_simulations, seed=seed)
    payoffs = np.maximum(K - S_T, 0.0)
    return np.exp(-r * T) * np.mean(payoffs)


# ---------------------------------------------------------------------------
# Full path simulation (for visualisation)
# ---------------------------------------------------------------------------

def mc_with_paths(
    S0: float,
    r: float,
    sigma: float,
    T: float,
    n_steps: int,
    n_simulations: int,
    seed: int | None = None,
) -> np.ndarray:
    """
    Simulate full GBM paths (not just terminal prices).

    Returns a matrix where each row is one simulated price path.

    Parameters
    ----------
    S0           : Initial stock price
    r            : Risk-free rate (annualised)
    sigma        : Annualised volatility
    T            : Time horizon in years
    n_steps      : Number of time steps (columns = n_steps + 1, inc. S0)
    n_simulations: Number of paths (rows)
    seed         : Optional random seed

    Returns
    -------
    np.ndarray, shape (n_simulations, n_steps + 1)
        paths[i, 0] == S0 for all i.
        paths[i, j] is the price of path i at time step j.

    Example
    -------
    >>> paths = mc_with_paths(150, 0.05, 0.25, 1.0, 252, 1000)
    >>> paths.shape
    (1000, 253)
    """
    if seed is not None:
        np.random.seed(seed)

    dt = T / n_steps
    # Random shocks: shape (n_simulations, n_steps)
    Z = np.random.standard_normal((n_simulations, n_steps))
    # Incremental log-returns at each step
    log_increments = (r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z

    # Build path matrix: prepend column of zeros, take cumsum, exponentiate
    log_paths = np.concatenate(
        [np.zeros((n_simulations, 1)), np.cumsum(log_increments, axis=1)],
        axis=1,
    )
    return S0 * np.exp(log_paths)
