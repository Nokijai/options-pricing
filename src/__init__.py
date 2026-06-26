"""
Options Pricing Engine — src package
=====================================
Modules:
  black_scholes  — Analytical European call/put pricing (BS formula)
  greeks         — Analytical BS Greeks (delta, gamma, theta, vega, rho)
  monte_carlo    — GBM simulation and MC pricing
  implied_vol    — IV extraction via Brent root-finding
"""

try:
    from .black_scholes import black_scholes_call, black_scholes_put, d1, d2
    from .greeks import (
        delta_call, delta_put,
        gamma,
        theta_call, theta_put,
        vega,
        rho_call, rho_put,
    )
    from .monte_carlo import simulate_gbm, mc_call_price, mc_put_price, mc_with_paths
    from .implied_vol import implied_vol_call, implied_vol_put, vol_smile
except ImportError:
    from black_scholes import black_scholes_call, black_scholes_put, d1, d2
    from greeks import (
        delta_call, delta_put,
        gamma,
        theta_call, theta_put,
        vega,
        rho_call, rho_put,
    )
    from monte_carlo import simulate_gbm, mc_call_price, mc_put_price, mc_with_paths
    from implied_vol import implied_vol_call, implied_vol_put, vol_smile

__all__ = [
    "black_scholes_call", "black_scholes_put", "d1", "d2",
    "delta_call", "delta_put", "gamma",
    "theta_call", "theta_put", "vega",
    "rho_call", "rho_put",
    "simulate_gbm", "mc_call_price", "mc_put_price", "mc_with_paths",
    "implied_vol_call", "implied_vol_put", "vol_smile",
]
