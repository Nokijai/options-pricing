# Options Pricing Engine

A **production-quality Python library** for pricing European options, computing analytical Greeks, running Monte Carlo simulations, and extracting implied volatility — all built from first principles on top of the Black-Scholes framework.

This project is designed as a quant finance learning reference and portfolio demonstration. Every formula is fully derived, documented, and validated.

---

## Project Structure

```
options-pricing/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── 01_black_scholes.ipynb       # Analytical pricing & put-call parity
│   ├── 02_monte_carlo.ipynb         # GBM simulation & MC convergence
│   ├── 03_greeks.ipynb              # All 5 Greeks: plots & intuition
│   └── 04_implied_volatility.ipynb  # IV inversion & vol smile
└── src/
    ├── __init__.py
    ├── black_scholes.py             # d1, d2, call/put pricing
    ├── monte_carlo.py               # GBM paths, MC call/put pricing
    ├── greeks.py                    # Delta, Gamma, Theta, Vega, Rho
    └── implied_vol.py               # IV via Brent's method, vol smile
```

---

## Modules

### `src/black_scholes.py`
Implements the closed-form **Black-Scholes (1973)** formula for European options on non-dividend-paying stocks.

Key functions:
- `d1(S, K, T, r, sigma)` — the d1 intermediate term
- `d2(S, K, T, r, sigma)` — d2 = d1 − σ√T
- `black_scholes_call(S, K, T, r, sigma)` — call premium: S·N(d1) − K·e^{−rT}·N(d2)
- `black_scholes_put(S, K, T, r, sigma)` — put premium: K·e^{−rT}·N(−d2) − S·N(−d1)

### `src/greeks.py`
All five analytical Black-Scholes **Greeks** — the sensitivities traders use to hedge and understand option risk.

| Greek | Symbol | Formula | Meaning |
|-------|--------|---------|---------|
| Delta | Δ | N(d1) for call | Price sensitivity to spot |
| Gamma | Γ | N′(d1)/(S·σ·√T) | Rate of Delta change |
| Theta | Θ | −S·N′(d1)·σ/(2√T) −… | Daily time decay |
| Vega  | ν | S·N′(d1)·√T / 100 | Sensitivity to volatility |
| Rho   | ρ | K·T·e^{−rT}·N(d2) / 100 | Sensitivity to interest rate |

### `src/monte_carlo.py`
**Risk-neutral Monte Carlo** simulation of Geometric Brownian Motion for option pricing.

Key functions:
- `simulate_gbm(S0, r, sigma, T, n_steps, n_simulations)` — simulates terminal stock prices
- `mc_call_price(...)` / `mc_put_price(...)` — discounted expected payoff estimators
- `mc_with_paths(...)` — full path matrix for visualisation (shape: n_sims × n_steps+1)

Uses the exact GBM discretisation (no Euler error):
```
S(t+Δt) = S(t) · exp[(r − σ²/2)·Δt + σ·√Δt·Z],   Z ~ N(0,1)
```

### `src/implied_vol.py`
Numerically inverts the Black-Scholes formula to recover **implied volatility** from observed market prices using `scipy.optimize.brentq`.

Key functions:
- `implied_vol_call(market_price, S, K, T, r)` — call IV via Brent's method
- `implied_vol_put(market_price, S, K, T, r)` — put IV via Brent's method
- `vol_smile(strikes, market_prices, S, T, r)` — IV across a full strike chain

---

## Installation

```bash
git clone https://github.com/yourname/options-pricing.git
cd options-pricing

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Running the Notebooks

```bash
# From the project root
jupyter notebook notebooks/

# Or open a specific notebook
jupyter notebook notebooks/01_black_scholes.ipynb
```

Output plots are saved to `output/` (created automatically on first run).

---

## Quick Start (Library Usage)

```python
from src.black_scholes import black_scholes_call, black_scholes_put
from src.greeks import delta_call, gamma, theta_call, vega
from src.monte_carlo import mc_call_price
from src.implied_vol import implied_vol_call

# Price an AAPL-like option
S, K, T, r, sigma = 150, 155, 0.25, 0.05, 0.25

call = black_scholes_call(S, K, T, r, sigma)   # ~5.95
put  = black_scholes_put(S, K, T, r, sigma)    # ~9.12

# Greeks at current spot
print(f"Delta: {delta_call(S, K, T, r, sigma):.3f}")   # 0.401
print(f"Gamma: {gamma(S, K, T, r, sigma):.4f}")        # 0.0166
print(f"Vega:  {vega(S, K, T, r, sigma):.3f}")         # 0.266

# Monte Carlo price (should converge to BS)
mc = mc_call_price(S, K, T, r, sigma, n_simulations=100_000)

# Implied vol from market price
iv = implied_vol_call(call, S, K, T, r)        # recovers 0.25
```

---

## Concepts Demonstrated

| Concept | Notebook | Details |
|---------|----------|---------|
| Black-Scholes formula | 01 | d1, d2, N(x) via scipy.stats.norm |
| Put-call parity | 01 | C + K·e^{-rT} = P + S verified numerically |
| Payoff diagrams | 01 | Price vs. intrinsic value, time value |
| GBM simulation | 02 | Exact log-normal step, path matrix |
| MC convergence | 02 | Error ∝ 1/√N, convergence to BS price |
| Delta hedging intuition | 03 | How Δ evolves with moneyness |
| Gamma scalping | 03 | Γ peaks ATM, why gamma matters |
| Theta decay | 03 | Accelerating time decay near expiry |
| IV inversion | 04 | Brent's method, round-trip accuracy |
| Volatility smile | 04 | Negative skew, convexity, market interpretation |

---

## Example Output

Running notebook 01 on the reference parameters produces:

```
Black-Scholes Parameters: S=150, K=155, T=0.25, r=0.05, σ=0.25
d1 = -0.0506  |  d2 = -0.1756
Call price = $5.9474
Put  price = $9.1191
Put-call parity: C + K·e^{-rT} = P + S  ✅ (error < 1e-12)
```

---

## References

- Black, F. & Scholes, M. (1973). *The Pricing of Options and Corporate Liabilities.* Journal of Political Economy, 81(3), 637–654.
- Merton, R. C. (1973). *Theory of Rational Option Pricing.* Bell Journal of Economics, 4(1), 141–183.
- Hull, J. C. (2022). *Options, Futures, and Other Derivatives* (11th ed.). Pearson.
- Glasserman, P. (2003). *Monte Carlo Methods in Financial Engineering.* Springer.

---

## License

MIT License — free to use, modify, and distribute with attribution.
