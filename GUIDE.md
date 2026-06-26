# Options Pricing: A Beginner's Guide for Quant Developers

> **Who this is for:** CS students who know Python and basic statistics but have never touched financial derivatives. No finance background required — only curiosity.

---

## Table of Contents

1. [What Is an Option?](#1-what-is-an-option)
2. [Key Inputs — The Five Variables](#2-key-inputs)
3. [The Black-Scholes Formula](#3-the-black-scholes-formula)
4. [Monte Carlo Simulation](#4-monte-carlo-simulation)
5. [The Greeks](#5-the-greeks)
6. [Implied Volatility](#6-implied-volatility)
7. [Where to Go From Here](#7-where-to-go-from-here)

---

## 1. What Is an Option?

### The Intuition — A Real-World Analogy

Imagine you're at a farmers market and you spot a rare vinyl record for $100. You're not sure you want it yet, but you're worried someone else will buy it. The vendor agrees: *"Pay me $5 right now and I'll hold it for you until next Saturday at $100. If you don't come back, I keep the $5."*

You've just bought an **option**:
- You paid a **premium** ($5) for the right — but not the obligation — to buy the record.
- The **strike price** is $100.
- The **expiry** is next Saturday.

If the record turns out to be worth $150, you exercise and profit $45. If it's worth $60, you walk away — downside capped at $5.

### Call vs Put

| Type | Right to... | Profit when... |
|------|-------------|----------------|
| **Call** | Buy at strike | Stock rises above K |
| **Put** | Sell at strike | Stock falls below K |

### Payoff at Expiry

$$\text{Call payoff} = \max(S_T - K,\ 0)$$
$$\text{Put payoff} = \max(K - S_T,\ 0)$$

The `max(..., 0)` is the walk-away clause — you only exercise if it's profitable.

---

## 2. Key Inputs

Every option pricing model takes five inputs:

| Symbol | Name | Intuition |
|--------|------|-----------|
| **S** | Current stock price | Where are we now? |
| **K** | Strike price | The goal post — never changes |
| **T** | Time to expiry (years) | Length of the game. More time = more valuable |
| **r** | Risk-free rate | Baseline cost of capital (e.g., T-bill yield) |
| **σ** | Volatility | How wildly the stock moves. Uncertainty = option value |

**Key insight on σ:** Volatility is measured as the annualized standard deviation of log returns. Both calls and puts get more valuable when vol is high — a lottery ticket is only worth something because outcomes vary widely.

```python
import numpy as np
prices = np.array([100, 102, 99, 105, 103, 108])
log_returns = np.diff(np.log(prices))
annual_vol = np.std(log_returns, ddof=1) * np.sqrt(252)
print(f"Historical Vol: {annual_vol:.2%}")
```

---

## 3. The Black-Scholes Formula

### The Formula

**Call price:**
$$C = S \cdot N(d_1) - K e^{-rT} \cdot N(d_2)$$

**Put price:**
$$P = K e^{-rT} \cdot N(-d_2) - S \cdot N(-d_1)$$

Where:
$$d_1 = \frac{\ln(S/K) + \left(r + \frac{\sigma^2}{2}\right)T}{\sigma\sqrt{T}}, \quad d_2 = d_1 - \sigma\sqrt{T}$$

$N(\cdot)$ is the cumulative standard normal distribution.

### What Are d₁ and d₂?

- **$N(d_2)$** = the risk-neutral probability the option expires in-the-money
- **$N(d_1)$** = the option's Delta (how much the price moves per $1 stock move)

Break down the call formula:
$$C = \underbrace{S \cdot N(d_1)}_{\text{expected stock received}} - \underbrace{K e^{-rT} \cdot N(d_2)}_{\text{expected strike paid}}$$

### Put-Call Parity (sanity check)
$$C - P = S - K e^{-rT}$$

---

## 4. Monte Carlo Simulation

### The Idea

1. Simulate thousands of future stock price paths (using GBM)
2. Calculate the option payoff on each path
3. Average the payoffs, discount back to today

This converges to the same answer as Black-Scholes — same math, different approach. More powerful for exotic options where no formula exists.

### Geometric Brownian Motion (GBM)

Stock prices follow:
$$S_{t+\Delta t} = S_t \cdot \exp\!\left[\left(r - \frac{\sigma^2}{2}\right)\Delta t + \sigma\sqrt{\Delta t}\cdot \varepsilon\right], \quad \varepsilon \sim N(0,1)$$

The $-\frac{\sigma^2}{2}$ is the **Itô correction** — keeps expected value correct under log transformation.

**Key:** Use $r$ (not $\mu$) for drift — we price in the risk-neutral world.

### Convergence

MC error scales as $O(1/\sqrt{N})$ — to halve error, need 4× more simulations. With N=100,000 you're within ~0.1% of BS.

---

## 5. The Greeks

Partial derivatives of option price — tell you how exposed you are to each risk factor.

| Greek | Measures | Sign (long call) | Intuition |
|-------|----------|-----------------|-----------|
| **Δ Delta** | ∂C/∂S | 0 to +1 | How much option moves with stock |
| **Γ Gamma** | ∂²C/∂S² | Positive | How fast Delta itself changes (acceleration) |
| **Θ Theta** | ∂C/∂t | Negative | Daily time decay — the melting ice cube |
| **ν Vega** | ∂C/∂σ | Positive | Higher vol → more valuable option |
| **ρ Rho** | ∂C/∂r | Positive | Rate hike makes deferring strike payment better |

### Key Relationships
- **Gamma vs Theta tradeoff:** Long gamma (good, your delta improves as stock moves) costs you theta (bad, daily decay). The central tension of options trading.
- **Vega matters most** for long-dated options — a 1% vol move on a 2-year option is a huge dollar impact.
- **Theta is highest** for ATM options near expiry — fastest decay.

---

## 6. Implied Volatility

### HV vs IV

| Historical Vol | Implied Vol |
|----------------|-------------|
| Backward-looking | Forward-looking |
| From past price data | Extracted from market prices |
| Misses upcoming events | Spikes before earnings, elections |
| Easy to compute | Requires root-finding |

**IV = solving Black-Scholes in reverse.** Given the market price, find the σ that produces it.

```python
from scipy.optimize import brentq

def implied_vol(market_price, S, K, T, r, option_type='call'):
    def objective(sigma):
        return bs_price(S, K, T, r, sigma, option_type) - market_price
    return brentq(objective, 1e-6, 5.0, xtol=1e-6)
```

### The Vol Smile / Skew

In theory (pure BS): same IV for all strikes at same expiry. In practice: **no**.

For equity indices you see a **skew** (smirk) — OTM puts have much higher IV than OTM calls:

```
IV
 |  *
 |    *
 |      *
 |        * * *
 +----K----ATM----K---- Strike
  (OTM put)    (OTM call)
```

**Why?** Crash risk. Institutions buy OTM puts for crash protection → high demand → high price → high IV. Black-Scholes underprices left-tail risk.

**The VIX** is literally the implied vol of S&P 500 options — the market's fear gauge.

> "Black-Scholes is wrong, but usefully wrong — the smile tells you exactly *how* it's wrong."

---

## 7. Where to Go From Here

| Next Step | Why |
|-----------|-----|
| Pull real option chains with `yfinance` | Compare BS price to market, compute live IV |
| Build a 3D vol surface (strike × expiry) | The full picture of market-implied vol |
| Price path-dependent options (Asian, barrier) | MC shines here — no closed form |
| Simulate delta-hedging P&L | Re-derives BS from scratch, deep intuition |
| Study Heston stochastic vol model | Vol smile emerges naturally |

### Library Stack
```python
import yfinance      # Real option chain data
import numpy         # Numerical computation
import scipy.stats   # Normal CDF/PDF
import scipy.optimize # Root-finding for IV
import matplotlib    # Static plots
import plotly        # Interactive vol surfaces
```

---

*All models are wrong, but some are useful. — George Box*
