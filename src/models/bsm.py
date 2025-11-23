"""Black-Scholes-Merton analytic formulas (vanilla European options).
"""
from __future__ import annotations
import math
from typing import Tuple
import numpy as np
from scipy.stats import norm


def bs_price(S: float, K: float, r: float, sigma: float, T: float, q: float = 0.0, option_type: str = "call") -> float:
    """Return Black-Scholes-Merton price for European call/put (continuous dividend yield q)."""
    if T <= 0:
        # payoff at maturity
        return max(0.0, S - K) if option_type == "call" else max(0.0, K - S)
    sqrtT = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT
    if option_type == "call":
        price = S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    else:
        price = K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)
    return float(price)


def bs_vega(S: float, K: float, r: float, sigma: float, T: float, q: float = 0.0) -> float:
    """Analytic vega (per 1 vol unit)"""
    if T <= 0:
        return 0.0
    sqrtT = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrtT)
    return float(S * math.exp(-q * T) * norm.pdf(d1) * sqrtT)