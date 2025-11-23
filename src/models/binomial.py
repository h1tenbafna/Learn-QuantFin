"""Cox-Ross-Rubinstein binomial tree for European and American options.
"""
from __future__ import annotations
import numpy as np
from typing import Literal


def crr_price(S: float, K: float, r: float, sigma: float, T: float, steps: int = 100, q: float = 0.0, option_type: Literal['call','put']='call', american: bool = False) -> float:
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    disc = np.exp(-r * dt)
    p = (np.exp((r - q) * dt) - d) / (u - d)

    # terminal stock prices
    ST = S * (u ** np.arange(steps, -1, -1)) * (d ** np.arange(0, steps + 1, 1))
    if option_type == 'call':
        values = np.maximum(ST - K, 0.0)
    else:
        values = np.maximum(K - ST, 0.0)

    # backward induction
    for i in range(steps - 1, -1, -1):
        values = disc * (p * values[0:i+1] + (1 - p) * values[1:i+2])
        if american:
            # early exercise
            ST = S * (u ** np.arange(i, -1, -1)) * (d ** np.arange(0, i + 1, 1))
            if option_type == 'call':
                values = np.maximum(values, ST - K)
            else:
                values = np.maximum(values, K - ST)
    return float(values[0])