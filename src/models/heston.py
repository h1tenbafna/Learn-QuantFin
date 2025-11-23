"""A simple Heston model path simulator (Euler-Maruyama on variance with full truncation)
and European option Monte Carlo pricing. Educational — not production-grade.
"""
from __future__ import annotations
import numpy as np
from typing import Optional


def heston_mc_price(S: float, K: float, r: float, T: float, v0: float, kappa: float, theta: float, xi: float, rho: float,
                    option_type: str = 'call', n_paths: int = 50000, n_steps: int = 100, seed: Optional[int] = None) -> dict:
    if seed is not None:
        np.random.seed(seed)
    dt = T / n_steps
    sqrt_dt = np.sqrt(dt)
    S_paths = np.full((n_paths,), S)
    v = np.full((n_paths,), v0)

    for t in range(n_steps):
        # correlated normals
        Z1 = np.random.normal(size=n_paths)
        Z2 = np.random.normal(size=n_paths)
        W_v = Z1
        W_s = rho * Z1 + np.sqrt(max(0.0, 1 - rho * rho)) * Z2

        # variance update (full truncation to keep v>=0)
        v = np.maximum(v + kappa * (theta - np.maximum(v, 0.0)) * dt + xi * np.sqrt(np.maximum(v, 0.0)) * sqrt_dt * W_v, 0.0)
        # asset update
        S_paths = S_paths * np.exp((r - 0.5 * v) * dt + np.sqrt(np.maximum(v, 0.0)) * sqrt_dt * W_s)

    if option_type == 'call':
        payoffs = np.maximum(S_paths - K, 0.0)
    else:
        payoffs = np.maximum(K - S_paths, 0.0)

    price = np.exp(-r * T) * payoffs.mean()
    se = payoffs.std(ddof=1) * np.exp(-r * T) / np.sqrt(n_paths)
    return {"price": float(price), "se": float(se), "samples": payoffs}