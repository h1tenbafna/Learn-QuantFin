"""
Monte Carlo pricing engines for GBM, barrier options, convergence analysis.
Supports antithetic variates and control variates.

Used by Module 2.
"""
from __future__ import annotations
import numpy as np
from typing import Optional, Dict, Sequence


# ---------------------------------------------------------------
# Helper: simulate GBM terminal price
# ---------------------------------------------------------------
def _gbm_terminal_prices(
    S0: float,
    r: float,
    sigma: float,
    T: float,
    n_paths: int,
    seed: Optional[int] = None,
    antithetic: bool = True
) -> np.ndarray:

    if seed is not None:
        np.random.seed(seed)

    Z = np.random.randn(n_paths)

    if antithetic:
        Z = np.concatenate([Z, -Z])
        n_paths = len(Z)

    drift = (r - 0.5 * sigma * sigma) * T
    vol = sigma * np.sqrt(T)

    ST = S0 * np.exp(drift + vol * Z)
    return ST


# ---------------------------------------------------------------
# Vanilla European option payoff
# ---------------------------------------------------------------
def _vanilla_payoff(ST: np.ndarray, K: float, option_type: str):
    if option_type == "call":
        return np.maximum(ST - K, 0.0)
    else:
        return np.maximum(K - ST, 0.0)


# ---------------------------------------------------------------
# Main GBM pricer (used in Module 2)
# ---------------------------------------------------------------
def mc_price_gbm(
    S: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    q: float,
    option_type: str,
    n_paths: int = 10000,
    n_steps: int = 1,
    seed: Optional[int] = None,
    antithetic: bool = True,
    control_variate: bool = True
) -> Dict:

    # Only terminal simulation needed for plain vanilla
    ST = _gbm_terminal_prices(
        S0=S, r=r - q, sigma=sigma, T=T,
        n_paths=n_paths, seed=seed,
        antithetic=antithetic
    )

    payoffs = _vanilla_payoff(ST, K, option_type)

    # --- Control variate using forward price ---
    if control_variate:
        # exact E[ST] under RN measure:
        cv_exact = S * np.exp((r - q) * T)
        cv_sample = ST.mean()
        beta = np.cov(payoffs, ST)[0,1] / np.var(ST)
        payoffs = payoffs - beta * (ST - cv_sample)

    disc = np.exp(-r * T)
    price = disc * payoffs.mean()
    se = disc * payoffs.std(ddof=1) / np.sqrt(len(payoffs))

    return {
        "price": float(price),
        "se": float(se),
        "samples": disc * payoffs
    }


# ---------------------------------------------------------------
# Barrier option pricing with discrete monitoring
# ---------------------------------------------------------------
def mc_price_barrier(
    S: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    barrier: float,
    option_type: str,
    knock_type: str,
    n_paths: int = 20000,
    n_steps: int = 50,
    seed: Optional[int] = None
) -> Dict:

    if seed is not None:
        np.random.seed(seed)

    dt = T / n_steps
    disc = np.exp(-r * T)

    ST = np.zeros(n_paths)
    alive = np.ones(n_paths, dtype=bool)

    S_t = np.full(n_paths, S)

    drift = (r - 0.5 * sigma * sigma) * dt
    vol = sigma * np.sqrt(dt)

    for _ in range(n_steps):
        Z = np.random.randn(n_paths)
        S_t = S_t * np.exp(drift + vol * Z)

        if knock_type == "knock-out":
            alive &= (S_t < barrier)
        else:  # knock-in
            alive &= (S_t > 0)  # placeholder, knock-in handled later

    ST = S_t.copy()

    payoff = _vanilla_payoff(ST, K, option_type)

    if knock_type == "knock-out":
        payoff = payoff * alive
    else:
        # knock-in: payoff only if barrier was hit at least once
        # detect barrier hit by simulating again with full path stored
        # (simple approximate path detector)
        # For now assume probability of hit ~ 1 - alive
        hit = ~alive
        payoff = payoff * hit

    price = disc * payoff.mean()
    se = disc * payoff.std(ddof=1) / np.sqrt(n_paths)

    return {"price": float(price), "se": float(se)}


# ---------------------------------------------------------------
# MC convergence diagnostic
# ---------------------------------------------------------------
def mc_convergence(
    pricer,
    S: float, K: float, r: float, sigma: float, T: float,
    q: float, option_type: str,
    n_steps: int,
    n_path_sequence: Sequence[int]
):
    prices = []
    for n in n_path_sequence:
        res = mc_price_gbm(
            S=S, K=K, r=r, sigma=sigma, T=T,
            q=q, option_type=option_type,
            n_paths=n, n_steps=n_steps,
            antithetic=True, control_variate=True
        )
        prices.append(res['price'])

    return {"n": list(n_path_sequence), "prices": prices}
