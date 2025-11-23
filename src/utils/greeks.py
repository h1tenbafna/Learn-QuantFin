# src/utils/greeks.py

from __future__ import annotations
import numpy as np
from typing import Callable, Dict, Optional


# ============================================================
# Utility — finite-difference vanilla Greeks (BSM or any pricer)
# ============================================================

def finite_diff_greeks(
    pricer: Callable[..., Dict],
    S: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    q: float,
    option_type: str = "call",
    bump: float = 1e-4
) -> Dict[str, float]:
    """
    General numerical Greeks using central finite differences.

    pricer(...) must return {'price': value}.
    """

    def price(**kwargs):
        return pricer(**kwargs)["price"]

    # -------- Delta --------
    dS = bump * max(1.0, S)
    delta = (price(S=S + dS, K=K, r=r, sigma=sigma, T=T, q=q, option_type=option_type) -
             price(S=S - dS, K=K, r=r, sigma=sigma, T=T, q=q, option_type=option_type)) / (2 * dS)

    # -------- Gamma --------
    gamma = (
        price(S=S + dS, K=K, r=r, sigma=sigma, T=T, q=q, option_type=option_type)
        - 2 * price(S=S, K=K, r=r, sigma=sigma, T=T, q=q, option_type=option_type)
        + price(S=S - dS, K=K, r=r, sigma=sigma, T=T, q=q, option_type=option_type)
    ) / (dS ** 2)

    # -------- Vega --------
    dsig = bump
    vega = (
        price(S=S, K=K, r=r, sigma=sigma + dsig, T=T, q=q, option_type=option_type)
        - price(S=S, K=K, r=r, sigma=sigma - dsig, T=T, q=q, option_type=option_type)
    ) / (2 * dsig)

    # -------- Theta --------
    dT = bump
    theta = (
        price(S=S, K=K, r=r, sigma=sigma, T=T - dT, q=q, option_type=option_type)
        - price(S=S, K=K, r=r, sigma=sigma, T=T + dT, q=q, option_type=option_type)
    ) / (2 * dT)

    # -------- Rho --------
    dr = bump
    rho = (
        price(S=S, K=K, r=r + dr, sigma=sigma, T=T, q=q, option_type=option_type)
        - price(S=S, K=K, r=r - dr, sigma=sigma, T=T, q=q, option_type=option_type)
    ) / (2 * dr)

    return {
        "delta": float(delta),
        "gamma": float(gamma),
        "vega": float(vega),
        "theta": float(theta),
        "rho": float(rho),
    }


# ============================================================
# Monte Carlo numerical Greek helper
# ============================================================

def mc_finite_diff_greek(
    pricer: Callable[..., Dict],
    param: str,
    bump: float,
    base_args: Dict,
    n_paths: int = 20000,
    seed: Optional[int] = 123
) -> float:
    """
    Generic finite-difference Greek for Monte Carlo pricers.

    pricer(...) must accept same args and return {'price': value}.
    """
    args_up = dict(base_args)
    args_dn = dict(base_args)

    # bump selected param
    args_up[param] = base_args[param] + bump
    args_dn[param] = base_args[param] - bump

    p_up = pricer(**args_up)["price"]
    p_dn = pricer(**args_dn)["price"]

    return (p_up - p_dn) / (2 * bump)


# ============================================================
# Barrier Greeks (numeric, MC-based)
# ============================================================

def barrier_greeks_numeric(
    pricer: Callable[..., Dict],
    S: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    barrier: float,
    option_type: str,
    knock_type: str,
    n_paths: int = 5000,
    n_steps: int = 100,
    seed: int = 42,
    bump: float = 1e-4
) -> Dict[str, float]:
    """
    Compute numerical Greeks for barrier options using MC finite differences.
    """

    base_args = dict(
        S=S, K=K, r=r, sigma=sigma, T=T,
        barrier=barrier, option_type=option_type, knock_type=knock_type,
        n_paths=n_paths, n_steps=n_steps, seed=seed
    )

    # Delta
    dS = bump * max(1.0, S)
    delta = mc_finite_diff_greek(pricer, "S", dS, base_args, n_paths, seed)

    # Gamma
    gamma = (
        pricer(**{**base_args, "S": S + dS})["price"]
        - 2 * pricer(**base_args)["price"]
        + pricer(**{**base_args, "S": S - dS})["price"]
    ) / (dS ** 2)

    # Vega
    dsig = bump
    vega = mc_finite_diff_greek(pricer, "sigma", dsig, base_args, n_paths, seed)

    # Rho
    dr = bump
    rho = mc_finite_diff_greek(pricer, "r", dr, base_args, n_paths, seed)

    # Theta
    dT = bump
    theta = -mc_finite_diff_greek(pricer, "T", dT, base_args, n_paths, seed)

    return {
        "delta": float(delta),
        "gamma": float(gamma),
        "vega": float(vega),
        "theta": float(theta),
        "rho": float(rho),
    }
