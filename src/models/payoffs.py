"""Payoff models for structured products.
All functions are vectorized and accept numpy arrays for underlying prices.
Return values are in currency units (same unit as underlying price).
"""
from __future__ import annotations
import numpy as np


def payoff_plain_call(S: np.ndarray, K: float) -> np.ndarray:
    """European call payoff: max(S-K,0)"""
    return np.maximum(S - K, 0.0)


def payoff_plain_put(S: np.ndarray, K: float) -> np.ndarray:
    """European put payoff: max(K-S,0)"""
    return np.maximum(K - S, 0.0)


def payoff_principal_protected_note(
    S: np.ndarray,
    principal: float,
    participation: float,
    strike: float
) -> np.ndarray:
    """
    Principal Protected Note:
    payoff = principal + participation * principal * max(S/strike - 1, 0)
    """
    rel_return = np.maximum(S / strike - 1.0, 0.0)
    return principal + participation * principal * rel_return


def payoff_reverse_convertible(
    S: np.ndarray,
    nominal: float,
    coupon: float,
    strike: float
) -> np.ndarray:
    """
    Reverse Convertible (simplified):
    - If S >= strike: pay nominal + coupon
    - If S < strike: deliver shares (nominal * S / strike)
    """
    return np.where(
        S >= strike,
        nominal * (1.0 + coupon),
        nominal * (S / strike)
    )


def payoff_autocallable(
    S: np.ndarray,
    S0: float,
    strike: float,
    coupon: float,
    knock_level: float,
    observation_barrier: float
) -> np.ndarray:
    """
    Simplified autocall payoff:
    If S >= knock_level: autocall -> receive S0 * (1 + coupon)
    Else: payoff = min(S, S0)
    """
    autocall = np.where(S >= knock_level, 1.0, 0.0)
    payout_if_called = S0 * (1.0 + coupon)
    payout_if_not_called = np.minimum(S, S0)
    return autocall * payout_if_called + (1 - autocall) * payout_if_not_called


def payoff_barrier_option(
    S: np.ndarray,
    K: float,
    barrier: float,
    option_type: str = "call",
    knock_in: bool = True
) -> np.ndarray:
    """
    Simplified barrier option (single check only).
    knock-in: pays only if barrier is crossed.
    """
    if option_type == "call":
        vanilla = payoff_plain_call(S, K)
    else:
        vanilla = payoff_plain_put(S, K)

    return np.where(
        S >= barrier,
        vanilla if knock_in else np.zeros_like(vanilla),
        np.zeros_like(vanilla)
    )
