from __future__ import annotations
import numpy as np
import streamlit as st


@st.cache_data
def make_S_grid(S0: float, pct: float = 0.6, steps: int = 401) -> np.ndarray:
    """
    Create symmetric grid around S0.
    pct = 0.6 → range from 40% below to 60% above.
    """
    low = S0 * (1.0 - pct)
    high = S0 * (1.0 + pct)
    return np.linspace(low, high, steps)
