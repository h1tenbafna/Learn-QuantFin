"""Utilities to plot payoffs using Plotly."""
from typing import Sequence
import numpy as np
import plotly.graph_objects as go


def plot_payoff(
    S_grid: np.ndarray,
    payoff: np.ndarray,
    title: str = "Payoff at Maturity"
) -> go.Figure:
    """Plot a single payoff curve."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=S_grid.tolist(),
            y=payoff.tolist(),
            mode="lines",
            name="Payoff"
        )
    )

    # Add zero line
    fig.add_trace(
        go.Scatter(
            x=[S_grid.min(), S_grid.max()],
            y=[0, 0],
            mode="lines",
            name="Zero",
            line=dict(dash="dash")
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Underlying Price at Maturity (S)",
        yaxis_title="Payoff",
        template="plotly_white"
    )

    return fig


def plot_multiple_payoffs(
    S_grid: np.ndarray,
    payoffs: Sequence[tuple[str, np.ndarray]]
) -> go.Figure:
    """Plot multiple payoff curves for comparison."""
    fig = go.Figure()

    for name, payoff in payoffs:
        fig.add_trace(
            go.Scatter(
                x=S_grid.tolist(),
                y=payoff.tolist(),
                mode="lines",
                name=name
            )
        )

    # zero line
    fig.add_trace(
        go.Scatter(
            x=[S_grid.min(), S_grid.max()],
            y=[0, 0],
            mode="lines",
            name="Zero",
            line=dict(dash="dash")
        )
    )

    fig.update_layout(
        title="Comparison of Payoff Profiles",
        xaxis_title="Underlying Price",
        yaxis_title="Payoff",
        template="plotly_white"
    )

    return fig
