"""Module 1: Structured Products Fundamentals (Balanced, Enhanced)

Educational, payoff-focused module with extra product types and educational features.
This module intentionally does NOT perform valuation (NPV/pricing). Those belong in Module 2.
"""
from __future__ import annotations
from typing import Optional, Sequence, Tuple

import io
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import plotly.io as pio

from src.visualizations.payoff_plotly import plot_payoff, plot_multiple_payoffs
from src.models.payoffs import (
    payoff_plain_call,
    payoff_plain_put,
    payoff_principal_protected_note,
    payoff_reverse_convertible,
    payoff_autocallable,
    payoff_barrier_option,
)
from src.modules.helpers import make_S_grid

# ----------------------
# Module-level notes
# ----------------------
# This module is educational. Pricing (discounting, Monte Carlo, Greeks numerical) is reserved for Module 2.
# We provide analytical formulae and replication intuition here for interview and learning purposes.


# ----------------------
# Visual style helper
# ----------------------
def _style_plot(fig: go.Figure) -> go.Figure:
    """Apply a minimal white theme to Plotly figures and set layout defaults."""
    fig.update_layout(template="plotly_white", margin=dict(l=40, r=10, t=50, b=40))
    return fig


# ----------------------
# Deterministic sample paths (for explanation only)
# ----------------------
def sample_paths(S0: float = 100.0, T: float = 1.0, n_steps: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """Return deterministic example paths for intuition (no stochastic RNG).

    Produces three illustrative paths: uptrend, downtrend, oscillating.
    times: (n_steps+1,)
    paths: (3, n_steps+1)
    """
    times = np.linspace(0.0, T, n_steps + 1)
    up = S0 * (1.0 + 0.05 * times)
    down = S0 * (1.0 - 0.04 * times)
    osc = S0 * (1.0 + 0.08 * np.sin(4 * np.pi * times) * (1 - times / T))
    paths = np.vstack([up, down, osc])
    return times, paths


# ----------------------
# Educational helpers
# ----------------------
def _download_plotly_fig(fig: go.Figure, filename: str = "chart.png") -> None:
    """Attempt to convert a Plotly fig to PNG bytes and expose as a download button.

    Uses kaleido if available via plotly.io.to_image. If conversion fails, provide SVG and HTML fallbacks,
    plus a clear message about installing kaleido (`pip install -U kaleido`).
    """
    # Unique keys to avoid Streamlit widget collisions
    png_key = f"dl_png_{abs(hash(filename))}"
    svg_key = f"dl_svg_{abs(hash(filename))}"
    html_key = f"dl_html_{abs(hash(filename))}"
    install_key = f"dl_install_{abs(hash(filename))}"


    # Try SVG
    try:
        svg_bytes = pio.to_image(fig, format="svg")
        st.download_button(label="Download chart as SVG", data=svg_bytes, file_name=filename.replace(".png", ".svg"), mime="image/svg+xml", key=svg_key)
        return
    except Exception:
        # ignore SVG failure
        pass

    # HTML fallback (interactive)
    try:
        html_bytes = fig.to_html(full_html=True, include_plotlyjs="cdn").encode("utf-8")
        st.download_button(label="Download interactive chart (HTML)", data=html_bytes, file_name=filename.replace(".png", ".html"), mime="text/html", key=html_key)
    except Exception:
        st.info("Unable to create an HTML export; please take a screenshot as fallback.")



def _show_walkthrough(title: str, steps: Sequence[str]) -> None:
    """Show a step-by-step walkthrough within an expander for educational mode."""
    with st.expander(f"Step-by-step: {title}"):
        for i, s in enumerate(steps, start=1):
            st.markdown(f"**Step {i}.** {s}")


def _show_common_misconceptions(items: Sequence[str]) -> None:
    """List common misconceptions for a product."""
    with st.expander("Common misconceptions"):
        for m in items:
            st.markdown(f"- {m}")


def _quiz(question: str, options: Sequence[str], correct_index: int) -> None:
    """Simple single-question quiz; immediate feedback shown.

    Keeps learner engaged; not a formal assessment.

    Uses session_state-backed keys so multiple quizzes on the page don't collide.
    """
    # derive keys from question hash to avoid collisions
    qhash = abs(hash(question)) % (10 ** 8)
    radio_key = f"quiz_radio_{qhash}"
    button_key = f"quiz_button_{qhash}"
    result_key = f"quiz_result_{qhash}"

    # Initialize session state for this quiz if not present
    if result_key not in st.session_state:
        st.session_state[result_key] = None

    # Radio selection
    choice = st.radio(question, options, key=radio_key)

    # Check button
    if st.button("Check answer", key=button_key):
        idx = options.index(choice)
        if idx == correct_index:
            st.session_state[result_key] = True
            st.success("Correct — well done!")
        else:
            st.session_state[result_key] = False
            st.error(f"Incorrect. Correct answer: {options[correct_index]}")

    # Optionally show previous result
    if st.session_state[result_key] is True:
        st.write(":white_check_mark: You previously answered correctly.")
    elif st.session_state[result_key] is False:
        st.write(":x: You previously answered incorrectly. Try again.")


# ----------------------
# Sidebar + Page Layout
# ----------------------
def render() -> None:
    """Entrypoint to render Module 1.

    Note: Do NOT call st.set_page_config here. That must be called in src/app.py only.
    """
    # Page title and intro
    st.title("Module 1 — Structured Products Fundamentals")
    st.markdown(
        """
        **Purpose:** Interactive educational module that explains structured product payoffs, path dependence, and replication intuition.

        Use the sidebar to navigate between products and enable Educational Mode for additional learning content.
        """
    )

    # Educational mode toggle
    st.sidebar.header("Module 1 Settings")
    educational_mode = st.sidebar.checkbox("Educational Mode", value=True, help="Show step-by-step walkthroughs, misconceptions, and quizzes.")

    # Sidebar navigation
    st.sidebar.subheader("Navigation")
    section = st.sidebar.radio("Select section", [
        "Overview",
        "Autocallables",
        "Principal Protected Notes",
        "Reverse Convertibles",
        "Digital / Binary Structures",
        "Range Accrual Notes",
        "Equity-Linked Notes",
        "Barrier Options",
        "Product Comparison",
        "Path-Dependence Demo",
        "Interview Talking Points",
    ])

    # Dispatch pages
    if section == "Overview":
        _page_overview(educational_mode)
    elif section == "Autocallables":
        _page_autocallables(educational_mode)
    elif section == "Principal Protected Notes":
        _page_ppn(educational_mode)
    elif section == "Reverse Convertibles":
        _page_reverse_convertible(educational_mode)
    elif section == "Digital / Binary Structures":
        _page_digital(educational_mode)
    elif section == "Range Accrual Notes":
        _page_range_accrual(educational_mode)
    elif section == "Equity-Linked Notes":
        _page_eln(educational_mode)
    elif section == "Barrier Options":
        _page_barrier_options(educational_mode)
    elif section == "Product Comparison":
        _page_compare(educational_mode)
    elif section == "Path-Dependence Demo":
        _page_path_demo(educational_mode)
    else:
        _page_interview(educational_mode)


# ----------------------
# Pages
# ----------------------
def _page_overview(educational: bool) -> None:
    st.header("Overview — Structured Products Fundamentals")
    st.markdown(
        """
        This module covers common structured products and explains how payoffs are constructed.

        In *Educational Mode* you will see walkthroughs and quizzes to test understanding.
        """
    )
    st.subheader("What you will learn")
    st.markdown("""
    - Payoff mechanics for Autocallables, PPNs, Reverse Convertibles, Digital/Binary structures, Range Accruals and Barrier Options.
    - Path dependence intuition and scenario analysis.
    - Replication intuition using vanilla options (no pricing).
    """)

    if educational:
        st.markdown("---")
        st.markdown("**Suggested reading:** Hull (Options, Futures, and Other Derivatives), Brigo & Mercurio (for interest-rate exotics).")


# ----------------------
# Autocallables (Basic, Phoenix, Athena)
# ----------------------
def _page_autocallables(educational: bool) -> None:
    st.header("Autocallable Notes — Basic, Phoenix, Athena")
    tabs = st.tabs(["Overview", "Payoff Diagram & Scenarios", "Phoenix (Memory Coupon)", "Athena (Barrier)", "Risks & Suitability", "Quiz"])

    # Overview
    with tabs[0]:
        st.subheader("Overview")
        st.markdown(
            """
            An autocallable pays periodic coupons and may be called early if the underlying is at or above the autocall level on observation dates.
            Key design levers: observation schedule, knock levels, coupon amounts, and memory features.
            """
        )
        if educational:
            _show_walkthrough("Autocallable logic", [
                "Define observation schedule and knock levels.",
                "At each observation, check if the underlying is >= knock level.",
                "If called, pay principal + coupon and stop further observations.",
                "If never called, payoff depends on final payoff type (e.g., return of principal or delivery).",
            ])

    # Payoff Diagram & scenarios
    with tabs[1]:
        st.subheader("Payoff Diagram — Multiple scenarios")
        S0 = st.number_input("S0 (reference)", value=100.0, key="ac_S0_2")
        coupon = st.number_input("Coupon fraction (illustration)", value=0.06, key="ac_coupon_2")
        knock = st.number_input("Autocall level", value=110.0, key="ac_knock_2")

        S = make_S_grid(S0, pct=0.6)
        base_payoff = payoff_autocallable(S, S0=S0, strike=S0 * 0.9, coupon=coupon, knock_level=knock, observation_barrier=knock)

        # Scenario paths (deterministic): show how different path shapes interact with observation levels
        times, paths = sample_paths(S0=S0, T=1.0, n_steps=80)
        fig = plot_payoff(S, base_payoff, title="Autocallable payoff + scenario end-points")
        # overlay scenario end-points as vertical markers at S_T
        for i, label in enumerate(["Uptrend", "Downtrend", "Oscillating"]):
            st.write(f"Scenario: {label} — final S = {paths[i, -1]:.2f}")
            fig.add_trace(go.Scatter(x=[paths[i, -1]], y=[np.interp(paths[i, -1], S, base_payoff)], mode="markers", name=f"{label} endpoint"))
        _style_plot(fig)
        st.plotly_chart(fig, use_container_width=True)
        _download_plotly_fig(fig, filename="autocallable_payoff.png")

    # Phoenix (concept + optional simple schematic)
    with tabs[2]:
        st.subheader("Phoenix — Coupon Memory")
        st.markdown("Phoenix structures accumulate missed coupons and pay them if an autocall occurs later (conceptual).")
        if educational:
            _show_walkthrough("Phoenix memory accumulation", [
                "Track coupon payments at each observation.",
                "If an observation misses the coupon (underlying below threshold), remember the coupon.",
                "When a later autocall occurs, pay the sum of remembered coupons plus current coupon.",
            ])
            _show_common_misconceptions([
                "Memory guarantees higher yield without additional risk: incorrect — it depends on path and call probability.",
                "Memory avoids issuer credit risk: incorrect — issuer default still removes protection.",
            ])

    # Athena short description
    with tabs[3]:
        st.subheader("Athena — Barrier-linked Autocall")
        st.markdown("Athena links coupons/calls to barrier conditions; effectively a hybrid between autocallable and barrier options.")

    # Risks
    with tabs[4]:
        st.subheader("Risks & Suitability")
        st.markdown("- Early redemption and reinvestment risk\n- Issuer credit risk\n- Path-dependence increases monitoring and hedging complexity")

    # Quiz
    with tabs[5]:
        if educational:
            _quiz(
                "Which lever increases the chance of early call?",
                ["Lower knock level", "Higher knock level", "Longer maturity"],
                correct_index=0,
            )


# ----------------------
# Principal Protected Note (PPN)
# ----------------------
def _page_ppn(educational: bool) -> None:
    st.header("Principal Protected Note (PPN)")
    tabs = st.tabs(["Overview", "Payoff Diagram", "Replication Intuition", "Risks", "Quiz"])

    with tabs[0]:
        st.markdown("PPNs combine a capital-protecting fixed-income component and an equity option for upside participation.")
        if educational:
            _show_walkthrough("PPN construction", [
                "Purchase a zero-coupon bond that returns principal at maturity.",
                "Use remaining premium to buy a call (or call spread) to provide upside exposure.",
            ])

    with tabs[1]:
        S0 = st.number_input("S0", value=100.0, key="ppn_s0_2")
        principal = st.number_input("Principal (P)", value=1000.0, key="ppn_principal_2")
        participation = st.number_input("Participation (alpha)", value=0.6, key="ppn_part_2")
        S = make_S_grid(S0, pct=0.6)
        payoff = payoff_principal_protected_note(S, principal=principal, participation=participation, strike=S0)
        fig = plot_payoff(S, payoff, title="PPN payoff")
        _style_plot(fig)
        st.plotly_chart(fig, use_container_width=True)
        _download_plotly_fig(fig, filename="ppn_payoff.png")

    with tabs[2]:
        st.subheader("Replication intuition")
        st.markdown("""
        Conceptually: PPN ≈ ZCB(maturity, P) + α * Call(S_T, K).

        In interviews, explain: you fund the ZCB to secure principal, remaining budget buys option exposure. For capped participation use call spreads.
        """)
        if educational:
            st.markdown("**Replication with vanillas (intuitive):**")
            st.markdown("- Use ZCB to guarantee principal at maturity.\n- Buy a call or call-spread to achieve participation up to cap.")

    with tabs[3]:
        st.markdown("Risks: issuer credit (primary), low upside for high protection, fees and complexity.")

    with tabs[4]:
        if educational:
            _quiz(
                "Which component guarantees principal in a PPN?",
                ["Call option", "Zero-coupon bond", "Forward contract"],
                correct_index=1,
            )


# ----------------------
# Reverse Convertible (expanded)
# ----------------------
def _page_reverse_convertible(educational: bool) -> None:
    st.header("Reverse Convertible")
    tabs = st.tabs(["Overview", "Payoff Diagram & Scenarios", "Mechanics", "Replication & Greeks", "Quiz"])

    with tabs[0]:
        st.markdown("Reverse convertibles sell high coupons in exchange for downside exposure to the underlying.")

    with tabs[1]:
        S0 = st.number_input("S0", value=100.0, key="rc_s0_2")
        nominal = st.number_input("Nominal (N)", value=1000.0, key="rc_nominal_2")
        coupon = st.number_input("Coupon (fraction)", value=0.08, key="rc_coupon_2")
        strike = st.number_input("Strike (K)", value=80.0, key="rc_strike_2")
        S = make_S_grid(S0, pct=0.7)
        payoff = payoff_reverse_convertible(S, nominal=nominal, coupon=coupon, strike=strike)
        fig = plot_payoff(S, payoff, title="Reverse Convertible payoff")
        _style_plot(fig)
        st.plotly_chart(fig, use_container_width=True)
        _download_plotly_fig(fig, filename="reverse_convertible.png")

        if educational:
            _show_walkthrough("Reverse convertible payoff logic", [
                "Investor receives coupon if underlying stays above strike at maturity.",
                "If underlying below strike, investor receives shares or cash equivalent (loss).",
            ])

    with tabs[2]:
        st.markdown("Mechanics: issuer shorts a put to fund coupon; investors effectively sell downside protection.")

    with tabs[3]:
        st.subheader("Replication & Greeks (intuitive)")
        st.markdown("""
        - Replication: combine funding instrument + short put (or covered call).
        - Greeks: delta exposure is similar to being short a put; explain sign/shape qualitatively in interviews.
        """)
        if educational:
            _show_common_misconceptions([
                "High coupon always compensates fully for downside: not necessarily; drawdowns can exceed coupon.",
            ])

    with tabs[4]:
        if educational:
            _quiz(
                "Reverse convertibles provide which primary benefit to investors?",
                ["Downside protection", "High coupon yield", "Full equity upside"],
                correct_index=1,
            )


# ----------------------
# Digital / Binary options structures
# ----------------------
def _page_digital(educational: bool) -> None:
    st.header("Digital / Binary Option Structures")
    tabs = st.tabs(["Overview", "Binary Payoff Diagrams", "Embedded Digitals", "Quiz"])

    with tabs[0]:
        st.markdown("Binary options pay a fixed payoff if the underlying meets a condition at maturity (e.g., S_T >= K).")
        if educational:
            _show_walkthrough("Binary payoff intuition", [
                "Binary: payoff = 1_{S_T >= K} * PAYOFF_AMOUNT.",
                "Useful for precise event bets (e.g., barrier touches, vanillas replacement).",
            ])

    with tabs[1]:
        st.subheader("Binary payoff")
        S0 = st.number_input("S0", value=100.0, key="dig_s0")
        K = st.number_input("Strike K", value=100.0, key="dig_k")
        payoff_amt = st.number_input("Payoff amount", value=100.0, key="dig_amt")
        S = make_S_grid(S0, pct=0.6)
        binary_payoff = np.where(S >= K, payoff_amt, 0.0)
        fig = plot_payoff(S, binary_payoff, title="Binary / Digital payoff")
        _style_plot(fig)
        st.plotly_chart(fig, use_container_width=True)
        _download_plotly_fig(fig, filename="binary_payoff.png")

    with tabs[2]:
        st.subheader("Embedded digitals")
        st.markdown("Digitals are often embedded as coupons or trigger payments in structured notes (e.g., digital coupon if S_t > K).")
        if educational:
            _show_common_misconceptions([
                "Binary payoffs are always cheap: their cost depends on volatility and event probability.",
            ])

    with tabs[3]:
        if educational:
            _quiz(
                "A digital option pays what?",
                ["Proportional payoff to S_T", "Fixed amount if condition met", "Continuous payoff"],
                correct_index=1,
            )


# ----------------------
# Range Accrual Notes
# ----------------------
def _page_range_accrual(educational: bool) -> None:
    st.header("Range Accrual Notes")
    tabs = st.tabs(["Overview", "Payoff Diagram", "Path Scenarios", "Mechanics & Risks", "Quiz"])

    with tabs[0]:
        st.markdown("Range accruals pay coupons based on the fraction of observation days the underlying stays within a range (e.g., between L and U).")
        if educational:
            _show_walkthrough("Range accrual calculation", [
                "Define observation schedule (daily, weekly)",
                "Count days where S_t in [L, U].",
                "Accrued coupon = (count / total_obs) * coupon_rate * notional.",
            ])

    with tabs[1]:
        st.subheader("Simplified payoff diagram (final fraction-of-time view)")
        S0 = st.number_input("S0", value=100.0, key="ra_s0")
        lower = st.number_input("Lower bound L", value=90.0, key="ra_L")
        upper = st.number_input("Upper bound U", value=110.0, key="ra_U")
        coupon = st.number_input("Coupon fraction (if 100% in range)", value=0.05, key="ra_coupon")

        # For diagram purpose: compute fraction of time in range for example deterministic paths
        times, paths = sample_paths(S0=S0, T=1.0, n_steps=80)
        fractions = []
        for i in range(paths.shape[0]):
            frac = np.mean((paths[i, :] >= lower) & (paths[i, :] <= upper))
            fractions.append(frac)
        df = pd.DataFrame({"Scenario": ["Uptrend", "Downtrend", "Oscillating"], "FractionInRange": fractions})
        st.table(df)
        st.markdown("This illustrates how path behavior drives coupon accrual: oscillating paths may earn more coupon if they spend more time inside the range.")

    with tabs[2]:
        st.subheader("Path scenario visualization")
        fig = go.Figure()
        labels = ["Uptrend", "Downtrend", "Oscillating"]
        for i in range(paths.shape[0]):
            fig.add_trace(go.Scatter(x=times, y=paths[i, :], mode="lines", name=labels[i]))
            # shade the in-range region visually
            fig.add_hrect(y0=lower, y1=upper, fillcolor="LightGreen", opacity=0.1, layer="below", line_width=0)
        fig.update_layout(title="Range accrual scenarios", template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
        _download_plotly_fig(fig, filename="range_accrual_scenarios.png")

    with tabs[3]:
        st.markdown("Mechanics: observation schedule, day-count conventions, and event definitions matter. Risks: path dependence, autocorrelation, and skew in realized accruals.")

    with tabs[4]:
        if educational:
            _quiz(
                "Range accrual coupon depends primarily on: ",
                ["Final price only", "Fraction of observation periods inside range", "Volatility only"],
                correct_index=1,
            )


# ----------------------
# Equity-Linked Notes (ELN)
# ----------------------
def _page_eln(educational: bool) -> None:
    st.header("Equity-Linked Notes (ELNs)")
    tabs = st.tabs(["Overview", "Payoff Variants", "Use Cases"])

    with tabs[0]:
        st.markdown("ELNs are flexible — often principal + conditional upside or digital coupons.")

    with tabs[1]:
        S0 = st.number_input("S0", value=100.0, key="eln_s0_3")
        principal = st.number_input("Principal", value=1000.0, key="eln_principal_3")
        strike = st.number_input("Strike", value=100.0, key="eln_strike_3")
        cap = st.number_input("Cap on participation (absolute)", value=200.0, key="eln_cap_3")
        participation = st.number_input("Participation (fraction)", value=1.0, key="eln_part_3")
        S = make_S_grid(S0, pct=0.6)
        payoff_exposure = np.minimum(participation * np.maximum(S - strike, 0.0), cap)
        payoff = principal + payoff_exposure
        fig = plot_payoff(S, payoff, title="ELN — capped participation")
        _style_plot(fig)
        st.plotly_chart(fig, use_container_width=True)

    with tabs[2]:
        st.markdown("Use-case: private banking clients seeking structured equity exposure with documented terms.")


# ----------------------
# Barrier Options (Knock-in / Knock-out)
# ----------------------
def _page_barrier_options(educational: bool) -> None:
    st.header("Barrier Options — Knock-in & Knock-out")
    tabs = st.tabs(["Overview", "Knock-In (Up/Down)", "Knock-Out (Up/Down)", "Path Demo", "Risks"])

    with tabs[0]:
        st.markdown("Barrier options are path-dependent: payoff depends on whether the barrier is hit during the option life.")

    with tabs[1]:
        st.subheader("Knock-In (concept)")
        S0 = st.number_input("S0", value=100.0, key="b_ki_s0_2")
        K = st.number_input("Strike K", value=100.0, key="b_ki_k_2")
        barrier = st.number_input("Barrier level B", value=120.0, key="b_ki_b_2")
        S = make_S_grid(S0, pct=0.6)
        payoff = payoff_barrier_option(S, K=K, barrier=barrier, option_type="call", knock_in=True)
        fig = plot_payoff(S, payoff, title="Knock-In Call — simplified final-check payoff")
        _style_plot(fig)
        st.plotly_chart(fig, use_container_width=True)

    with tabs[3]:
        st.subheader("Path Demo — Barrier hits (illustration only)")
        S0 = st.number_input("S0 for path demo", value=100.0, key="b_path_s0_2")
        barrier = st.number_input("Barrier level for path demo", value=120.0, key="b_path_b_2")
        times, paths = sample_paths(S0=S0, T=1.0, n_steps=80)
        fig = go.Figure()
        labels = ["Uptrend", "Downtrend", "Oscillating"]
        for i in range(paths.shape[0]):
            fig.add_trace(go.Scatter(x=times, y=paths[i, :], mode="lines", name=labels[i]))
            crosses = np.where(paths[i, :] >= barrier)[0]
            if crosses.size > 0:
                first_cross = crosses[0]
                fig.add_trace(go.Scatter(x=[times[first_cross]], y=[paths[i, first_cross]], mode="markers", name=f"{labels[i]} barrier hit"))
        fig.update_layout(title="Sample paths & barrier hits", xaxis_title="Time", yaxis_title="Underlying price", template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
        _download_plotly_fig(fig, filename="barrier_paths.png")

    with tabs[4]:
        st.subheader("Risks")
        st.markdown("""
        - Path-dependence increases hedging complexity.
        - Observation frequency vs. continuous monitoring affects payoff substantially.
        - Barrier levels near spot create large gamma exposures.
        """)


# ----------------------
# Product comparison (enhanced)
# ----------------------
def _page_compare(educational: bool) -> None:
    st.header("Compare Products — Payoff shapes side-by-side")
    S0 = st.number_input("Reference S0", value=100.0, key="cmp_s0_2")
    S = make_S_grid(S0, pct=0.7)

    # sample payoffs including new types
    ppn = payoff_principal_protected_note(S, principal=1000.0, participation=0.6, strike=S0)
    rc = payoff_reverse_convertible(S, nominal=1000.0, coupon=0.08, strike=80.0)
    auton = payoff_autocallable(S, S0=S0, strike=0.9 * S0, coupon=0.06, knock_level=110.0, observation_barrier=110.0)
    eln = 1000.0 + np.minimum(1.0 * np.maximum(S - 100.0, 0.0), 200.0)
    # binary example
    binary = np.where(S >= 105.0, 100.0, 0.0)
    # range-accrual illustrative: fraction-of-range scaled payoff
    range_frac = np.clip((S - 90.0) / 40.0, 0.0, 1.0) * 0.05 * 1000.0

    to_plot = [
        ("PPN", ppn),
        ("Reverse Convertible", rc),
        ("Autocallable (simplified)", auton),
        ("ELN capped", eln),
        ("Binary payoff", binary),
        ("Range-accrual example", range_frac),
    ]

    fig = plot_multiple_payoffs(S, to_plot)
    _style_plot(fig)
    st.plotly_chart(fig, use_container_width=True)
    _download_plotly_fig(fig, filename="comparison_payoffs.png")

    st.markdown("""
    Use this comparison to observe how convexity, caps, binaries and range-accrual style payoffs behave relative to each other.
    """)


# ----------------------
# Path-dependence demo (non-pricing)
# ----------------------
def _page_path_demo(educational: bool) -> None:
    st.header("Path-Dependence Demo (Conceptual)")
    st.markdown("This demo uses deterministic example paths to show how hitting a barrier or an observation level affects payoff outcomes.")

    S0 = st.number_input("S0 for demo", value=100.0, key="pd_s0_2")
    barrier = st.number_input("Barrier level", value=120.0, key="pd_bar_2")
    obs_level = st.number_input("Autocall observation level", value=110.0, key="pd_obs_2")

    times, paths = sample_paths(S0=S0, T=1.0, n_steps=80)

    st.subheader("Multiple scenarios")
    fig = go.Figure()
    labels = ["Uptrend", "Downtrend", "Oscillating"]
    for i in range(paths.shape[0]):
        fig.add_trace(go.Scatter(x=times, y=paths[i, :], name=labels[i], mode="lines"))
        crosses = np.where(paths[i, :] >= barrier)[0]
        if crosses.size > 0:
            first_cross = crosses[0]
            fig.add_trace(go.Scatter(x=[times[first_cross]], y=[paths[i, first_cross]], mode="markers", name=f"{labels[i]} barrier hit"))
    fig.update_layout(title="Scenario paths & barrier hits", template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)
    _download_plotly_fig(fig, filename="path_demo.png")

    if educational:
        st.markdown("Detailed explanation: Observe how different path shapes affect barrier hitting and thus payoff outcomes. This demonstrates path dependence visually without pricing.")


# ----------------------
# Interview talking points
# ----------------------
def _page_interview(educational: bool) -> None:
    st.header("Interview Talking Points — Module 1")
    st.markdown("Below are concise talking points and mathematical notes you can use in interviews or on LinkedIn.")

    st.subheader("Module-level talking points")
    st.markdown("- Built an interactive system to model structured product payoffs and path dependence.\n- Focused on product mechanics, replication intuition, and educational walk-throughs.")

    st.subheader("Mathematical notes (light)")
    st.markdown(
        """
        **Call payoff**: C(S_T) = max(S_T - K, 0).
        Delta (vanilla): dC/dS = N(d1) under Black-Scholes assumptions (analytic result — numerical / calibration in Module 2).

        Replication intuition: A call can be replicated by a dynamic hedging strategy (delta-hedge) or constructed via a continuum of digitals; for structured products, replication typically uses a book of vanilla calls/puts.
        """
    )

    if educational:
        st.markdown("**Common interview prompts:** explain decomposition of PPNs; trade-offs when choosing observation frequency for autocallables; risks of range accruals under autocorrelation.")


# End of module
