"""Streamlit UI for Module 2: Derivatives Pricing Engine (with Model Validation tab)
"""
from __future__ import annotations
from typing import Optional, Dict, Callable, Sequence
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import time
import math

# pricing models
from src.models.bsm import bs_price, bs_vega
from src.models.binomial import crr_price
from src.models.monte_carlo import mc_price_gbm, mc_convergence, mc_price_barrier
from src.models.heston import heston_mc_price

# greeks: try to import the named helper; if missing, provide a small fallback implementation
try:
    from src.utils.greeks import finite_diff_greeks, barrier_greeks_numeric
except Exception:
    def finite_diff_greeks(pricer: Callable[..., Dict],
                           S: float, K: float, r: float, sigma: float, T: float,
                           q: float = 0.0, option_type: str = "call",
                           bump: float = 1e-3) -> Dict[str, float]:
        base = pricer(S=S, K=K, r=r, sigma=sigma, T=T, q=q, option_type=option_type)['price']
        eps = bump * max(1.0, S)
        up = pricer(S=S + eps, K=K, r=r, sigma=sigma, T=T, q=q, option_type=option_type)['price']
        dn = pricer(S=S - eps, K=K, r=r, sigma=sigma, T=T, q=q, option_type=option_type)['price']
        delta = (up - dn) / (2 * eps)
        gamma = (up - 2 * base + dn) / (eps**2)
        eps_sigma = bump * max(1.0, sigma)
        up_v = pricer(S=S, K=K, r=r, sigma=sigma + eps_sigma, T=T, q=q, option_type=option_type)['price']
        dn_v = pricer(S=S, K=K, r=r, sigma=sigma - eps_sigma, T=T, q=q, option_type=option_type)['price']
        vega = (up_v - dn_v) / (2 * eps_sigma)
        eps_T = max(1e-6, bump * T)
        up_t = pricer(S=S, K=K, r=r, sigma=sigma, T=T + eps_T, q=q, option_type=option_type)['price']
        dn_t = pricer(S=S, K=K, r=r, sigma=sigma, T=max(1e-8, T - eps_T), q=q, option_type=option_type)['price']
        theta = (up_t - dn_t) / (2 * eps_T)
        eps_r = bump * max(1.0, abs(r) + 1e-3)
        up_r = pricer(S=S, K=K, r=r + eps_r, sigma=sigma, T=T, q=q, option_type=option_type)['price']
        dn_r = pricer(S=S, K=K, r=r - eps_r, sigma=sigma, T=T, q=q, option_type=option_type)['price']
        rho = (up_r - dn_r) / (2 * eps_r)
        return {"price": base, "delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}

    def barrier_greeks_numeric(pricer_func: Callable, **kwargs) -> Dict[str, float]:
        S = kwargs.get("S", kwargs.get("s", 100.0))
        bump = 1e-3 * max(1.0, S)
        base = pricer_func(**kwargs)['price']
        kw_up = dict(kwargs); kw_dn = dict(kwargs)
        kw_up['S'] = S + bump; kw_dn['S'] = S - bump
        up = pricer_func(**kw_up)['price']; dn = pricer_func(**kw_dn)['price']
        delta = (up - dn) / (2 * bump)
        gamma = (up - 2 * base + dn) / (bump**2)
        return {"price": base, "delta": delta, "gamma": gamma}

# small timing helper (fallback in case src.utils.timers not present)
try:
    from src.utils.timers import timeit
except Exception:
    def timeit(func, *args, **kwargs):
        t0 = time.time()
        res = func(*args, **kwargs)
        t1 = time.time()
        return res, (t1 - t0)

# optional QuantLib for reference pricing
try:
    import QuantLib as ql  # type: ignore
    HAS_QUANTLIB = True
except Exception:
    HAS_QUANTLIB = False

# Utility metrics
def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))

def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))

# -------------------------
# Render UI
# -------------------------
def render() -> None:
    st.title("Module 2 — Derivatives Pricing Engine")
    st.markdown("Compare pricing methods, estimate Greeks, and validate model accuracy.")

    # Use tabs: Pricing & Validation
    main_tabs = st.tabs(["Price & Greeks", "Model Validation"])

    # --------------------------
    # TAB 0: Price & Greeks (existing UI, unchanged in functionality)
    # --------------------------
    with main_tabs[0]:
        _render_pricing_tab()

    # --------------------------
    # TAB 1: Model Validation
    # --------------------------
    with main_tabs[1]:
        _render_validation_tab()


# --------------------------
# Pricing tab logic (extracted)
# --------------------------
def _render_pricing_tab() -> None:
    # Sidebar inputs are still used (we'll fetch from global sidebar state or re-declare to allow local runs)
    # For clarity, declare a compact sidebar here
    with st.sidebar:
        st.header("Inputs")
        S0 = st.number_input("Spot S0", value=100.0, format="%.4f")
        K = st.number_input("Strike K", value=100.0, format="%.4f")
        r = st.number_input("r (annual)", value=0.03, format="%.4f")
        sigma = st.number_input("sigma (annual)", value=0.2, format="%.4f")
        T = st.number_input("T (years)", value=1.0, format="%.4f")
        q = st.number_input("dividend yield q", value=0.0, format="%.4f")

        st.markdown("---")
        st.subheader("MC settings")
        mc_paths = st.number_input("MC paths", value=10000, step=1000)
        mc_steps = st.number_input("MC steps", value=1, min_value=1)
        seed = st.number_input("seed (0 -> random)", value=0)

        st.markdown("---")
        st.subheader("Binomial")
        bin_steps = st.number_input("Binomial steps", value=200, min_value=1)

        st.markdown("---")
        st.subheader("Heston (optional)")
        use_heston = st.checkbox("Use Heston", value=False)
        if use_heston:
            v0 = st.number_input("v0", value=0.04, format="%.4f")
            kappa = st.number_input("kappa", value=1.5, format="%.4f")
            theta = st.number_input("theta", value=0.04, format="%.4f")
            xi = st.number_input("xi", value=0.3, format="%.4f")
            rho = st.number_input("rho", value=-0.7, format="%.4f")
            h_paths = st.number_input("Heston paths", value=20000, step=1000)
            h_steps = st.number_input("Heston steps", value=100, step=10)
        else:
            v0 = kappa = theta = xi = rho = None
            h_paths = h_steps = None

        st.markdown("---")
        option_type = st.selectbox("Option type", ["call", "put"])

    # Retrieve sidebar values for local use
    S0 = st.session_state.get("Spot S0", S0)
    K = st.session_state.get("Strike K", K)
    r = st.session_state.get("r (annual)", r)
    sigma = st.session_state.get("sigma (annual)", sigma)
    T = st.session_state.get("T (years)", T)
    q = st.session_state.get("dividend yield q", q)
    mc_paths = st.session_state.get("MC paths", mc_paths)
    mc_steps = st.session_state.get("MC steps", mc_steps)
    seed = st.session_state.get("seed (0 -> random)", seed)
    bin_steps = st.session_state.get("Binomial steps", bin_steps)
    option_type = st.session_state.get("Option type", option_type)

    # Minimal guard: show controls note
    st.info("Use the sidebar to configure inputs for pricing. Click 'Price / Compare' to run models.")

    # Buttons and results
    if st.button("Price / Compare"):
        seed_val = None if int(seed) == 0 else int(seed)
        (bs_p, bs_t) = timeit(bs_price, S0, K, r, sigma, T, q, option_type)
        (bin_p, bin_t) = timeit(crr_price, S0, K, r, sigma, T, int(bin_steps), q, option_type, False)
        (mc_res, mc_t) = timeit(mc_price_gbm, S0, K, r, sigma, T, q, option_type,
                                 int(mc_paths), int(mc_steps), seed_val, True, True)
        mc_p = mc_res.get('price')

        if use_heston:
            (h_res, h_t) = timeit(heston_mc_price, S0, K, r, T, v0, kappa, theta, xi, rho, option_type,
                                  int(h_paths), int(h_steps), seed_val)
            h_p = h_res.get('price')
        else:
            h_p = None; h_t = None

        rows = [
            {'Model': 'Black-Scholes', 'Price': bs_p, 'Time_s': bs_t},
            {'Model': 'Binomial CRR', 'Price': bin_p, 'Time_s': bin_t},
            {'Model': 'Monte Carlo GBM', 'Price': mc_p, 'Time_s': mc_t},
        ]
        if h_p is not None:
            rows.append({'Model': 'Heston MC', 'Price': h_p, 'Time_s': h_t})
        df = pd.DataFrame(rows).set_index('Model')
        st.subheader("Model prices")
        st.table(df)

        # MC diagnostics
        st.subheader('Monte Carlo diagnostics')
        st.write(f"MC price: {mc_p:.6f}   |   MC SE: {mc_res.get('se'):.6f}")
        samples = mc_res.get('samples')
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=samples, nbinsx=50, name="discounted payoffs"))
        fig.update_layout(title='Histogram of discounted payoffs', template='plotly_white')
        st.plotly_chart(fig, use_container_width=True)

        # Convergence quick check
        seq = np.unique(np.round(np.geomspace(100, int(mc_paths), num=8)).astype(int))
        conv = mc_convergence(pricer=None, S=S0, K=K, r=r, sigma=sigma, T=T, q=q, option_type=option_type,
                              n_steps=int(mc_steps), n_path_sequence=seq)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=conv['n'], y=conv['prices'], mode='lines+markers', name='MC'))
        fig2.add_trace(go.Scatter(x=conv['n'], y=[bs_p]*len(conv['n']), mode='lines', name='BS analytic'))
        fig2.update_layout(title='MC convergence', xaxis_title='n paths', yaxis_title='Price', template='plotly_white')
        st.plotly_chart(fig2, use_container_width=True)

        # Greeks (numerical) using finite_diff_greeks
        st.subheader('Greeks (finite-difference)')
        def pricer_wrapper(**kw):
            return {'price': bs_price(kw.get('S', S0), kw.get('K', K), kw.get('r', r),
                                     kw.get('sigma', sigma), kw.get('T', T), kw.get('q', q),
                                     kw.get('option_type', option_type))}
        with st.spinner('Computing Greeks...'):
            greeks = finite_diff_greeks(pricer=pricer_wrapper, S=S0, K=K, r=r, sigma=sigma, T=T, q=q,
                                        option_type=option_type, bump=1e-3)
        st.json(greeks)

        # Compare analytic vs numeric for BSM where analytic exists
        if option_type in ('call', 'put'):
            try:
                from scipy.stats import norm
                sqrtT = math.sqrt(T) if T > 0 else 1e-8
                d1 = (math.log(S0 / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrtT)
                if option_type == 'call':
                    bs_delta_analytic = norm.cdf(d1)
                else:
                    bs_delta_analytic = norm.cdf(d1) - 1.0
                st.markdown(f"**Analytic BSM delta:** {float(bs_delta_analytic):.6f}")
                st.markdown(f"**Numerical delta (finite-diff):** {float(greeks['delta']):.6f}")
                st.markdown(f"**Delta difference (num - analytic):** {float(greeks['delta']) - float(bs_delta_analytic):.6e}")
            except Exception:
                pass

# --------------------------
# Validation tab logic
# --------------------------
def _render_validation_tab() -> None:
    st.header("Model Validation — Tests, Accuracy & Benchmarks")
    st.markdown("This tab runs quick validation tests comparing models to analytic results where available, measures errors, and benchmarks speed.")

    # Minimal input set for validation
    colA, colB = st.columns(2)
    with colA:
        S0_v = st.number_input("Validation Spot S0", value=100.0, key="val_S0")
        K_v = st.number_input("Validation Strike K", value=100.0, key="val_K")
        r_v = st.number_input("Validation r", value=0.03, key="val_r")
        sigma_v = st.number_input("Validation sigma", value=0.2, key="val_sigma")
    with colB:
        T_v = st.number_input("Validation T", value=1.0, key="val_T")
        q_v = st.number_input("Validation q", value=0.0, key="val_q")
        option_v = st.selectbox("Option type (validation)", ["call", "put"], key="val_option")

    st.markdown("---")
    st.subheader("1) European option accuracy: closed-form vs models")
    n_mc = st.number_input("MC paths for validation", value=20000, step=1000, key="val_mc_paths")
    bin_steps = st.number_input("Binomial steps (validation)", value=500, step=50, key="val_bin_steps")

    if st.button("Run validation tests"):
        # Analytical BSM
        bsm_price = bs_price(S0_v, K_v, r_v, sigma_v, T_v, q_v, option_v)

        # Binomial (CRR) valuation (use many steps for accuracy)
        (bin_p, bin_t) = timeit(crr_price, S0_v, K_v, r_v, sigma_v, T_v, int(bin_steps), q_v, option_v, False)

        # Monte Carlo baseline
        (mc_res, mc_t) = timeit(mc_price_gbm, S0_v, K_v, r_v, sigma_v, T_v, q_v, option_v, int(n_mc), 1, 42, True, True)
        mc_price = mc_res['price']

        # Heston (optional quick check) - skip if not configured
        heston_price = None
        if False:
            try:
                (h_res, h_t) = timeit(heston_mc_price, S0_v, K_v, r_v, T_v, 0.04, 1.5, 0.04, 0.3, -0.7, option_v, 20000, 100, 42)
                heston_price = h_res['price']
            except Exception:
                heston_price = None

        # Build comparison table
        rows = [
            {'Model': 'Black-Scholes (analytic)', 'Price': bsm_price, 'Time_s': 0.0},
            {'Model': f'Binomial CRR ({bin_steps} steps)', 'Price': bin_p, 'Time_s': bin_t},
            {'Model': f'Monte Carlo GBM ({n_mc} paths)', 'Price': mc_price, 'Time_s': mc_t},
        ]
        if heston_price is not None:
            rows.append({'Model': 'Heston MC', 'Price': heston_price, 'Time_s': h_t})

        df_cmp = pd.DataFrame(rows).set_index('Model')
        st.table(df_cmp)

        # Error metrics
        est = np.array([row['Price'] for row in rows])
        names = [row['Model'] for row in rows]
        analytic = np.full_like(est, fill_value=float(bsm_price))
        errors_rmse = rmse(est, analytic)
        errors_mae = mae(est, analytic)
        st.subheader("Aggregate error metrics (vs BSM analytic)")
        st.markdown(f"- RMSE (all models vs analytic): {errors_rmse:.6f}")
        st.markdown(f"- MAE  (all models vs analytic): {errors_mae:.6f}")

        # Model-specific errors table
        err_rows = []
        for name, row in zip(names, rows):
            err = float(abs(row['Price'] - bsm_price))
            err_rows.append({'Model': name, 'AbsError_vs_BSM': err})
        st.table(pd.DataFrame(err_rows).set_index('Model'))

        # Convergence plots: binomial vs analytic for increasing steps and MC increasing paths
        st.subheader("Convergence diagnostics")
        # Binomial convergence
        bin_seq = np.unique(np.round(np.linspace(10, int(bin_steps), num=12)).astype(int))
        bin_prices = []
        for s in bin_seq:
            p, _ = timeit(crr_price, S0_v, K_v, r_v, sigma_v, T_v, int(s), q_v, option_v, False)
            bin_prices.append(float(p))
        fig_b = go.Figure()
        fig_b.add_trace(go.Scatter(x=bin_seq, y=bin_prices, mode='lines+markers', name='Binomial'))
        fig_b.add_trace(go.Scatter(x=bin_seq, y=[bsm_price]*len(bin_seq), mode='lines', name='BSM analytic'))
        fig_b.update_layout(title='Binomial convergence (steps)', xaxis_title='steps', yaxis_title='price', template='plotly_white')
        st.plotly_chart(fig_b, use_container_width=True)

        # MC convergence
        mc_seq = np.unique(np.round(np.geomspace(100, int(n_mc), num=8)).astype(int))
        mc_prices = []
        for n in mc_seq:
            rres = mc_price_gbm(S0_v, K_v, r_v, sigma_v, T_v, q_v, option_v, n_paths=int(n), n_steps=1, seed=42)
            mc_prices.append(float(rres['price']))
        fig_m = go.Figure()
        fig_m.add_trace(go.Scatter(x=mc_seq, y=mc_prices, mode='lines+markers', name='MC'))
        fig_m.add_trace(go.Scatter(x=mc_seq, y=[bsm_price]*len(mc_seq), mode='lines', name='BSM analytic'))
        fig_m.update_layout(title='MC convergence (paths)', xaxis_title='n paths', yaxis_title='price', template='plotly_white')
        st.plotly_chart(fig_m, use_container_width=True)

        # Speed benchmarks - time a few representative workloads
        st.subheader("Speed benchmarks")
        bench = []
        # BS (analytic quick)
        _, t_bs = timeit(bs_price, S0_v, K_v, r_v, sigma_v, T_v, q_v, option_v)
        bench.append({'Model': 'BSM analytic', 'Time_s': t_bs})
        # Binomial moderate
        _, t_bin = timeit(crr_price, S0_v, K_v, r_v, sigma_v, T_v, int(200), q_v, option_v, False)
        bench.append({'Model': 'Binomial CRR (200)', 'Time_s': t_bin})
        # MC 10k
        _, t_mc = timeit(mc_price_gbm, S0_v, K_v, r_v, sigma_v, T_v, q_v, option_v, int(10000), 1, 42)
        bench.append({'Model': 'MC GBM (10k)', 'Time_s': t_mc})
        st.table(pd.DataFrame(bench).set_index('Model'))

        # Put-Call parity check (European)
        st.subheader("Put-Call Parity (European)")
        C = bs_price(S0_v, K_v, r_v, sigma_v, T_v, q_v, "call")
        P = bs_price(S0_v, K_v, r_v, sigma_v, T_v, q_v, "put")
        parity_left = C - P
        parity_right = S0_v * math.exp(-q_v * T_v) - K_v * math.exp(-r_v * T_v)
        st.markdown(f"C - P = {parity_left:.6f}")
        st.markdown(f"S*e^(-qT) - K*e^(-rT) = {parity_right:.6f}")
        st.markdown(f"Parity difference (left - right): {parity_left - parity_right:.6e}")

        # Greeks validation: finite difference vs analytic where analytic exists (BSM)
        st.subheader("Greeks validation (finite-diff vs analytic where available)")
        # numeric Greeks using finite_diff_greeks on the analytic pricer -> should match analytic values
        def analytic_pricer(**kw):
            return {'price': bs_price(kw.get('S', S0_v), kw.get('K', K_v), kw.get('r', r_v),
                                      kw.get('sigma', sigma_v), kw.get('T', T_v), kw.get('q', q_v),
                                      kw.get('option_type', option_v))}
        numeric = finite_diff_greeks(pricer=analytic_pricer, S=S0_v, K=K_v, r=r_v, sigma=sigma_v, T=T_v, q=q_v,
                                     option_type=option_v, bump=1e-4)
        # analytic greeks where available (BSM)
        analytic_vals = {}
        try:
            from scipy.stats import norm
            sqrtT = math.sqrt(T_v) if T_v>0 else 1e-8
            d1 = (math.log(S0_v/K_v) + (r_v - q_v + 0.5*sigma_v**2)*T_v) / (sigma_v*sqrtT)
            d2 = d1 - sigma_v*sqrtT
            if option_v == "call":
                delta_analytic = norm.cdf(d1)
            else:
                delta_analytic = norm.cdf(d1) - 1.0
            gamma_analytic = norm.pdf(d1) / (S0_v * sigma_v * sqrtT)
            vega_analytic = S0_v * np.sqrt(T_v) * norm.pdf(d1)
            # theta and rho analytic omitted for brevity (could be added)
            analytic_vals = {"delta": float(delta_analytic), "gamma": float(gamma_analytic), "vega": float(vega_analytic)}
        except Exception:
            analytic_vals = {}

        st.markdown("Numeric Greeks (finite-diff) computed:")
        st.json(numeric)
        if analytic_vals:
            st.markdown("Analytic BSM Greeks (where available):")
            st.json(analytic_vals)
            # differences
            diffs = {k: float(numeric.get(k, np.nan) - analytic_vals.get(k, np.nan)) for k in analytic_vals.keys()}
            st.markdown("Differences (numeric - analytic):")
            st.json(diffs)

        # American put vs QuantLib (if available)
        # st.subheader("American put (Binomial) vs QuantLib (if installed)")
        
        if option_v == "put":
            bin_steps_list = [50, 200, 500]
            bin_results = []
            for s in bin_steps_list:
                p, _ = timeit(crr_price, S0_v, K_v, r_v, sigma_v, T_v, int(s), q_v, "put", True)
                bin_results.append({'steps': s, 'price': float(p)})
            st.table(pd.DataFrame(bin_results).set_index('steps'))

            if HAS_QUANTLIB:
                try:
                    # quick QuantLib American put via BinomialVanillaEngine CRR
                    calendar = ql.NullCalendar()
                    day_count = ql.Actual365Fixed()
                    payoff = ql.PlainVanillaPayoff(ql.Option.Put, K_v)
                    exercise = ql.AmericanExercise(ql.Date.todaysDate(), ql.Date.todaysDate()+int(T_v*365))
                    spot_handle = ql.QuoteHandle(ql.SimpleQuote(S0_v))
                    flat_ts = ql.YieldTermStructureHandle(ql.FlatForward(0, calendar, r_v, day_count))
                    div_ts = ql.YieldTermStructureHandle(ql.FlatForward(0, calendar, q_v, day_count))
                    vol_ts = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(0, calendar, sigma_v, day_count))
                    bsm_process = ql.BlackScholesMertonProcess(spot_handle, div_ts, flat_ts, vol_ts)
                    engines = {}
                    for s in bin_steps_list:
                        engine = ql.BinomialVanillaEngine(ql.CRR, bsm_process, int(s))
                        option = ql.VanillaOption(payoff, exercise)
                        option.setPricingEngine(engine)
                        qprice = option.NPV()
                        st.markdown(f"QuantLib CRR (steps={s}) price: {qprice:.6f}")
                except Exception as e:
                    st.warning(f"QuantLib engine attempt failed: {e}")
            else:
                st.info("QuantLib not installed — skipping QuantLib American put comparison.")

    # end Run validation tests
