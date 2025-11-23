"""Streamlit entrypoint for Structured Products Platform.
Provides a sidebar navigation for all 7 modules.
Module 1 is loaded inline; other modules have placeholders for future work.
"""
import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from typing import Callable
import streamlit as st
from src.modules import module1_structured_products as module1
from src.modules import module2_pricing_engine as module2

# App configuration
st.set_page_config(page_title="Structured Products & Fixed Income Platform",
layout="wide",
initial_sidebar_state="expanded")


MODULES = {
"Structured Products Fundamentals": module1.render,
"Derivatives Pricing Engine": module2.render,
"Fixed Income Analytics (Coming Soon)": lambda: st.info("Module 3 coming soon."),
"Advanced Structuring Lab (Coming Soon)": lambda: st.info("Module 4 coming soon."),
"Risk Management Dashboard (Coming Soon)": lambda: st.info("Module 5 coming soon."),
"Market Data & Calibration (Coming Soon)": lambda: st.info("Module 6 coming soon."),
"Quant Interview Prep (Coming Soon)": lambda: st.info("Module 7 coming soon."),
}


# Sidebar navigation
st.sidebar.title("Navigation")
selection = st.sidebar.radio("Select module", list(MODULES.keys()))


# Render selected module
MODULES[selection]()


# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("Built for learning & MFE portfolio — modular, documented, educational.")