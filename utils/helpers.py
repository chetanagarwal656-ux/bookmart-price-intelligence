"""
Utility helpers: data loading, formatting, caching.
"""

import pandas as pd
import streamlit as st
from pathlib import Path


DATA_DIR = Path(__file__).parent.parent / "data"


@st.cache_data
def load_products() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "products.csv")


@st.cache_data
def load_inventory() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "inventory.csv")


@st.cache_data
def load_sales() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "sales_history.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df


def format_currency(val) -> str:
    try:
        return f"£{float(val):,.2f}"
    except (TypeError, ValueError):
        return "N/A"


def priority_badge(priority: str) -> str:
    badges = {
        "HIGH": "🔴 HIGH",
        "MEDIUM": "🟡 MEDIUM",
        "LOW": "🟢 LOW",
    }
    return badges.get(priority, priority)


def status_badge(status: str) -> str:
    badges = {
        "OUT_OF_STOCK": "🔴 OUT OF STOCK",
        "CRITICAL": "🟠 CRITICAL",
        "LOW": "🟡 LOW",
        "HEALTHY": "🟢 HEALTHY",
        "OVERSTOCKED": "🔵 OVERSTOCKED",
    }
    return badges.get(status, status)
