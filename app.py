"""
InsightAI Pro - Main Application Entry Point
============================================
An AI-powered Data Analytics Platform that transforms raw datasets
into actionable business insights using Machine Learning and Google Gemini.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Project Root
PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import APP_CONFIG, load_environment
from utils.session import initialize_session_state
from utils.helpers import render_footer, render_about_section


def configure_page() -> None:
    """Configure Streamlit page."""

    st.set_page_config(
        page_title=APP_CONFIG["title"],
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def load_custom_styles() -> None:
    """Load CSS."""

    css_file = PROJECT_ROOT / "assets" / "styles.css"

    if css_file.exists():
        with open(css_file, "r", encoding="utf-8") as f:
            st.markdown(
                f"<style>{f.read()}</style>",
                unsafe_allow_html=True,
            )


def render_sidebar() -> None:
    """Sidebar."""

    with st.sidebar:

        st.title("📊 InsightAI Pro")

        st.caption(f"Version {APP_CONFIG['version']}")

        st.divider()

        st.subheader("Project Modules")

        st.write("📂 Dashboard")
        st.write("🤖 AI Insights")
        st.write("💬 Chat With Data")
        st.write("🧠 Machine Learning")
        st.write("🧹 Data Cleaning")
        st.write("📊 Visualizations")
        st.write("📄 Report Generator")
        st.write("⚙️ Settings")

        st.divider()

        api = "🟢 Connected" if st.session_state.get("gemini_api_key") else "🔴 Not Connected"
        data = "🟢 Loaded" if st.session_state.get("df") is not None else "🔴 Not Loaded"

        st.write(f"Gemini API: {api}")
        st.write(f"Dataset: {data}")


def render_homepage() -> None:
    """Landing page."""

    st.title("📊 InsightAI Pro")

    st.subheader("AI-Powered Data Analytics Platform")

    st.write(
        """
Upload datasets, clean data, generate AI insights,
build machine learning models, visualize trends,
and export professional reports — all in one place.
"""
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info("🗂️ Smart Data Loading")
        st.write(
            "Upload CSV or Excel datasets and instantly preview them."
        )

    with col2:
        st.success("🤖 AI Insights")
        st.write(
            "Generate business insights using Google Gemini."
        )

    with col3:
        st.warning("🧠 Machine Learning")
        st.write(
            "Automatically train and compare ML models."
        )

    st.divider()

    col4, col5, col6 = st.columns(3)

    with col4:
        st.info("🧹 Data Cleaning")
        st.write(
            "Handle missing values, duplicates, encoding and scaling."
        )

    with col5:
        st.success("📊 Interactive Visualizations")
        st.write(
            "Create beautiful Plotly charts with one click."
        )

    with col6:
        st.warning("📄 Report Generator")
        st.write(
            "Export AI-generated reports in PDF format."
        )

    st.divider()

    render_about_section()

    render_footer()


def main() -> None:
    """Application entry."""

    load_environment()

    configure_page()

    load_custom_styles()

    initialize_session_state()

    render_sidebar()

    render_homepage()


if __name__ == "__main__":

    try:

        main()

    except Exception as e:

        st.error(f"Application Error: {e}")

        st.exception(e)