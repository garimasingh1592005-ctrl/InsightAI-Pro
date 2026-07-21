"""
General helper utilities for InsightAI Pro.

Includes footer, about section, formatting, and common UI helpers.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

import streamlit as st

from utils.config import APP_CONFIG


def render_footer() -> None:
    """Render the application footer."""
    year = datetime.now().year
    st.markdown("---")
    st.markdown(
        f"""
        <div class="footer">
            <p>© {year} {APP_CONFIG['title']} · v{APP_CONFIG['version']}</p>
            <p class="footer-sub">Built with Streamlit, Gemini, and Scikit-Learn</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_about_section() -> None:
    """Render the About section on the landing page."""
    st.markdown("## ℹ️ About")
    st.markdown(
        f"""
        **{APP_CONFIG['title']}** is a comprehensive data analytics platform built
        for analysts, researchers, and decision-makers. Upload your dataset, and the
        platform handles exploratory analysis, visualization, machine learning, and
        AI-generated business recommendations — all in one place.

        - **Version:** {APP_CONFIG['version']}
        - **Tech Stack:** Python 3.12, Streamlit, Pandas, Scikit-Learn, Google Gemini
        - **License:** MIT
        """
    )


def format_number(value: Any, decimals: int = 2) -> str:
    """
    Format a numeric value with thousands separators.

    Args:
        value: The value to format.
        decimals: Number of decimal places.

    Returns:
        str: The formatted number string.
    """
    try:
        return f"{float(value):,.{decimals}f}"
    except (ValueError, TypeError):
        return str(value)


def safe_divide(numerator: float, denominator: float) -> Optional[float]:
    """
    Safely divide two numbers, returning None on zero denominator.

    Args:
        numerator: The numerator.
        denominator: The denominator.

    Returns:
        Optional[float]: The result or None.
    """
    if denominator == 0:
        return None
    return numerator / denominator


def truncate_text(text: str, max_length: int = 100) -> str:
    """
    Truncate text to a maximum length, appending an ellipsis.

    Args:
        text: The text to truncate.
        max_length: Maximum number of characters.

    Returns:
        str: The truncated text.
    """
    if len(text) <= max_length:
        return text
    return text[: max_length - 3] + "..."


def get_timestamp() -> str:
    """
    Return a human-readable timestamp.

    Returns:
        str: The current timestamp.
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def show_success(message: str) -> None:
    """Display a success toast message."""
    st.toast("✅ " + message, icon="✅")


def show_error(message: str) -> None:
    """Display an error message."""
    st.error("❌ " + message)


def show_warning(message: str) -> None:
    """Display a warning message."""
    st.warning("⚠️ " + message)


def show_info(message: str) -> None:
    """Display an info message."""
    st.info("ℹ️ " + message)


def metric_card(title: str, value: str, delta: Optional[str] = None) -> None:
    """
    Render a metric card.

    Args:
        title: The metric title.
        value: The metric value.
        delta: Optional delta string.
    """
    st.markdown(
        f"""
        <div class="metric-card glass">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
            {f'<div class="metric-delta">{delta}</div>' if delta else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )


def calculate_data_quality_score(df) -> float:
    """
    Calculate a data quality score (0-100) based on completeness and uniqueness.

    Args:
        df: A pandas DataFrame.

    Returns:
        float: Quality score between 0 and 100.
    """
    if df is None or df.empty:
        return 0.0
    try:
        total_cells = df.size
        missing_cells = df.isnull().sum().sum()
        completeness = (1 - missing_cells / total_cells) * 100 if total_cells else 0
        duplicate_penalty = min((df.duplicated().sum() / max(len(df), 1)) * 100, 20)
        score = max(0.0, completeness - duplicate_penalty)
        return round(score, 2)
    except Exception:
        return 0.0


def list_to_markdown(items: List[str], ordered: bool = False) -> str:
    """
    Convert a list of strings to a markdown list.

    Args:
        items: The list of strings.
        ordered: Whether to use an ordered list.

    Returns:
        str: The markdown list.
    """
    if not items:
        return ""
    prefix = "1." if ordered else "-"
    return "\n".join(f"{prefix} {item}" for item in items)
