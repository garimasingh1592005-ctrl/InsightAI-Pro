"""
Visualization utilities for InsightAI Pro.

Auto-detects suitable charts and renders interactive Plotly figures.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def get_numeric_columns(df: pd.DataFrame) -> List[str]:
    """Return numeric column names."""
    if df is None:
        return []
    return df.select_dtypes(include="number").columns.tolist()


def get_categorical_columns(df: pd.DataFrame) -> List[str]:
    """Return categorical column names."""
    if df is None:
        return []
    return df.select_dtypes(include=["object", "category"]).columns.tolist()


def get_datetime_columns(df: pd.DataFrame) -> List[str]:
    """Return datetime column names."""
    if df is None:
        return []
    return df.select_dtypes(include="datetime").columns.tolist()


def suggest_chart_types(df: pd.DataFrame) -> List[str]:
    """
    Suggest chart types based on the dataframe's structure.

    Args:
        df: The dataframe to analyze.

    Returns:
        List[str]: Suggested chart type names.
    """
    if df is None:
        return []
    numeric = get_numeric_columns(df)
    categorical = get_categorical_columns(df)
    datetime_cols = get_datetime_columns(df)

    suggestions = []
    if numeric:
        suggestions.extend(["Histogram", "Box Plot", "Violin Plot", "Distribution Plot"])
    if len(numeric) >= 2:
        suggestions.extend(["Scatter Plot", "Correlation Matrix", "Heatmap"])
    if categorical and numeric:
        suggestions.extend(["Bar Chart", "Horizontal Bar Chart", "Pie Chart"])
    if datetime_cols and numeric:
        suggestions.extend(["Line Chart", "Area Chart", "Time Series Plot"])
    if len(categorical) >= 2:
        suggestions.extend(["Treemap", "Sunburst Chart"])
    return list(dict.fromkeys(suggestions))  # Preserve order, remove duplicates


def render_histogram(df: pd.DataFrame, column: str, bins: int = 30) -> go.Figure:
    """Render a histogram for a numeric column."""
    fig = px.histogram(df, x=column, nbins=bins, title=f"Histogram of {column}")
    fig.update_layout(template="plotly_dark")
    return fig


def render_scatter(df: pd.DataFrame, x: str, y: str, color: Optional[str] = None) -> go.Figure:
    """Render a scatter plot."""
    fig = px.scatter(df, x=x, y=y, color=color, title=f"{y} vs {x}")
    fig.update_layout(template="plotly_dark")
    return fig


def render_line(df: pd.DataFrame, x: str, y: str, color: Optional[str] = None) -> go.Figure:
    """Render a line chart."""
    fig = px.line(df, x=x, y=y, color=color, title=f"{y} over {x}")
    fig.update_layout(template="plotly_dark")
    return fig


def render_area(df: pd.DataFrame, x: str, y: str, color: Optional[str] = None) -> go.Figure:
    """Render an area chart."""
    fig = px.area(df, x=x, y=y, color=color, title=f"{y} over {x}")
    fig.update_layout(template="plotly_dark")
    return fig


def render_pie(df: pd.DataFrame, names: str, values: str) -> go.Figure:
    """Render a pie chart."""
    fig = px.pie(df, names=names, values=values, title=f"{values} by {names}")
    fig.update_layout(template="plotly_dark")
    return fig


def render_bar(df: pd.DataFrame, x: str, y: str, color: Optional[str] = None) -> go.Figure:
    """Render a bar chart."""
    fig = px.bar(df, x=x, y=y, color=color, title=f"{y} by {x}")
    fig.update_layout(template="plotly_dark")
    return fig


def render_horizontal_bar(df: pd.DataFrame, x: str, y: str) -> go.Figure:
    """Render a horizontal bar chart."""
    fig = px.bar(df, x=x, y=y, orientation="h", title=f"{y} by {x}")
    fig.update_layout(template="plotly_dark")
    return fig


def render_box(df: pd.DataFrame, x: Optional[str], y: str) -> go.Figure:
    """Render a box plot."""
    fig = px.box(df, x=x, y=y, title=f"Box Plot of {y}")
    fig.update_layout(template="plotly_dark")
    return fig


def render_violin(df: pd.DataFrame, x: Optional[str], y: str) -> go.Figure:
    """Render a violin plot."""
    fig = px.violin(df, x=x, y=y, box=True, title=f"Violin Plot of {y}")
    fig.update_layout(template="plotly_dark")
    return fig


def render_heatmap(df: pd.DataFrame) -> go.Figure:
    """Render a heatmap of the dataframe values (numeric only)."""
    numeric_df = df.select_dtypes(include="number")
    fig = go.Figure(
        data=go.Heatmap(
            z=numeric_df.values,
            x=numeric_df.columns,
            y=numeric_df.index,
            colorscale="Viridis",
        )
    )
    fig.update_layout(title="Heatmap", template="plotly_dark")
    return fig


def render_correlation_matrix(df: pd.DataFrame) -> go.Figure:
    """Render a correlation matrix heatmap."""
    numeric_df = df.select_dtypes(include="number")
    corr = numeric_df.corr()
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            colorscale="RdBu",
            zmid=0,
        )
    )
    fig.update_layout(title="Correlation Matrix", template="plotly_dark")
    return fig


def render_distribution(df: pd.DataFrame, column: str) -> go.Figure:
    """Render a distribution plot (histogram + KDE approximation)."""
    fig = px.histogram(df, x=column, histnorm="probability density", marginal="box",
                       title=f"Distribution of {column}")
    fig.update_layout(template="plotly_dark")
    return fig


def render_time_series(df: pd.DataFrame, date_col: str, value_col: str) -> go.Figure:
    """Render a time series plot."""
    df_sorted = df.sort_values(by=date_col)
    fig = px.line(df_sorted, x=date_col, y=value_col, title=f"{value_col} over Time")
    fig.update_layout(template="plotly_dark")
    return fig


def render_treemap(df: pd.DataFrame, path: List[str], values: str) -> go.Figure:
    """Render a treemap chart."""
    fig = px.treemap(df, path=path, values=values, title=f"Treemap of {values}")
    fig.update_layout(template="plotly_dark")
    return fig


def render_sunburst(df: pd.DataFrame, path: List[str], values: str) -> go.Figure:
    """Render a sunburst chart."""
    fig = px.sunburst(df, path=path, values=values, title=f"Sunburst of {values}")
    fig.update_layout(template="plotly_dark")
    return fig


def download_plotly_figure(fig: go.Figure, filename: str = "chart.html") -> None:
    """
    Provide a download button for a Plotly figure as HTML.

    Args:
        fig: The Plotly figure.
        filename: The output file name.
    """
    try:
        html = fig.to_html(include_plotlyjs="cdn")
        st.download_button(
            label="📥 Download Chart (HTML)",
            data=html.encode("utf-8"),
            file_name=filename,
            mime="text/html",
        )
    except Exception as exc:
        st.error(f"Failed to export chart: {exc}")
