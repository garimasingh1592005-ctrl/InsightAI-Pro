"""
Visualizations page for InsightAI Pro.

Auto-detects suitable charts and renders interactive Plotly figures.
"""

from __future__ import annotations

from typing import Optional

import streamlit as st

from utils.visualization import (
    get_numeric_columns,
    get_categorical_columns,
    suggest_chart_types,
    render_histogram,
    render_scatter,
    render_line,
    render_area,
    render_pie,
    render_bar,
    render_horizontal_bar,
    render_box,
    render_violin,
    render_heatmap,
    render_correlation_matrix,
    render_distribution,
    render_time_series,
    render_treemap,
    render_sunburst,
    download_plotly_figure,
)


def render_chart_selector(df) -> None:
    """Render chart type selection and display."""
    st.markdown("## 📊 Interactive Visualizations")

    suggestions = suggest_chart_types(df)
    chart_type = st.selectbox(
        "Select chart type",
        suggestions or ["Histogram"],
    )

    numeric_cols = get_numeric_columns(df)
    categorical_cols = get_categorical_columns(df)
    all_cols = df.columns.tolist()

    fig = None

    if chart_type == "Histogram":
        col = st.selectbox("Numeric column", numeric_cols)
        bins = st.slider("Bins", 5, 100, 30)
        fig = render_histogram(df, col, bins)

    elif chart_type == "Scatter Plot":
        x = st.selectbox("X axis", numeric_cols)
        y = st.selectbox("Y axis", numeric_cols, index=1 if len(numeric_cols) > 1 else 0)
        color = st.selectbox("Color (optional)", [None] + categorical_cols)
        fig = render_scatter(df, x, y, color)

    elif chart_type == "Line Chart":
        x = st.selectbox("X axis", all_cols)
        y = st.selectbox("Y axis", numeric_cols)
        fig = render_line(df, x, y)

    elif chart_type == "Area Chart":
        x = st.selectbox("X axis", all_cols)
        y = st.selectbox("Y axis", numeric_cols)
        fig = render_area(df, x, y)

    elif chart_type == "Pie Chart":
        names = st.selectbox("Names", categorical_cols)
        values = st.selectbox("Values", numeric_cols)
        fig = render_pie(df, names, values)

    elif chart_type == "Bar Chart":
        x = st.selectbox("X axis", categorical_cols)
        y = st.selectbox("Y axis", numeric_cols)
        fig = render_bar(df, x, y)

    elif chart_type == "Horizontal Bar Chart":
        x = st.selectbox("Categories", categorical_cols)
        y = st.selectbox("Values", numeric_cols)
        fig = render_horizontal_bar(df, x, y)

    elif chart_type == "Box Plot":
        x = st.selectbox("Group by (optional)", [None] + categorical_cols)
        y = st.selectbox("Numeric column", numeric_cols)
        fig = render_box(df, x, y)

    elif chart_type == "Violin Plot":
        x = st.selectbox("Group by (optional)", [None] + categorical_cols)
        y = st.selectbox("Numeric column", numeric_cols)
        fig = render_violin(df, x, y)

    elif chart_type == "Heatmap":
        fig = render_heatmap(df)

    elif chart_type == "Correlation Matrix":
        fig = render_correlation_matrix(df)

    elif chart_type == "Distribution Plot":
        col = st.selectbox("Numeric column", numeric_cols)
        fig = render_distribution(df, col)

    elif chart_type == "Time Series Plot":
        date_cols = [c for c in all_cols if "date" in c.lower() or "time" in c.lower()]
        x = st.selectbox("Date column", date_cols or all_cols)
        y = st.selectbox("Value column", numeric_cols)
        fig = render_time_series(df, x, y)

    elif chart_type == "Treemap":
        path_cols = st.multiselect("Hierarchy (2+ columns)", categorical_cols)
        values = st.selectbox("Values", numeric_cols)
        if len(path_cols) >= 2:
            fig = render_treemap(df, path_cols, values)

    elif chart_type == "Sunburst Chart":
        path_cols = st.multiselect("Hierarchy (2+ columns)", categorical_cols)
        values = st.selectbox("Values", numeric_cols)
        if len(path_cols) >= 2:
            fig = render_sunburst(df, path_cols, values)

    if fig is not None:
        st.plotly_chart(fig, use_container_width=True)
        download_plotly_figure(fig, filename=f"{chart_type.lower().replace(' ', '_')}.html")


def main() -> None:
    """Main entry point for the Visualizations page."""
    st.title("📈 Visualizations")
    df = st.session_state.get("df_cleaned") or st.session_state.get("df")
    if df is None:
        st.warning("Please upload a dataset first from the Dashboard.")
        return
    render_chart_selector(df)


if __name__ == "__main__":
    main()
