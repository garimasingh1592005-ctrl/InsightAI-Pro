"""
Report Generator page for InsightAI Pro.

Generates professional PDF reports with KPIs, charts, and AI summaries.
"""

from __future__ import annotations

import tempfile

import matplotlib.pyplot as plt
import streamlit as st

from utils.report import generate_pdf_report
from utils.helpers import show_error, show_success


def render_kpi_collection(df) -> dict:
    """Collect KPIs from the user."""
    st.markdown("### 📊 Select KPIs for Report")
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if not numeric_cols:
        return {}
    selected = st.multiselect("Select numeric columns", numeric_cols)
    kpis = {}
    for col in selected:
        agg = st.selectbox(f"Aggregation for {col}", ["sum", "mean", "min", "max"], key=f"agg_{col}")
        try:
            value = df[col].agg(agg)
            kpis[f"{col} ({agg})"] = round(float(value), 2)
        except Exception:
            kpis[f"{col} ({agg})"] = "N/A"
    return kpis


def generate_chart_image(df) -> str:
    """Generate a chart image and return its path."""
    try:
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        if len(numeric_cols) >= 2:
            fig, ax = plt.subplots(figsize=(8, 4))
            df[numeric_cols[:2]].plot.scatter(
                x=numeric_cols[0], y=numeric_cols[1], ax=ax, color="#1f77b4"
            )
            ax.set_title("Scatter Plot")
            tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            fig.savefig(tmp.name, dpi=100, bbox_inches="tight")
            plt.close(fig)
            return tmp.name
    except Exception:
        pass
    return ""


def main() -> None:
    """Main entry point for the Report Generator page."""
    st.title("📄 Report Generator")

    df = st.session_state.get("df_cleaned")
    if df is None:
        df = st.session_state.get("df")
    file_name = st.session_state.get("file_name")
    ai_summary = st.session_state.get("ai_insights")
    if df is None:
        st.warning("Please upload a dataset first from the Dashboard.")
        return

    st.markdown("Generate a professional PDF report with KPIs, charts, and AI summary.")

    kpis = render_kpi_collection(df)

    if st.button("🖨️ Generate PDF Report", type="primary"):
        with st.spinner("Generating report..."):
            chart_path = generate_chart_image(df)
            pdf_bytes = generate_pdf_report(
                df=df,
                file_name=file_name,
                ai_summary=ai_summary,
                kpis=kpis,
                chart_path=chart_path,
            )
        if pdf_bytes:
            st.session_state["report_pdf"] = pdf_bytes
            show_success("Report generated successfully.")
        else:
            st.session_state.pop("report_pdf", None)
            show_error("Failed to generate report.")

    if st.session_state.get("report_pdf"):
        st.download_button(
            label="📥 Download PDF Report",
            data=st.session_state["report_pdf"],
            file_name="InsightAI_Pro_Report.pdf",
            mime="application/pdf",
        )


main()