"""
PDF report generation utilities for InsightAI Pro.

Uses ReportLab to produce professional, branded PDF reports.
"""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import pandas as pd
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage,
)
from reportlab.platypus.flowables import HRFlowable




def _get_styles() -> dict:
    """Return a dictionary of paragraph styles."""
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontSize=22,
            textColor=colors.HexColor("#1f77b4"),
            alignment=TA_CENTER,
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportSubtitle",
            parent=styles["Normal"],
            fontSize=12,
            textColor=colors.HexColor("#555555"),
            alignment=TA_CENTER,
            spaceAfter=20,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionHeader",
            parent=styles["Heading2"],
            fontSize=14,
            textColor=colors.HexColor("#2c3e50"),
            spaceBefore=14,
            spaceAfter=8,
        )
    )
    return styles


def generate_pdf_report(
    df: pd.DataFrame,
    file_name: Optional[str] = None,
    ai_summary: Optional[str] = None,
    kpis: Optional[dict] = None,
    chart_path: Optional[str] = None,
) -> bytes:
    """
    Generate a professional PDF report.

    Args:
        df: The dataframe.
        file_name: Original dataset file name.
        ai_summary: AI-generated summary text.
        kpis: Dictionary of KPI name to value.
        chart_path: Optional path to a chart image to embed.

    Returns:
        bytes: The PDF content as bytes.
    """
    if df is None:
        return b""

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=0.5 * inch,
        leftMargin=0.5 * inch,
        topMargin=0.5 * inch,
        bottomMargin=0.5 * inch,
    )
    styles = _get_styles()
    elements: List = []

    # Header
    elements.append(Paragraph("InsightAI Pro", styles["ReportTitle"]))
    elements.append(
        Paragraph(
            "AI-Powered Data Analytics Report", styles["ReportSubtitle"]
        )
    )
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#1f77b4")))
    elements.append(Spacer(1, 12))

    # Metadata
    elements.append(Paragraph("Report Information", styles["SectionHeader"]))
    meta_data = [
        ["Report Date", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        ["Dataset", file_name or "Uploaded Dataset"],
        ["Rows", str(df.shape[0])],
        ["Columns", str(df.shape[1])],
    ]
    meta_table = Table(meta_data, colWidths=[2 * inch, 4 * inch])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#ecf0f1")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.black),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
            ]
        )
    )
    elements.append(meta_table)
    elements.append(Spacer(1, 16))

    # KPIs
    if kpis:
        elements.append(Paragraph("Key Performance Indicators", styles["SectionHeader"]))
        kpi_rows = [["Metric", "Value"]] + [
            [str(k), str(v)] for k, v in kpis.items()
        ]
        kpi_table = Table(kpi_rows, colWidths=[3 * inch, 3 * inch])
        kpi_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f77b4")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                    ("FONTSIZE", (0, 0), (-1, -1), 10),
                    ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        elements.append(kpi_table)
        elements.append(Spacer(1, 16))

    # Chart
    if chart_path and Path(chart_path).exists():
        elements.append(Paragraph("Visual Summary", styles["SectionHeader"]))
        try:
            elements.append(RLImage(chart_path, width=6 * inch, height=3.5 * inch))
            elements.append(Spacer(1, 12))
        except Exception as exc:
            st.warning(f"Could not embed chart: {exc}")

    # AI Summary
    if ai_summary:
        elements.append(Paragraph("AI Executive Summary", styles["SectionHeader"]))
        # Strip markdown-style markers for PDF readability
        cleaned = ai_summary.replace("**", "").replace("##", "").replace("#", "")
        for line in cleaned.split("\n"):
            if line.strip():
                elements.append(Paragraph(line.strip(), styles["Normal"]))
        elements.append(Spacer(1, 12))

    # Dataset preview
    elements.append(Paragraph("Dataset Preview (first 10 rows)", styles["SectionHeader"]))
    try:
        preview = df.head(10)
        data = [preview.columns.tolist()] + preview.astype(str).values.tolist()
        preview_table = Table(data, repeatRows=1)
        preview_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#34495e")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                    ("FONTSIZE", (0, 0), (-1, -1), 7),
                    ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        elements.append(preview_table)
    except Exception as exc:
        elements.append(Paragraph(f"Could not render preview: {exc}", styles["Normal"]))

    # Footer
    elements.append(Spacer(1, 20))
    elements.append(HRFlowable(width="100%", thickness=0.5, color=colors.grey))
    elements.append(
        Paragraph(
            f"Generated by InsightAI Pro on {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            styles["Normal"],
        )
    )

    try:
        doc.build(elements)
        return buffer.getvalue()
    except Exception as exc:
        st.error(f"Failed to generate PDF: {exc}")
        return b""
