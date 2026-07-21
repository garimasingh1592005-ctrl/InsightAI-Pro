"""
Prompt templates for Gemini AI calls.

Centralizes all structured prompts for consistency and maintainability.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional

import pandas as pd


def _safe_describe(df: pd.DataFrame, max_rows: int = 1000) -> str:
    """Return a safe textual description of the dataframe."""
    try:
        sample = df.head(max_rows)
        return sample.to_string()
    except Exception:
        return ""


def build_insights_prompt(df: pd.DataFrame, file_name: Optional[str] = None) -> str:
    """
    Build the structured prompt for AI Insights generation.

    Args:
        df: The dataframe to analyze.
        file_name: Optional file name.

    Returns:
        str: The full prompt.
    """
    try:
        describe = df.describe(include="all").to_string()
    except Exception:
        describe = ""
    try:
        overview = {
            "rows": df.shape[0],
            "columns": df.shape[1],
            "missing_values": int(df.isnull().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "numeric_columns": df.select_dtypes(include="number").columns.tolist(),
            "categorical_columns": df.select_dtypes(include="object").columns.tolist(),
        }
        overview_str = json.dumps(overview, indent=2, default=str)
    except Exception:
        overview_str = ""

    sample = _safe_describe(df, max_rows=200)

    return (
        "You are an expert data analyst and business strategist AI assistant.\n\n"
        f"Dataset name: {file_name or 'uploaded_dataset'}\n\n"
        f"Dataset overview:\n{overview_str}\n\n"
        f"Statistical summary:\n{describe}\n\n"
        f"Sample rows (first 200):\n{sample}\n\n"
        "Produce a comprehensive analysis in professional markdown. Include the "
        "following sections:\n\n"
        "1. **Executive Summary**\n"
        "2. **Dataset Overview**\n"
        "3. **Business Insights**\n"
        "4. **Top 10 Findings** (numbered list)\n"
        "5. **Trend Analysis**\n"
        "6. **Risk Analysis**\n"
        "7. **Opportunity Analysis**\n"
        "8. **Anomaly Detection**\n"
        "9. **Recommendations**\n"
        "10. **Strategic Action Plan**\n\n"
        "Use clear headings, bullet points, and tables where appropriate."
    )


def build_chat_prompt(
    df: pd.DataFrame,
    question: str,
    history: Optional[List[Dict[str, str]]] = None,
    file_name: Optional[str] = None,
) -> str:
    """
    Build the prompt for conversational Q&A with the dataset.

    Args:
        df: The dataframe context.
        question: The user's question.
        history: Optional conversation history.
        file_name: Optional file name.

    Returns:
        str: The full prompt.
    """
    try:
        overview = {
            "rows": df.shape[0],
            "columns": df.shape[1],
            "columns_list": df.columns.tolist(),
            "dtypes": df.dtypes.astype(str).to_dict(),
        }
        overview_str = json.dumps(overview, indent=2, default=str)
    except Exception:
        overview_str = ""

    describe = df.describe(include="all").to_string() if df is not None else ""
    sample = _safe_describe(df, max_rows=100)

    history_str = ""
    if history:
        recent = history[-6:]
        history_str = "\n".join(
            f"{m['role'].capitalize()}: {m['content']}" for m in recent
        )

    return (
        "You are an expert data analyst AI assistant embedded in a data analytics "
        "platform. Answer the user's question based on the dataset context.\n\n"
        f"Dataset name: {file_name or 'uploaded_dataset'}\n\n"
        f"Dataset overview:\n{overview_str}\n\n"
        f"Statistical summary:\n{describe}\n\n"
        f"Sample rows:\n{sample}\n\n"
    ) + (f"Conversation history:\n{history_str}\n\n" if history_str else "") + (
        f"User question: {question}\n\n"
        "Provide a clear, accurate, and concise answer in markdown. If the question "
        "cannot be answered from the data, say so."
    )


def build_report_prompt(df: pd.DataFrame, ai_insights: Optional[str] = None) -> str:
    """
    Build a prompt for generating a report-ready AI summary.

    Args:
        df: The dataframe.
        ai_insights: Previously generated insights.

    Returns:
        str: The report prompt.
    """
    overview = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "missing": int(df.isnull().sum().sum()),
    }
    return (
        "Create a professional one-page executive summary for a business report.\n\n"
        f"Dataset overview: {json.dumps(overview)}\n"
        f"Existing AI insights:\n{ai_insights or 'N/A'}\n\n"
        "Return a concise summary suitable for inclusion in a PDF report."
    )
