"""
Google Gemini AI integration for InsightAI Pro.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st
from google import genai

from utils.config import get_gemini_api_key


# -------------------------------------------------
# Gemini Client
# -------------------------------------------------
def _get_gemini_client():
    api_key = get_gemini_api_key()

    if not api_key:
        st.error("Gemini API Key not configured.")
        return None

    try:
        client = genai.Client(api_key=api_key)
        return client

    except Exception as e:
        st.error(f"Failed to initialize Gemini: {e}")
        return None


# -------------------------------------------------
# AI Insights
# -------------------------------------------------
def generate_insights(
    df: pd.DataFrame,
    file_name: Optional[str] = None,
) -> Optional[str]:

    client = _get_gemini_client()

    if client is None:
        return None

    prompt = f"""
You are an expert Business Data Analyst.

Dataset Name:
{file_name}

Dataset Shape:
{df.shape}

Columns:
{list(df.columns)}

First 20 Rows:

{df.head(20).to_string(index=False)}

Summary Statistics:

{df.describe(include='all').to_string()}

Generate:

1. Executive Summary
2. Key Insights
3. Trends
4. Anomalies
5. Recommendations
6. Business Opportunities
"""

    try:

        response = client.models.generate_content(
            model="models/gemini-flash-latest",
            contents=prompt
        )

        return response.text

    except Exception as e:
        st.error(f"Gemini Insight Error:\n{e}")
        return None


# -------------------------------------------------
# Chat With Data
# -------------------------------------------------
def chat_with_data(
    df: pd.DataFrame,
    question: str,
    history: Optional[List[Dict[str, str]]] = None,
    file_name: Optional[str] = None,
) -> Optional[str]:

    client = _get_gemini_client()

    if client is None:
        return None

    conversation = ""

    if history:
        for msg in history:
            conversation += f"{msg['role']}: {msg['content']}\n"

    prompt = f"""
You are an expert Data Analyst.

Dataset Name:
{file_name}

Dataset Shape:
{df.shape}

Columns:
{list(df.columns)}

First 20 Rows:

{df.head(20).to_string(index=False)}

Summary Statistics:

{df.describe(include='all').to_string()}

Conversation History:

{conversation}

User Question:

{question}

Answer clearly using only the dataset information.
"""

    try:

        response = client.models.generate_content(
            model="models/gemini-flash-latest",
            contents=prompt
        )

        return response.text

    except Exception as e:
        st.error(f"Gemini Chat Error:\n{e}")
        return None


# -------------------------------------------------
# ML Recommendations
# -------------------------------------------------
def generate_ml_recommendations(
    df: pd.DataFrame,
    target: str,
    problem_type: str,
    results_summary: str,
) -> Optional[str]:

    client = _get_gemini_client()

    if client is None:
        return None

    prompt = f"""
You are an expert Machine Learning Consultant.

Dataset Summary:

{df.describe(include='all').to_string()}

Target Column:
{target}

Problem Type:
{problem_type}

Model Results:

{results_summary}

Provide:

1. Performance Explanation
2. Business Meaning
3. Limitations
4. Improvements
"""

    try:

        response = client.models.generate_content(
            model="models/gemini-flash-latest",
            contents=prompt
        )

        return response.text

    except Exception as e:
        st.error(f"Gemini ML Recommendation Error:\n{e}")
        return None


# -------------------------------------------------
# Dataset Summary
# -------------------------------------------------
def summarize_dataset(df: pd.DataFrame) -> Optional[str]:

    if df is None:
        return None

    overview = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_columns": df.select_dtypes(include="number").columns.tolist(),
        "categorical_columns": df.select_dtypes(include="object").columns.tolist(),
    }

    return json.dumps(overview, indent=4)