"""
Configuration module for InsightAI Pro.

Loads environment variables and exposes application-wide configuration.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv

# ---------------------------------------------------
# Project Paths
# ---------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env file
load_dotenv(PROJECT_ROOT / ".env")

# ---------------------------------------------------
# App Configuration
# ---------------------------------------------------

APP_CONFIG: Dict[str, Any] = {
    "title": "InsightAI Pro",
    "tagline": "AI-Powered Data Analytics Platform",
    "version": "1.0.0",
    "author": "InsightAI Team",
}

DEFAULT_GEMINI_MODEL = "models/gemini-flash-latest"

# ---------------------------------------------------
# Environment Loader
# ---------------------------------------------------

def load_environment() -> None:
    """
    Reload environment variables.
    """
    load_dotenv(PROJECT_ROOT / ".env", override=True)

# ---------------------------------------------------
# API Key
# ---------------------------------------------------

def get_gemini_api_key() -> str:
    """
    Returns the Gemini API key.

    Priority:
    1. Session State
    2. .env file (GOOGLE_API_KEY)
    """

    try:
        import streamlit as st

        session_key = st.session_state.get("gemini_api_key", "")
    except Exception:
        session_key = ""

    env_key = os.getenv("GOOGLE_API_KEY", "")

    return session_key or env_key

# ---------------------------------------------------
# Gemini Model
# ---------------------------------------------------

def get_gemini_model() -> str:
    """
    Returns Gemini model.
    """

    try:
        import streamlit as st

        return st.session_state.get(
            "gemini_model",
            DEFAULT_GEMINI_MODEL
        )

    except Exception:
        return DEFAULT_GEMINI_MODEL