"""
Settings page for InsightAI Pro.

Allows configuration of Gemini API key, theme, and session reset.
"""

from __future__ import annotations

import streamlit as st

from utils.config import APP_CONFIG, DEFAULT_GEMINI_MODEL
from utils.session import (
    set_session_value,
    reset_session_state,
    get_session_value,
)
from utils.helpers import show_success


def main() -> None:
    """Main entry point for the Settings page."""
    st.title("⚙️ Settings")

    st.markdown("## 🔑 Gemini API Key")
    current_key = get_session_value("gemini_api_key", "")
    new_key = st.text_input(
        "Enter your Gemini API key",
        value=current_key,
        type="password",
        help="Get your key from [aistudio.google.com](https://aistudio.google.com/)",
    )
    if st.button("Save API Key"):
        set_session_value("gemini_api_key", new_key)
        show_success("API key saved for this session.")

    st.markdown("## 🤖 Gemini Model")
    current_model = get_session_value("gemini_model", DEFAULT_GEMINI_MODEL)
    new_model = st.text_input("Model", value=current_model)
    if st.button("Save Model"):
        set_session_value("gemini_model", new_model)
        show_success("Model updated.")

    st.markdown("## 🎨 Theme")
    theme = st.radio("Theme", ["Dark", "Light"])
    set_session_value("theme", theme.lower())

    st.markdown("## ℹ️ About")
    st.markdown(
        f"""
        - **App:** {APP_CONFIG['title']}
        - **Version:** {APP_CONFIG['version']}
        - **Tagline:** {APP_CONFIG['tagline']}
        """
    )

    st.markdown("## 🔄 Reset Session")
    if st.button("Reset All Session Data"):
        reset_session_state()
        show_success("Session reset. Please reload the app.")


if __name__ == "__main__":
    main()
