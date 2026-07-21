"""
Session state management for InsightAI Pro.

Provides initialization and reset helpers for Streamlit session state.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import streamlit as st


DEFAULT_STATE: Dict[str, Any] = {
    "df": None,
    "df_cleaned": None,
    "file_name": None,
    "gemini_api_key": "",
    "gemini_model": "gemini-1.5-flash",
    "theme": "dark",
    "chat_history": [],
    "ml_results": None,
    "ml_model_comparison": None,
    "ai_insights": None,
    "data_quality_score": None,
    "cleaning_log": [],
}


def initialize_session_state() -> None:
    """Initialize the Streamlit session state with defaults."""
    for key, default_value in DEFAULT_STATE.items():
        if key not in st.session_state:
            st.session_state[key] = default_value


def reset_session_state() -> None:
    """Reset the session state back to defaults (used by Settings page)."""
    for key, default_value in DEFAULT_STATE.items():
        st.session_state[key] = default_value


def get_session_value(key: str, default: Any = None) -> Any:
    """
    Retrieve a value from session state.

    Args:
        key: The session state key.
        default: Default value if the key is missing.

    Returns:
        Any: The stored or default value.
    """
    return st.session_state.get(key, default)


def set_session_value(key: str, value: Any) -> None:
    """
    Set a value in session state.

    Args:
        key: The session state key.
        value: The value to store.
    """
    st.session_state[key] = value


def append_to_chat_history(role: str, content: str) -> None:
    """
    Append a message to the chat history.

    Args:
        role: The speaker role ('user' or 'assistant').
        content: The message content.
    """
    history = st.session_state.get("chat_history", [])
    history.append({"role": role, "content": content})
    st.session_state["chat_history"] = history


def clear_chat_history() -> None:
    """Clear all chat history entries."""
    st.session_state["chat_history"] = []
