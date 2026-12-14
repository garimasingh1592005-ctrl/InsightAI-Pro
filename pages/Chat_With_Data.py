"""
Chat With Data page for InsightAI Pro.

Provides a conversational interface to ask natural-language questions.
"""

from __future__ import annotations

import streamlit as st

from utils.ai import chat_with_data
from utils.session import append_to_chat_history, clear_chat_history, get_session_value
from utils.helpers import show_error


def render_chat_history() -> None:
    """Render the existing chat history."""
    history = st.session_state.get("chat_history", [])
    for message in history:
        role = message["role"]
        content = message["content"]
        if role == "user":
            with st.chat_message("user"):
                st.markdown(content)
        else:
            with st.chat_message("assistant"):
                st.markdown(content)


def main() -> None:
    """Main entry point for the Chat With Data page."""
    st.title("💬 Chat With Data")

    df = st.session_state.get("df_cleaned")
    if df is None:
        df = st.session_state.get("df")
    file_name = st.session_state.get("file_name")

    if df is None:
        st.warning("Please upload a dataset first from the Dashboard.")
        return

    st.markdown("Ask natural-language questions about your dataset.")

    # Quick suggestions
    st.markdown("**Quick questions:**")
    suggestions = [
        "Summarize this dataset.",
        "Explain missing values.",
        "Which column has the highest correlation with others?",
        "Show unusual trends.",
        "Suggest KPIs for this data.",
    ]
    cols = st.columns(len(suggestions))
    for i, suggestion in enumerate(suggestions):
        if cols[i].button(suggestion, key=f"sugg_{i}"):
            append_to_chat_history("user", suggestion)
            with st.spinner("Thinking..."):
                response = chat_with_data(
                    df, suggestion, st.session_state.get("chat_history"), file_name
                )
            if response:
                append_to_chat_history("assistant", response)
            else:
                show_error("Failed to get a response.")
            st.rerun()

    # Clear chat
    if st.button("🗑️ Clear Chat"):
        clear_chat_history()
        st.rerun()

    # Chat history
    render_chat_history()

    # Input
    user_input = st.chat_input("Ask a question about your data...")
    if user_input:
        append_to_chat_history("user", user_input)
        with st.spinner("Gemini is thinking..."):
            response = chat_with_data(
                df, user_input, st.session_state.get("chat_history"), file_name
            )
        if response:
            append_to_chat_history("assistant", response)
        else:
            show_error("Failed to get a response.")
        st.rerun()


if __name__ == "__main__":
    main()