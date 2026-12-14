"""
Machine Learning page for InsightAI Pro.

Auto-detects problem type, trains multiple models, evaluates, and compares.
"""

from __future__ import annotations

import streamlit as st
import pandas as pd

from utils.ml import (
    detect_problem_type,
    train_and_evaluate,
    results_to_dataframe,
    predict_with_model,
)
from utils.ai import generate_ml_recommendations
from utils.visualization import render_correlation_matrix
from utils.session import set_session_value


def main() -> None:
    """Main entry point for the Machine Learning page."""
    st.title("🧠 Machine Learning")

    df = st.session_state.get("df_cleaned")
    if df is None:
        df = st.session_state.get("df")
    if df is None:
        st.warning("Please upload a dataset first from the Dashboard.")
        return

    st.markdown("### Select Target Variable")
    target = st.selectbox("Target column", df.columns.tolist())

    if target:
        detected_type = detect_problem_type(df[target])
        st.info(f"Detected problem type: **{detected_type.upper()}**")

    if st.button("🚀 Train Models", type="primary"):
        with st.spinner("Training models..."):
            results, problem_type = train_and_evaluate(df, target)
        if results:
            set_session_value("ml_results", results)
            set_session_value("ml_problem_type", problem_type)
            st.success(f"Trained {len(results)} models for {problem_type}.")

    results = st.session_state.get("ml_results")
    problem_type = st.session_state.get("ml_problem_type", "regression")

    if results:
        st.markdown("## 📊 Model Comparison")
        comparison_df = results_to_dataframe(results, problem_type)
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)

        st.markdown("## 🔍 Detailed Results per Model")
        for result in results:
            with st.expander(f"{result.name}"):
                metrics = {k: v for k, v in result.metrics.items() if k != "confusion_matrix"}
                for k, v in metrics.items():
                    st.metric(k, f"{v:.4f}" if isinstance(v, float) else str(v))
                if result.feature_importance is not None:
                    st.markdown("**Feature Importance**")
                    st.bar_chart(result.feature_importance)

        # AI recommendations
        st.markdown("## 🤖 AI Recommendations")
        if st.button("Generate AI Recommendations"):
            with st.spinner("Gemini is analyzing model performance..."):
                summary = comparison_df.to_string()
                recommendations = generate_ml_recommendations(df, target, problem_type, summary)
            if recommendations:
                st.markdown(recommendations)

        # Prediction interface
        st.markdown("## 🎯 Make Predictions")
        best_model_name = st.selectbox(
            "Select model", [r.name for r in results]
        )
        best_result = next(r for r in results if r.name == best_model_name)
        st.markdown("Enter feature values:")
        input_data = {}
        for col in df.columns:
            if col == target:
                continue
            sample_val = df[col].iloc[0]
            input_data[col] = st.text_input(f"{col}", str(sample_val))
        if st.button("Predict"):
            try:
                input_df = pd.DataFrame([input_data])
                from utils.ml import prepare_features
                X_input, _ = prepare_features(df, target)
                for col in input_df.columns:
                    if col not in X_input.columns:
                        continue
                    if pd.api.types.is_numeric_dtype(df[col]):
                        # text box returns a string, so convert back to a number
                        input_df[col] = pd.to_numeric(input_df[col], errors="raise")
                    else:
                        # encode against the full dataset's categories, not one row
                        categories = sorted(df[col].astype(str).unique())
                        input_df[col] = pd.Categorical(
                            input_df[col].astype(str), categories=categories
                        ).codes
                pred = predict_with_model(best_result.model, input_df[X_input.columns])
                st.success(f"Prediction: {pred[0]}")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")


if __name__ == "__main__":
    main()