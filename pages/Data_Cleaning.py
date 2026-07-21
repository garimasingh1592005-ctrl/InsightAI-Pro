"""
Data Cleaning page for InsightAI Pro.

Provides interactive data preprocessing tools.
"""

from __future__ import annotations

import streamlit as st
import pandas as pd

from utils.preprocessing import (
    remove_duplicates,
    fill_missing,
    drop_columns,
    rename_columns,
    convert_dtypes,
    normalize_data,
    standardize_data,
    one_hot_encode,
    label_encode,
)
from utils.data_loader import dataframe_to_csv_bytes, dataframe_to_excel_bytes
from utils.helpers import show_success, show_error
from utils.session import set_session_value


def render_cleaning_actions(df: pd.DataFrame) -> pd.DataFrame:
    """Render cleaning action controls."""
    st.markdown("### 🧹 Cleaning Actions")
    result = df.copy()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Remove Duplicate Rows"):
            result = remove_duplicates(result)
            show_success("Duplicates removed.")
            set_session_value("df_cleaned", result)

    with col2:
        missing_count = int(result.isnull().sum().sum())
        st.metric("Total Missing Values", missing_count)

    return result


def render_missing_value_handler(df: pd.DataFrame) -> pd.DataFrame:
    """Render missing value handling UI."""
    st.markdown("### 🩹 Handle Missing Values")
    result = df.copy()

    strategy = st.selectbox(
        "Strategy",
        ["mean", "median", "mode", "custom", "ffill", "bfill"],
    )
    custom_value = None
    if strategy == "custom":
        custom_value = st.text_input("Custom fill value", "")

    columns = st.multiselect(
        "Columns (leave empty for all)", df.columns.tolist()
    )

    if st.button("Apply Filling"):
        result = fill_missing(
            result,
            strategy=strategy,
            columns=columns if columns else None,
            custom_value=custom_value,
        )
        set_session_value("df_cleaned", result)
        show_success(f"Applied {strategy} fill.")
    return result


def render_column_operations(df: pd.DataFrame) -> pd.DataFrame:
    """Render column drop and rename UI."""
    st.markdown("### 🗑️ Column Operations")
    result = df.copy()

    st.markdown("**Drop Columns**")
    drop_cols = st.multiselect("Select columns to drop", df.columns.tolist(), key="drop_cols")
    if st.button("Drop Selected Columns"):
        result = drop_columns(result, drop_cols)
        set_session_value("df_cleaned", result)
        show_success("Columns dropped.")

    st.markdown("**Rename Columns**")
    col_to_rename = st.selectbox("Column to rename", df.columns.tolist())
    new_name = st.text_input("New name", "")
    if st.button("Rename Column") and new_name:
        result = rename_columns(result, {col_to_rename: new_name})
        set_session_value("df_cleaned", result)
        show_success(f"Renamed {col_to_rename} to {new_name}.")
    return result


def render_dtype_conversion(df: pd.DataFrame) -> pd.DataFrame:
    """Render dtype conversion UI."""
    st.markdown("### 🔁 Convert Data Types")
    result = df.copy()
    col = st.selectbox("Column", df.columns.tolist(), key="dtype_col")
    target_type = st.selectbox("Target type", ["int", "float", "str", "datetime"])
    if st.button("Convert"):
        result = convert_dtypes(result, col, target_type)
        set_session_value("df_cleaned", result)
        show_success(f"Converted {col} to {target_type}.")
    return result


def render_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """Render encoding UI."""
    st.markdown("### 🏷️ Encoding")
    result = df.copy()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if not cat_cols:
        st.info("No categorical columns to encode.")
        return result

    encode_cols = st.multiselect("Select categorical columns", cat_cols)
    method = st.radio("Method", ["One-Hot Encoding", "Label Encoding"])
    if st.button("Apply Encoding") and encode_cols:
        if method == "One-Hot Encoding":
            result = one_hot_encode(result, encode_cols)
        else:
            result = label_encode(result, encode_cols)
        set_session_value("df_cleaned", result)
        show_success(f"Applied {method}.")
    return result


def render_scaling(df: pd.DataFrame) -> pd.DataFrame:
    """Render scaling UI."""
    st.markdown("### ⚖️ Scaling")
    result = df.copy()
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if not numeric_cols:
        st.info("No numeric columns to scale.")
        return result

    scale_cols = st.multiselect("Select columns", numeric_cols)
    method = st.radio("Method", ["Normalize (Min-Max)", "Standardize (Z-score)"])
    if st.button("Apply Scaling") and scale_cols:
        if method.startswith("Normalize"):
            result = normalize_data(result, scale_cols)
        else:
            result = standardize_data(result, scale_cols)
        set_session_value("df_cleaned", result)
        show_success(f"Applied {method}.")
    return result


def render_download(df: pd.DataFrame) -> None:
    """Render download buttons for cleaned data."""
    st.markdown("### 📥 Download Cleaned Data")
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "Download CSV",
            data=dataframe_to_csv_bytes(df),
            file_name="cleaned_dataset.csv",
            mime="text/csv",
        )
    with col2:
        st.download_button(
            "Download Excel",
            data=dataframe_to_excel_bytes(df),
            file_name="cleaned_dataset.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


def main() -> None:
    """Main entry point for the Data Cleaning page."""
    st.title("🧹 Data Cleaning")

    df = st.session_state.get("df")
    if df is None:
        st.warning("Please upload a dataset first from the Dashboard.")
        return

    df = render_cleaning_actions(df)
    df = render_missing_value_handler(df)
    df = render_column_operations(df)
    df = render_dtype_conversion(df)
    df = render_encoding(df)
    df = render_scaling(df)

    st.markdown("---")
    st.markdown("### 📋 Current Cleaned Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)
    render_download(df)


if __name__ == "__main__":
    main()
