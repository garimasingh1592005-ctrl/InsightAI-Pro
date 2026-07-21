"""
Data loading utilities for InsightAI Pro.

Handles CSV and Excel file ingestion with robust validation.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Optional, Tuple, Union

import pandas as pd
import streamlit as st


SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


def load_uploaded_file(uploaded_file) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Load an uploaded file into a pandas DataFrame.

    Args:
        uploaded_file: A Streamlit UploadedFile object.

    Returns:
        Tuple[Optional[DataFrame], Optional[str]]: The dataframe and file name,
            or (None, None) on failure.
    """
    if uploaded_file is None:
        return None, None

    file_name = uploaded_file.name
    extension = Path(file_name).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        st.error(f"Unsupported file type: {extension}. Please upload CSV or Excel.")
        return None, None

    try:
        if extension == ".csv":
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        return _validate_dataframe(df, file_name)
    except pd.errors.EmptyDataError:
        st.error("The uploaded file is empty.")
        return None, None
    except pd.errors.ParserError as exc:
        st.error(f"Failed to parse the file: {exc}")
        return None, None
    except Exception as exc:
        st.error(f"An error occurred while reading the file: {exc}")
        return None, None


def load_sample_dataset(name: str) -> Optional[pd.DataFrame]:
    """
    Load a bundled sample dataset by name.

    Args:
        name: The dataset file name (e.g., 'sales.csv').

    Returns:
        Optional[DataFrame]: The loaded dataframe, or None on failure.
    """
    from utils.config import PATHS

    path = PATHS.sample_data / name
    if not path.exists():
        st.error(f"Sample dataset not found: {name}")
        return None
    try:
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
        else:
            df = pd.read_excel(path)
        return _validate_dataframe(df, name)[0]
    except Exception as exc:
        st.error(f"Failed to load sample dataset: {exc}")
        return None


def _validate_dataframe(
    df: pd.DataFrame, file_name: str
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Validate the dataframe is non-empty and return it.

    Args:
        df: The dataframe to validate.
        file_name: The original file name.

    Returns:
        Tuple[Optional[DataFrame], Optional[str]]
    """
    if df is None or df.empty:
        st.error("The loaded dataset is empty.")
        return None, None
    return df, file_name


def get_dataset_overview(df: pd.DataFrame) -> dict:
    """
    Generate a summary overview of a dataframe.

    Args:
        df: The dataframe to profile.

    Returns:
        dict: Overview metrics.
    """
    if df is None:
        return {}
    try:
        return {
            "rows": df.shape[0],
            "columns": df.shape[1],
            "memory_mb": round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2),
            "missing_values": int(df.isnull().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "numeric_columns": int(df.select_dtypes(include="number").shape[1]),
            "categorical_columns": int(df.select_dtypes(include="object").shape[1]),
            "datetime_columns": int(df.select_dtypes(include="datetime").shape[1]),
        }
    except Exception:
        return {}


def get_column_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate a per-column profile summary.

    Args:
        df: The dataframe to profile.

    Returns:
        DataFrame: Column profile dataframe.
    """
    if df is None:
        return pd.DataFrame()
    profiles = []
    for column in df.columns:
        series = df[column]
        profiles.append(
            {
                "Column": column,
                "Dtype": str(series.dtype),
                "Non-Null": int(series.notnull().sum()),
                "Missing": int(series.isnull().sum()),
                "Missing %": round(series.isnull().mean() * 100, 2),
                "Unique": int(series.nunique()),
                "Sample": str(series.dropna().iloc[0]) if series.notnull().any() else "",
            }
        )
    return pd.DataFrame(profiles)


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """
    Convert a dataframe to CSV bytes for download.

    Args:
        df: The dataframe to convert.

    Returns:
        bytes: The CSV content as bytes.
    """
    try:
        return df.to_csv(index=False).encode("utf-8")
    except Exception as exc:
        st.error(f"Failed to export CSV: {exc}")
        return b""


def dataframe_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Data") -> bytes:
    """
    Convert a dataframe to Excel bytes for download.

    Args:
        df: The dataframe to convert.
        sheet_name: The Excel sheet name.

    Returns:
        bytes: The Excel content as bytes.
    """
    try:
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name=sheet_name, index=False)
        return buffer.getvalue()
    except Exception as exc:
        st.error(f"Failed to export Excel: {exc}")
        return b""
