"""
Data preprocessing utilities for InsightAI Pro.

Covers cleaning, encoding, scaling, and transformation operations.
"""

from __future__ import annotations

from typing import List, Optional, Union

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, MinMaxScaler


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate rows from a dataframe.

    Args:
        df: The dataframe to deduplicate.

    Returns:
        DataFrame: The deduplicated dataframe.
    """
    if df is None:
        return df
    return df.drop_duplicates().reset_index(drop=True)


def fill_missing(
    df: pd.DataFrame,
    strategy: str = "mean",
    columns: Optional[List[str]] = None,
    custom_value: Optional[Union[str, int, float]] = None,
) -> pd.DataFrame:
    """
    Fill missing values using a specified strategy.

    Args:
        df: The dataframe to process.
        strategy: One of 'mean', 'median', 'mode', 'custom', 'ffill', 'bfill'.
        columns: Optional list of columns to fill. None means all.
        custom_value: Value used when strategy is 'custom'.

    Returns:
        DataFrame: The dataframe with filled values.
    """
    if df is None:
        return df
    target = df if columns is None else df[columns]
    result = df.copy()

    try:
        if strategy == "mean":
            numeric_cols = target.select_dtypes(include="number").columns
            result[numeric_cols] = result[numeric_cols].fillna(
                result[numeric_cols].mean()
            )
        elif strategy == "median":
            numeric_cols = target.select_dtypes(include="number").columns
            result[numeric_cols] = result[numeric_cols].fillna(
                result[numeric_cols].median()
            )
        elif strategy == "mode":
            for col in target.columns:
                mode_value = result[col].mode()
                if not mode_value.empty:
                    result[col] = result[col].fillna(mode_value.iloc[0])
        elif strategy == "custom":
            if custom_value is None:
                raise ValueError("Custom value required for 'custom' strategy.")
            result[target.columns] = result[target.columns].fillna(custom_value)
        elif strategy == "ffill":
            result[target.columns] = result[target.columns].ffill()
        elif strategy == "bfill":
            result[target.columns] = result[target.columns].bfill()
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    except Exception as exc:
        st.error(f"Failed to fill missing values: {exc}")
    return result


def drop_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    Drop specified columns from the dataframe.

    Args:
        df: The dataframe to process.
        columns: List of column names to drop.

    Returns:
        DataFrame: The dataframe with columns dropped.
    """
    if df is None or not columns:
        return df
    return df.drop(columns=columns, errors="ignore")


def rename_columns(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """
    Rename columns using a mapping dictionary.

    Args:
        df: The dataframe to process.
        mapping: Dictionary of {old_name: new_name}.

    Returns:
        DataFrame: The dataframe with renamed columns.
    """
    if df is None or not mapping:
        return df
    return df.rename(columns=mapping)


def convert_dtypes(df: pd.DataFrame, column: str, target_type: str) -> pd.DataFrame:
    """
    Convert a column to a specified dtype.

    Args:
        df: The dataframe to process.
        column: The column to convert.
        target_type: One of 'int', 'float', 'str', 'datetime'.

    Returns:
        DataFrame: The dataframe with converted column.
    """
    if df is None or column not in df.columns:
        return df
    result = df.copy()
    try:
        if target_type == "int":
            result[column] = pd.to_numeric(result[column], errors="coerce").astype("Int64")
        elif target_type == "float":
            result[column] = pd.to_numeric(result[column], errors="coerce").astype(float)
        elif target_type == "str":
            result[column] = result[column].astype(str)
        elif target_type == "datetime":
            result[column] = pd.to_datetime(result[column], errors="coerce")
        else:
            raise ValueError(f"Unsupported target type: {target_type}")
    except Exception as exc:
        st.error(f"Failed to convert column {column}: {exc}")
    return result


def normalize_data(df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Apply MinMax normalization to numeric columns.

    Args:
        df: The dataframe to process.
        columns: Optional list of columns to normalize.

    Returns:
        DataFrame: Normalized dataframe.
    """
    if df is None:
        return df
    result = df.copy()
    numeric_cols = (
        columns if columns else result.select_dtypes(include="number").columns.tolist()
    )
    try:
        scaler = MinMaxScaler()
        result[numeric_cols] = scaler.fit_transform(result[numeric_cols])
    except Exception as exc:
        st.error(f"Normalization failed: {exc}")
    return result


def standardize_data(df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Apply standard scaling (z-score) to numeric columns.

    Args:
        df: The dataframe to process.
        columns: Optional list of columns to standardize.

    Returns:
        DataFrame: Standardized dataframe.
    """
    if df is None:
        return df
    result = df.copy()
    numeric_cols = (
        columns if columns else result.select_dtypes(include="number").columns.tolist()
    )
    try:
        scaler = StandardScaler()
        result[numeric_cols] = scaler.fit_transform(result[numeric_cols])
    except Exception as exc:
        st.error(f"Standardization failed: {exc}")
    return result


def one_hot_encode(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    Apply one-hot encoding to specified categorical columns.

    Args:
        df: The dataframe to process.
        columns: List of categorical columns to encode.

    Returns:
        DataFrame: Encoded dataframe.
    """
    if df is None or not columns:
        return df
    try:
        return pd.get_dummies(df, columns=columns, drop_first=True)
    except Exception as exc:
        st.error(f"One-hot encoding failed: {exc}")
        return df


def label_encode(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    Apply label encoding to specified categorical columns.

    Args:
        df: The dataframe to process.
        columns: List of categorical columns to encode.

    Returns:
        DataFrame: Encoded dataframe.
    """
    if df is None or not columns:
        return df
    result = df.copy()
    try:
        for col in columns:
            le = LabelEncoder()
            result[col] = le.fit_transform(result[col].astype(str))
    except Exception as exc:
        st.error(f"Label encoding failed: {exc}")
    return result


def detect_outliers_iqr(df: pd.DataFrame, column: str) -> pd.Series:
    """
    Detect outliers in a numeric column using the IQR method.

    Args:
        df: The dataframe to process.
        column: The column to analyze.

    Returns:
        pd.Series: Boolean mask of outlier rows.
    """
    if df is None or column not in df.columns:
        return pd.Series(dtype=bool)
    series = df[column]
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    return (series < lower_bound) | (series > upper_bound)


def compute_skewness(df: pd.DataFrame) -> pd.Series:
    """
    Compute skewness for all numeric columns.

    Args:
        df: The dataframe to process.

    Returns:
        pd.Series: Skewness per numeric column.
    """
    if df is None:
        return pd.Series(dtype=float)
    return df.select_dtypes(include="number").skew()


def compute_kurtosis(df: pd.DataFrame) -> pd.Series:
    """
    Compute kurtosis for all numeric columns.

    Args:
        df: The dataframe to process.

    Returns:
        pd.Series: Kurtosis per numeric column.
    """
    if df is None:
        return pd.Series(dtype=float)
    return df.select_dtypes(include="number").kurtosis()
