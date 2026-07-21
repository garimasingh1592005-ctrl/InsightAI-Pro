"""Unit tests for the data_loader module."""

import os
import sys
from pathlib import Path

import pandas as pd
import pytest

# Ensure project root is importable.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import (
    get_dataset_overview,
    get_column_profiles,
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Return a small sample dataframe."""
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "name": ["Alice", "Bob", "Carol", None],
            "value": [10.5, 20.1, None, 40.0],
        }
    )


def test_get_dataset_overview(sample_df: pd.DataFrame) -> None:
    """Test dataset overview generation."""
    overview = get_dataset_overview(sample_df)
    assert overview["rows"] == 4
    assert overview["columns"] == 3
    assert overview["missing_values"] == 2


def test_get_column_profiles(sample_df: pd.DataFrame) -> None:
    """Test column profile generation."""
    profiles = get_column_profiles(sample_df)
    assert len(profiles) == 3
    assert "Column" in profiles.columns


def test_dataframe_to_csv_bytes(sample_df: pd.DataFrame) -> None:
    """Test CSV export."""
    csv_bytes = dataframe_to_csv_bytes(sample_df)
    assert isinstance(csv_bytes, bytes)
    assert len(csv_bytes) > 0


def test_dataframe_to_excel_bytes(sample_df: pd.DataFrame) -> None:
    """Test Excel export."""
    excel_bytes = dataframe_to_excel_bytes(sample_df)
    assert isinstance(excel_bytes, bytes)
    assert len(excel_bytes) > 0
