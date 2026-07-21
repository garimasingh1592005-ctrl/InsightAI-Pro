"""Unit tests for the ml module."""

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.ml import detect_problem_type, prepare_features, train_and_evaluate


@pytest.fixture
def regression_df() -> pd.DataFrame:
    """Return a simple regression dataset."""
    return pd.DataFrame(
        {
            "x1": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "x2": [2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
            "y": [3, 6, 9, 12, 15, 18, 21, 24, 27, 30],
        }
    )


@pytest.fixture
def classification_df() -> pd.DataFrame:
    """Return a simple classification dataset."""
    return pd.DataFrame(
        {
            "feature1": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "feature2": [5, 4, 3, 2, 1, 5, 4, 3, 2, 1],
            "label": ["A", "A", "A", "A", "A", "B", "B", "B", "B", "B"],
        }
    )


def test_detect_problem_type_regression(regression_df: pd.DataFrame) -> None:
    """Test regression detection."""
    result = detect_problem_type(regression_df["y"])
    assert result == "regression"


def test_detect_problem_type_classification(classification_df: pd.DataFrame) -> None:
    """Test classification detection."""
    result = detect_problem_type(classification_df["label"])
    assert result == "classification"


def test_prepare_features(regression_df: pd.DataFrame) -> None:
    """Test feature preparation."""
    X, y = prepare_features(regression_df, "y")
    assert "y" not in X.columns
    assert len(y) == len(regression_df)


def test_train_and_evaluate_regression(regression_df: pd.DataFrame) -> None:
    """Test training on regression data."""
    results, problem_type = train_and_evaluate(regression_df, "y")
    assert problem_type == "regression"
    assert len(results) > 0


def test_train_and_evaluate_classification(classification_df: pd.DataFrame) -> None:
    """Test training on classification data."""
    results, problem_type = train_and_evaluate(classification_df, "label")
    assert problem_type == "classification"
    assert len(results) > 0
