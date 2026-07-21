"""Unit tests for the ai module."""

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.ai import summarize_dataset
from utils.prompts import build_insights_prompt, build_chat_prompt, build_report_prompt


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Return a small sample dataframe."""
    return pd.DataFrame(
        {
            "category": ["A", "B", "C", "A"],
            "value": [10.0, 20.0, 30.0, 40.0],
        }
    )


def test_summarize_dataset(sample_df: pd.DataFrame) -> None:
    """Test dataset summarization."""
    summary = summarize_dataset(sample_df)
    assert summary is not None
    assert "rows" in summary


def test_build_insights_prompt(sample_df: pd.DataFrame) -> None:
    """Test insights prompt construction."""
    prompt = build_insights_prompt(sample_df, "test.csv")
    assert isinstance(prompt, str)
    assert "test.csv" in prompt
    assert "Executive Summary" in prompt


def test_build_chat_prompt(sample_df: pd.DataFrame) -> None:
    """Test chat prompt construction."""
    prompt = build_chat_prompt(sample_df, "What is the average?", file_name="test.csv")
    assert isinstance(prompt, str)
    assert "What is the average?" in prompt


def test_build_report_prompt(sample_df: pd.DataFrame) -> None:
    """Test report prompt construction."""
    prompt = build_report_prompt(sample_df, "Sample insights")
    assert isinstance(prompt, str)
    assert "executive summary" in prompt.lower()
