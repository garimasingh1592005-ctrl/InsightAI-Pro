"""
Machine learning utilities for InsightAI Pro.

Auto-detects problem type, trains multiple models, and evaluates them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


@dataclass
class ModelResult:
    """Container for a trained model's metrics."""

    name: str
    model: Any
    metrics: Dict[str, float] = field(default_factory=dict)
    predictions: Optional[np.ndarray] = None
    feature_importance: Optional[pd.Series] = None


def detect_problem_type(target_series: pd.Series) -> str:
    """
    Detect whether the target implies regression or classification.

    Args:
        target_series: The target column.

    Returns:
        str: 'classification' or 'regression'.
    """
    if target_series is None:
        return "regression"
    n_unique = target_series.nunique()
    dtype = target_series.dtype
    if n_unique <= 20 and (dtype == "object" or dtype.name == "category"
                           or dtype.kind in "iu"):
        return "classification"
    if dtype == "object" or dtype.name == "category":
        return "classification"
    return "regression"


def prepare_features(df: pd.DataFrame, target: str) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare features and target with basic encoding.

    Args:
        df: The dataframe.
        target: The target column name.

    Returns:
        Tuple[DataFrame, Series]: Features (X) and target (y).
    """
    if df is None or target not in df.columns:
        raise ValueError("Invalid dataframe or target column.")
    result = df.copy()
    y = result[target]
    X = result.drop(columns=[target])

    # Encode categorical features
    for col in X.select_dtypes(include=["object", "category"]).columns:
        X[col] = X[col].astype(str).astype("category").cat.codes
    # Encode target if classification
    if y.dtype == "object" or y.dtype.name == "category":
        y = y.astype("category").cat.codes
    return X, y


def get_models(problem_type: str) -> Dict[str, Any]:
    """
    Return a dictionary of model instances for the problem type.

    Args:
        problem_type: 'classification' or 'regression'.

    Returns:
        Dict[str, Any]: Model name to instance mapping.
    """
    if problem_type == "classification":
        return {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "KNN": KNeighborsClassifier(),
            "SVM": SVC(probability=True),
            "Naive Bayes": GaussianNB(),
        }
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "KNN": KNeighborsRegressor(),
        "SVM": SVR(),
    }


def train_and_evaluate(
    df: pd.DataFrame,
    target: str,
    problem_type: Optional[str] = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[List[ModelResult], str]:
    """
    Train multiple models and evaluate their performance.

    Args:
        df: The dataframe.
        target: The target column name.
        problem_type: Override problem type detection.
        test_size: Test split fraction.
        random_state: Random seed.

    Returns:
        Tuple[List[ModelResult], str]: Results and detected problem type.
    """
    try:
        X, y = prepare_features(df, target)
    except Exception as exc:
        st.error(f"Feature preparation failed: {exc}")
        return [], ""

    detected_type = problem_type or detect_problem_type(df[target])
    models = get_models(detected_type)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    results: List[ModelResult] = []
    for name, model in models.items():
        try:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            metrics = _compute_metrics(y_test, preds, detected_type, model, X_test)
            feature_importance = _extract_feature_importance(model, X.columns)
            results.append(
                ModelResult(
                    name=name,
                    model=model,
                    metrics=metrics,
                    predictions=preds,
                    feature_importance=feature_importance,
                )
            )
        except Exception as exc:
            st.warning(f"Model {name} failed: {exc}")

    return results, detected_type


def _compute_metrics(
    y_true, y_pred, problem_type: str, model, X_test
) -> Dict[str, float]:
    """Compute evaluation metrics based on problem type."""
    metrics: Dict[str, float] = {}
    if problem_type == "classification":
        metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
        metrics["precision"] = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
        metrics["recall"] = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
        metrics["f1"] = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, model.predict_proba(X_test), multi_output="ovr"))
        except Exception:
            metrics["roc_auc"] = 0.0
        metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    else:
        metrics["mae"] = float(mean_absolute_error(y_true, y_pred))
        metrics["mse"] = float(mean_squared_error(y_true, y_pred))
        metrics["rmse"] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        metrics["r2"] = float(r2_score(y_true, y_pred))
    return metrics


def _extract_feature_importance(model, feature_names) -> Optional[pd.Series]:
    """Extract feature importance if the model supports it."""
    try:
        if hasattr(model, "feature_importances_"):
            return pd.Series(model.feature_importances_, index=feature_names)
        if hasattr(model, "coef_"):
            return pd.Series(np.abs(model.coef_).ravel(), index=feature_names)
    except Exception:
        pass
    return None


def cross_validate_model(model, X, y, cv: int = 5) -> Dict[str, float]:
    """
    Run cross-validation on a model.

    Args:
        model: The trained model.
        X: Features.
        y: Target.
        cv: Number of folds.

    Returns:
        Dict[str, float]: Cross-validation metrics.
    """
    try:
        scores = cross_val_score(model, X, y, cv=cv)
        return {
            "cv_mean": float(scores.mean()),
            "cv_std": float(scores.std()),
        }
    except Exception as exc:
        st.warning(f"Cross-validation failed: {exc}")
        return {"cv_mean": 0.0, "cv_std": 0.0}


def results_to_dataframe(results: List[ModelResult], problem_type: str) -> pd.DataFrame:
    """
    Convert model results to a comparison dataframe.

    Args:
        results: List of ModelResult objects.
        problem_type: The problem type.

    Returns:
        DataFrame: Comparison table.
    """
    if not results:
        return pd.DataFrame()
    rows = []
    for r in results:
        row = {"Model": r.name}
        row.update({k: v for k, v in r.metrics.items() if k != "confusion_matrix"})
        rows.append(row)
    return pd.DataFrame(rows)


def predict_with_model(model, input_df: pd.DataFrame) -> np.ndarray:
    """
    Make predictions with a trained model on new input.

    Args:
        model: The trained model.
        input_df: Input dataframe.

    Returns:
        np.ndarray: Predictions.
    """
    try:
        return model.predict(input_df)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        return np.array([])
