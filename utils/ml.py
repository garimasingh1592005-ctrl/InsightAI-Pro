"""
Machine learning utilities for InsightAI Pro.

Auto-detects problem type, trains multiple models, and evaluates them.
"""

from __future__ import annotations

import warnings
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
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


def _is_text(series: pd.Series) -> bool:
    """True for object, string or category columns (works on old and new pandas)."""
    return (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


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
    y = target_series.dropna()
    if pd.api.types.is_bool_dtype(y) or _is_text(y):
        return "classification"
    if not pd.api.types.is_numeric_dtype(y):
        return "regression"
    # Numeric: classification only for whole-number labels that repeat often.
    # A column where almost every value is different (like Sales) is regression.
    n_unique = y.nunique()
    integer_valued = bool((y % 1 == 0).all())
    if integer_valued and n_unique <= 20 and n_unique / max(len(y), 1) < 0.2:
        return "classification"
    return "regression"


def prepare_features(df: pd.DataFrame, target: str) -> Tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) with every feature numeric.

    Scaling is NOT done here. It happens inside the model pipelines, so the
    Predict form can pass raw encoded values straight to a trained model.
    """
    if df is None or target not in df.columns:
        raise ValueError("Invalid dataframe or target column.")
    data = df.dropna(subset=[target]).copy()

    # Detect text columns that are really dates
    for c in data.columns:
        if c != target and _is_text(data[c]):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    d = pd.to_datetime(data[c], errors="coerce")
                if d.notna().sum() > 0.8 * len(data):
                    data[c] = d
            except Exception:
                pass

    # Expand datetime columns into numeric parts
    for c in data.select_dtypes(include=["datetime"]).columns:
        if c == target:
            continue
        data[f"{c}_year"] = data[c].dt.year
        data[f"{c}_month"] = data[c].dt.month
        data[f"{c}_day"] = data[c].dt.day
        data[f"{c}_weekday"] = data[c].dt.dayofweek
        data.drop(columns=[c], inplace=True)

    y = data[target]
    X = data.drop(columns=[target])
    for c in X.columns:
        if pd.api.types.is_bool_dtype(X[c]):
            X[c] = X[c].astype(int)
        elif not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = LabelEncoder().fit_transform(X[c].astype(str))
    X = X.fillna(0).reset_index(drop=True)

    if pd.api.types.is_datetime64_any_dtype(y):
        y = y.astype("int64") // 10**9
    elif _is_text(y):
        y = LabelEncoder().fit_transform(y.astype(str))
    return X, pd.Series(np.asarray(y))


def get_models(problem_type: str) -> Dict[str, Any]:
    """
    Return a dictionary of model instances for the problem type.

    Scale-sensitive models are wrapped in a pipeline with StandardScaler.

    Args:
        problem_type: 'classification' or 'regression'.

    Returns:
        Dict[str, Any]: Model name to instance mapping.
    """
    if problem_type == "classification":
        return {
            "Logistic Regression": make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=5000, random_state=42)),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
            "SVM": make_pipeline(StandardScaler(), SVC(probability=True, random_state=42)),
            "Naive Bayes": GaussianNB(),
        }
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor()),
        "SVM": make_pipeline(StandardScaler(), SVR()),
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

    if X.shape[1] == 0:
        st.error("No usable feature columns were found besides the target.")
        return [], detected_type
    if len(X) < 8:
        st.error("Not enough rows to train models (need at least 8 rows with a target value).")
        return [], detected_type
    if detected_type == "classification" and y.nunique() < 2:
        st.error("The target has only one class, so there is nothing to classify.")
        return [], detected_type

    models = get_models(detected_type)

    # Stratify only when every class can appear in both the train and test sets.
    stratify = None
    if detected_type == "classification":
        counts = y.value_counts()
        n_test = int(np.ceil(len(y) * test_size))
        if counts.min() >= 2 and n_test >= len(counts):
            stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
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
            proba = model.predict_proba(X_test)
            if proba.shape[1] == 2:
                metrics["roc_auc"] = float(roc_auc_score(y_true, proba[:, 1]))
            else:
                metrics["roc_auc"] = float(
                    roc_auc_score(y_true, proba, multi_class="ovr", labels=model.classes_))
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
        estimator = model.steps[-1][1] if hasattr(model, "steps") else model
        if hasattr(estimator, "feature_importances_"):
            return pd.Series(estimator.feature_importances_, index=feature_names)
        if hasattr(estimator, "coef_"):
            coef = np.abs(np.asarray(estimator.coef_, dtype=float))
            values = coef.mean(axis=0) if coef.ndim > 1 else coef.ravel()
            return pd.Series(values, index=feature_names)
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