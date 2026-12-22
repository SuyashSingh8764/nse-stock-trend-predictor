import math
from typing import Dict, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from data_loader import MODEL_FEATURES


FEATURE_COLUMNS = [
    feature
    for feature in MODEL_FEATURES
    if feature not in {"SMA_20", "SMA_50"}
]
REQUIRED_COLUMNS = FEATURE_COLUMNS + ["Daily Return", "Close", "Target"]
TRANSACTION_COST = 0.001
MODEL_NAMES = (
    "XGBoost",
    "Random Forest",
    "Logistic Regression",
    "Ensemble (All 3)",
)


def _ensemble_feature_importances(model: VotingClassifier) -> np.ndarray:
    xgb_model, random_forest_model, logistic_pipeline = model.estimators_
    if not isinstance(xgb_model, XGBClassifier):
        raise RuntimeError("The ensemble XGBoost estimator was not fitted.")
    if not isinstance(random_forest_model, RandomForestClassifier):
        raise RuntimeError("The ensemble Random Forest estimator was not fitted.")
    if not isinstance(logistic_pipeline, Pipeline):
        raise RuntimeError("The ensemble Logistic Regression pipeline was not fitted.")

    logistic_model = logistic_pipeline.named_steps["logisticregression"]
    if not isinstance(logistic_model, LogisticRegression):
        raise RuntimeError("The ensemble Logistic Regression model was not fitted.")

    importance_vectors = (
        np.asarray(xgb_model.feature_importances_, dtype=float),
        np.asarray(random_forest_model.feature_importances_, dtype=float),
        np.abs(np.asarray(logistic_model.coef_[0], dtype=float)),
    )
    normalized_vectors = []
    for importance in importance_vectors:
        total = float(importance.sum())
        normalized_vectors.append(importance / total if total else importance)
    return np.mean(np.stack(normalized_vectors), axis=0)


def train_and_backtest(
    df: pd.DataFrame,
    initial_capital: float = 10000.0,
    model_name: str = "XGBoost",
    confidence_threshold: float = 0.55,
) -> Tuple[Dict[str, float], pd.DataFrame, Dict[str, Union[str, float]], pd.Series]:
    """Train chronologically, evaluate, and backtest thresholded directional signals."""
    if not math.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be a finite positive number.")
    if model_name not in MODEL_NAMES:
        raise ValueError(f"model_name must be one of {MODEL_NAMES}.")
    if not math.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be between 0 and 1.")

    horizon = df.attrs.get("horizon", 1)
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("DataFrame horizon metadata must be a positive integer.")

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"DataFrame is missing required columns: {missing_columns}")

    data = df.loc[:, REQUIRED_COLUMNS].sort_index(kind="stable")
    feature_data = data.dropna(subset=FEATURE_COLUMNS + ["Daily Return", "Close"])
    labeled_data = feature_data.dropna(subset=["Target"]).copy()
    labeled_data.attrs["horizon"] = horizon
    if feature_data.empty or labeled_data.empty:
        raise ValueError("DataFrame has no complete rows for training.")

    if not labeled_data["Target"].isin([0, 1]).all():
        raise ValueError("Target must contain only binary values 0 and 1.")

    split_index = int(len(labeled_data) * 0.8)
    train_end = split_index - horizon
    if train_end < 2 or split_index >= len(labeled_data):
        raise ValueError(
            "Not enough complete rows for the chronological split and horizon purge."
        )

    features = feature_data.loc[:, FEATURE_COLUMNS]
    labeled_features = labeled_data.loc[:, FEATURE_COLUMNS]
    target = labeled_data["Target"].astype(int)
    X_train = labeled_features.iloc[:train_end]
    y_train = target.iloc[:train_end]
    X_test = labeled_features.iloc[split_index:]
    y_test = target.iloc[split_index:]

    if y_train.nunique() < 2:
        raise ValueError("The training period must contain both Target classes.")

    if model_name == "XGBoost":
        model = XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        )
        model.fit(X_train, y_train)
        importance_values = model.feature_importances_
    elif model_name == "Random Forest":
        model = RandomForestClassifier(
            n_estimators=150,
            max_depth=5,
            random_state=42,
        )
        model.fit(X_train, y_train)
        importance_values = model.feature_importances_
    elif model_name == "Logistic Regression":
        logistic_model = LogisticRegression(max_iter=1000)
        model = make_pipeline(
            StandardScaler(),
            logistic_model,
        )
        model.fit(X_train, y_train)
        importance_values = np.abs(logistic_model.coef_[0])
    else:
        model = VotingClassifier(
            estimators=[
                (
                    "xgb",
                    XGBClassifier(
                        n_estimators=150,
                        max_depth=3,
                        learning_rate=0.03,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=42,
                    ),
                ),
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=150,
                        max_depth=5,
                        random_state=42,
                    ),
                ),
                (
                    "lr",
                    make_pipeline(
                        StandardScaler(),
                        LogisticRegression(max_iter=1000),
                    ),
                ),
            ],
            voting="soft",
        )
        model.fit(X_train, y_train)
        importance_values = _ensemble_feature_importances(model)

    predictions = np.asarray(model.predict(X_test), dtype=int)
    class_one_index = int(np.flatnonzero(model.classes_ == 1)[0])
    test_probabilities = model.predict_proba(X_test)[:, class_one_index]
    metrics = {
        "Accuracy": float(accuracy_score(y_test, predictions)),
        "Precision": float(precision_score(y_test, predictions, zero_division=0)),
        "F1 Score": float(f1_score(y_test, predictions, zero_division=0)),
        "Always Up Accuracy": float((y_test == 1).mean()),
    }

    previous_probability = model.predict_proba(
        labeled_features.iloc[[split_index - 1]]
    )[0, class_one_index]
    position_probabilities = np.concatenate(
        ([previous_probability], test_probabilities[:-1])
    )
    test_positions = (position_probabilities >= confidence_threshold).astype(int)
    backtest = labeled_data.iloc[split_index:].copy()
    backtest["Prediction"] = predictions
    backtest["Probability_Up"] = test_probabilities
    backtest["Position"] = test_positions

    daily_returns = backtest["Daily Return"]
    previous_positions = np.r_[0, test_positions[:-1]]
    turnover = np.abs(test_positions - previous_positions)
    strategy_returns = (1 + daily_returns.to_numpy() * test_positions) * (
        1 - TRANSACTION_COST * turnover
    )
    backtest["Strategy_Value"] = (
        initial_capital * pd.Series(strategy_returns, index=backtest.index).cumprod()
    )
    backtest["BuyHold_Value"] = (
        initial_capital
        * (1 - TRANSACTION_COST)
        * (1 + daily_returns).cumprod()
    )

    probabilities = model.predict_proba(features.iloc[[-1]])[0]
    predicted_class_index = int(probabilities.argmax())
    predicted_class = int(model.classes_[predicted_class_index])
    signal = {
        "signal": "UP" if predicted_class == 1 else "DOWN",
        "confidence_pct": round(float(probabilities[predicted_class_index]) * 100, 2),
    }

    feature_importances = pd.Series(
        importance_values, index=FEATURE_COLUMNS, name="Importance"
    ).sort_values(ascending=False)

    return metrics, backtest, signal, feature_importances


def compare_all_models(
    df: pd.DataFrame,
    confidence_threshold: float = 0.55,
) -> pd.DataFrame:
    """Compare all classifiers using the same chronological data split."""
    rows = []
    for model_name in MODEL_NAMES:
        metrics, _, signal, _ = train_and_backtest(
            df,
            model_name=model_name,
            confidence_threshold=confidence_threshold,
        )
        accuracy_pct = metrics["Accuracy"] * 100
        baseline_pct = metrics["Always Up Accuracy"] * 100
        confidence_pct = float(signal["confidence_pct"])
        probability_up_pct = (
            confidence_pct if signal["signal"] == "UP" else 100 - confidence_pct
        )
        rows.append(
            {
                "Model": model_name,
                "Test Accuracy (%)": round(accuracy_pct, 1),
                "Naive Baseline (%)": round(baseline_pct, 1),
                "Edge vs Baseline (%)": round(accuracy_pct - baseline_pct, 1),
                "Latest Signal": signal["signal"],
                "Prob UP (%)": round(probability_up_pct, 1),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "Model",
            "Test Accuracy (%)",
            "Naive Baseline (%)",
            "Edge vs Baseline (%)",
            "Latest Signal",
            "Prob UP (%)",
        ],
    )
