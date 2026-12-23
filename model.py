import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score
from sklearn.model_selection import TimeSeriesSplit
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
BASE_MODEL_NAMES = (
    "XGBoost",
    "Random Forest",
    "Logistic Regression",
    "LightGBM",
    "CatBoost",
    "Extra Trees",
)
ENSEMBLE_NAME = "Smart Ensemble"
MODEL_NAMES = BASE_MODEL_NAMES + (ENSEMBLE_NAME,)


def _make_base_model(model_name: str) -> Any:
    if model_name == "XGBoost":
        return XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        )
    if model_name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=150,
            max_depth=5,
            random_state=42,
        )
    if model_name == "Logistic Regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000),
        )
    if model_name == "LightGBM":
        return LGBMClassifier(
            n_estimators=150,
            max_depth=2,
            num_leaves=4,
            learning_rate=0.02,
            min_child_samples=30,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=5.0,
            random_state=42,
            verbose=-1,
        )
    if model_name == "CatBoost":
        return CatBoostClassifier(
            iterations=200,
            depth=3,
            learning_rate=0.02,
            l2_leaf_reg=10,
            random_seed=42,
            verbose=0,
            allow_writing_files=False,
        )
    if model_name == "Extra Trees":
        return ExtraTreesClassifier(
            n_estimators=200,
            max_depth=4,
            min_samples_leaf=20,
            random_state=42,
        )
    raise ValueError(f"Unknown base model: {model_name}")


def _feature_importance_vector(model: Any) -> np.ndarray:
    if isinstance(model, Pipeline):
        classifier = model.named_steps["logisticregression"]
        if not isinstance(classifier, LogisticRegression):
            raise RuntimeError("The fitted Logistic Regression model is invalid.")
        return np.abs(np.asarray(classifier.coef_[0], dtype=float))
    return np.asarray(model.feature_importances_, dtype=float)


def _normalized_importance(model: Any) -> np.ndarray:
    importance = _feature_importance_vector(model)
    total = float(importance.sum())
    return importance / total if total else importance


def _ensemble_feature_importances(
    model: VotingClassifier,
    weights: List[float],
) -> np.ndarray:
    normalized_vectors = [
        _normalized_importance(estimator) for estimator in model.estimators_
    ]
    return np.average(
        np.stack(normalized_vectors),
        axis=0,
        weights=np.asarray(weights, dtype=float),
    )


def _select_ensemble_weights(
    validation_scores: Dict[str, float],
) -> Tuple[List[str], List[float]]:
    selected_names = sorted(
        validation_scores,
        key=lambda model_name: validation_scores[model_name],
        reverse=True,
    )[:3]
    return selected_names, [1.0] * len(selected_names)


def _ensemble_predict_proba(
    models: Dict[str, Any],
    features: pd.DataFrame,
    validation_scores: Dict[str, float],
) -> np.ndarray:
    if validation_scores:
        selected_names, weights = _select_ensemble_weights(validation_scores)
    else:
        selected_names = list(models)
        weights = [1.0] * len(selected_names)
    probabilities = np.stack(
        [
            models[name].predict_proba(features)[:, 1]
            for name in selected_names
        ]
    )
    return np.average(probabilities, axis=0, weights=weights)


def _walk_forward_scores(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    horizon: int,
) -> Dict[str, float]:
    """Score base models and a past-fold-selected top-three ensemble."""
    splitter = TimeSeriesSplit(n_splits=5)
    base_fold_scores: Dict[str, List[float]] = {
        model_name: [] for model_name in BASE_MODEL_NAMES
    }
    ensemble_fold_scores: List[float] = []
    for raw_train_indices, validation_indices in splitter.split(X_train):
        train_indices = raw_train_indices[:-horizon]
        fold_X_train = X_train.iloc[train_indices]
        fold_y_train = y_train.iloc[train_indices]
        fold_X_validation = X_train.iloc[validation_indices]
        fold_y_validation = y_train.iloc[validation_indices]
        if len(fold_y_train) < 2 or fold_y_train.nunique() < 2:
            raise ValueError(
                "Each purged walk-forward training fold must contain both Target "
                "classes."
            )

        prior_fold_scores = {
            model_name: float(np.mean(scores))
            for model_name, scores in base_fold_scores.items()
            if scores
        }
        fitted_models: Dict[str, Any] = {}
        fold_probabilities: Dict[str, np.ndarray] = {}
        for model_name in BASE_MODEL_NAMES:
            model = _make_base_model(model_name)
            model.fit(fold_X_train, fold_y_train)
            fitted_models[model_name] = model
            fold_probabilities[model_name] = model.predict_proba(
                fold_X_validation
            )[:, 1]
            predictions = (fold_probabilities[model_name] >= 0.5).astype(int)
            base_fold_scores[model_name].append(
                float(accuracy_score(fold_y_validation, predictions))
            )

        ensemble_probability = _ensemble_predict_proba(
            fitted_models,
            fold_X_validation,
            prior_fold_scores,
        )
        ensemble_fold_scores.append(
            float(
                accuracy_score(
                    fold_y_validation,
                    (ensemble_probability >= 0.5).astype(int),
                )
            )
        )

    return {
        **{
            model_name: float(np.mean(scores))
            for model_name, scores in base_fold_scores.items()
        },
        ENSEMBLE_NAME: float(np.mean(ensemble_fold_scores)),
    }


def _train_and_backtest(
    df: pd.DataFrame,
    initial_capital: float = 10000.0,
    model_name: str = "XGBoost",
    confidence_threshold: float = 0.55,
    validation_scores: Optional[Dict[str, float]] = None,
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

    if model_name == ENSEMBLE_NAME:
        if validation_scores is None:
            validation_scores = _walk_forward_scores(X_train, y_train, horizon)
        selected_names, weights = _select_ensemble_weights(
            {
                name: validation_scores[name]
                for name in BASE_MODEL_NAMES
            }
        )
        model = VotingClassifier(
            estimators=[
                (name.lower().replace(" ", "_"), _make_base_model(name))
                for name in selected_names
            ],
            voting="soft",
            weights=weights,
        )
        model.fit(X_train, y_train)
        importance_values = _ensemble_feature_importances(model, weights)
    else:
        model = _make_base_model(model_name)
        model.fit(X_train, y_train)
        importance_values = _feature_importance_vector(model)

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


def train_and_backtest(
    df: pd.DataFrame,
    initial_capital: float = 10000.0,
    model_name: str = "XGBoost",
    confidence_threshold: float = 0.55,
) -> Tuple[Dict[str, float], pd.DataFrame, Dict[str, Union[str, float]], pd.Series]:
    """Train chronologically, evaluate, and backtest thresholded directional signals."""
    return _train_and_backtest(
        df,
        initial_capital=initial_capital,
        model_name=model_name,
        confidence_threshold=confidence_threshold,
    )


def compare_all_models(
    df: pd.DataFrame,
    confidence_threshold: float = 0.55,
) -> pd.DataFrame:
    """Compare every base model and the top-three Smart Ensemble."""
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
    labeled_data = feature_data.dropna(subset=["Target"])
    if not labeled_data["Target"].isin([0, 1]).all():
        raise ValueError("Target must contain only binary values 0 and 1.")
    split_index = int(len(labeled_data) * 0.8)
    train_end = split_index - horizon
    if train_end < 2 or split_index >= len(labeled_data):
        raise ValueError(
            "Not enough complete rows for the chronological split and horizon purge."
        )
    X_train = labeled_data.iloc[:train_end].loc[:, FEATURE_COLUMNS]
    y_train = labeled_data.iloc[:train_end]["Target"].astype(int)
    if y_train.nunique() < 2:
        raise ValueError("The training period must contain both Target classes.")
    validation_scores = _walk_forward_scores(X_train, y_train, horizon)

    rows = []
    for model_name in MODEL_NAMES:
        metrics, _, signal, _ = _train_and_backtest(
            df,
            model_name=model_name,
            confidence_threshold=confidence_threshold,
            validation_scores=validation_scores,
        )
        holdout_accuracy_pct = metrics["Accuracy"] * 100
        baseline_pct = metrics["Always Up Accuracy"] * 100
        confidence_pct = float(signal["confidence_pct"])
        probability_up_pct = (
            confidence_pct if signal["signal"] == "UP" else 100 - confidence_pct
        )
        rows.append(
            {
                "Model": model_name,
                "Walk-Forward Avg (%)": round(
                    validation_scores[model_name] * 100, 1
                ),
                "Holdout Accuracy (%)": round(holdout_accuracy_pct, 1),
                "Edge vs Baseline (%)": round(
                    holdout_accuracy_pct - baseline_pct, 1
                ),
                "Latest Signal": signal["signal"],
                "Prob UP (%)": round(probability_up_pct, 1),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "Model",
            "Walk-Forward Avg (%)",
            "Holdout Accuracy (%)",
            "Edge vs Baseline (%)",
            "Latest Signal",
            "Prob UP (%)",
        ],
    )
