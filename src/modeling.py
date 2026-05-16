from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import FINAL_MODEL_PATH, RANDOM_STATE

TARGET_COLUMN = "target"
GROUP_COLUMN = "ego_id"


def get_feature_columns(data: pd.DataFrame) -> list[str]:
    return [column for column in data.columns if column not in {TARGET_COLUMN, GROUP_COLUMN}]


def split_train_valid_test(
    data: pd.DataFrame,
    seed: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    groups = data[GROUP_COLUMN]
    train_valid_idx, test_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(data, data[TARGET_COLUMN], groups)
    )

    train_valid = data.iloc[train_valid_idx].reset_index(drop=True)
    test = data.iloc[test_idx].reset_index(drop=True)
    train_idx, valid_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(
            train_valid,
            train_valid[TARGET_COLUMN],
            train_valid[GROUP_COLUMN],
        )
    )

    train = train_valid.iloc[train_idx].reset_index(drop=True)
    valid = train_valid.iloc[valid_idx].reset_index(drop=True)
    return train, valid, test


def build_models(seed: int = RANDOM_STATE) -> dict[str, object]:
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
            ]
        ),
        "knn": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=25, weights="distance")),
            ]
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=7,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=seed,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=180,
            learning_rate=0.05,
            max_depth=3,
            random_state=seed,
        ),
        "pca_logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=0.95, random_state=seed)),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
            ]
        ),
    }


def _predict_proba(model: object, features: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, 1]
    decision = model.decision_function(features)
    return 1 / (1 + np.exp(-decision))


def evaluate_model(
    model: object,
    features: pd.DataFrame,
    target: pd.Series,
    split_name: str,
) -> dict[str, float | str]:
    probability = _predict_proba(model, features)
    prediction = (probability >= 0.5).astype(int)
    return {
        "split": split_name,
        "roc_auc": roc_auc_score(target, probability),
        "pr_auc": average_precision_score(target, probability),
        "f1": f1_score(target, prediction),
        "precision": precision_score(target, prediction, zero_division=0),
        "recall": recall_score(target, prediction, zero_division=0),
    }


def run_experiments(data: pd.DataFrame, seed: int = RANDOM_STATE) -> tuple[pd.DataFrame, object, list[str]]:
    train, valid, test = split_train_valid_test(data, seed)
    feature_columns = get_feature_columns(data)
    x_train = train[feature_columns]
    y_train = train[TARGET_COLUMN]
    x_valid = valid[feature_columns]
    y_valid = valid[TARGET_COLUMN]
    x_test = test[feature_columns]
    y_test = test[TARGET_COLUMN]

    rows = []
    trained_models = {}
    for model_name, model in build_models(seed).items():
        model.fit(x_train, y_train)
        trained_models[model_name] = model
        valid_metrics = evaluate_model(model, x_valid, y_valid, "valid")
        test_metrics = evaluate_model(model, x_test, y_test, "test")
        rows.append({"model": model_name, **valid_metrics})
        rows.append({"model": model_name, **test_metrics})

    metrics = pd.DataFrame(rows)
    valid_metrics = metrics[metrics["split"] == "valid"].sort_values(["pr_auc", "f1"], ascending=False)
    best_model_name = str(valid_metrics.iloc[0]["model"])
    best_model = trained_models[best_model_name]
    best_model.fit(pd.concat([x_train, x_valid]), pd.concat([y_train, y_valid]))

    return metrics, best_model, feature_columns


def get_feature_importance(model: object, feature_columns: list[str]) -> pd.DataFrame:
    estimator = model.named_steps["model"] if isinstance(model, Pipeline) and "model" in model.named_steps else model

    if hasattr(estimator, "feature_importances_"):
        importance = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        importance = np.abs(estimator.coef_[0])
    else:
        importance = np.zeros(len(feature_columns))

    if len(importance) != len(feature_columns):
        importance = np.zeros(len(feature_columns))

    return (
        pd.DataFrame({"feature": feature_columns, "importance": importance})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def save_model(model: object, feature_columns: list[str], metrics: pd.DataFrame) -> None:
    FINAL_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "metrics": metrics.to_dict(orient="records"),
        },
        FINAL_MODEL_PATH,
    )
