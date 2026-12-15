"""Training, evaluating, saving and using the crop classifier."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from smartcrop.config import FEATURE_COLUMNS, MODEL_PATH, RANDOM_STATE
from smartcrop.data import load_dataset, split_features

DEFAULT_MODEL = "Random Forest"


def candidate_models() -> dict[str, Pipeline]:
    """Models offered for comparison. Scale-sensitive models get a scaler."""
    return {
        "Random Forest": make_pipeline(
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
        ),
        "Support Vector Machine": make_pipeline(StandardScaler(), SVC(random_state=RANDOM_STATE)),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    }


def evaluate_models(df: pd.DataFrame, folds: int = 5) -> pd.DataFrame:
    """Stratified k-fold accuracy for every candidate, best first."""
    x, y = split_features(df)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in candidate_models().items():
        scores = cross_val_score(model, x, y, cv=cv, scoring="accuracy")
        rows.append({"model": name, "accuracy": scores.mean(), "std": scores.std()})
    return pd.DataFrame(rows).sort_values("accuracy", ascending=False, ignore_index=True)


def train(df: pd.DataFrame, name: str = DEFAULT_MODEL) -> Pipeline:
    x, y = split_features(df)
    model = candidate_models()[name]
    model.fit(x, y)
    return model


def save(model: Pipeline, path: Path = MODEL_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_or_train(path: Path = MODEL_PATH) -> Pipeline:
    """Load the saved model, or train and save one if none exists or it won't load."""
    if path.exists():
        try:
            return joblib.load(path)
        except Exception:  # noqa: BLE001 - e.g. saved with another scikit-learn version
            pass
    model = train(load_dataset())
    save(model, path)
    return model


def recommend(
    model: Pipeline, reading: Mapping[str, float], top: int = 3
) -> list[tuple[str, float]]:
    """Return the `top` crops with their probabilities for one field reading."""
    missing = [c for c in FEATURE_COLUMNS if c not in reading]
    if missing:
        raise ValueError(f"Missing inputs: {missing}")
    row = pd.DataFrame([[float(reading[c]) for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    probs = model.predict_proba(row)[0]
    ranked = sorted(zip(model.classes_, probs, strict=True), key=lambda p: p[1], reverse=True)
    return [(str(crop), float(p)) for crop, p in ranked[:top]]
