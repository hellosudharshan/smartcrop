"""Paths, feature definitions and settings, all overridable with environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = Path(os.getenv("SMARTCROP_DATA", ROOT / "data" / "crop_recommendation.csv"))
MODEL_PATH = Path(os.getenv("SMARTCROP_MODEL", ROOT / "models" / "model.joblib"))
DB_PATH = Path(os.getenv("SMARTCROP_DB", ROOT / "instance" / "users.db"))
HERO_IMAGE = ROOT / "assets" / "hero.jpg"

TARGET = "label"
RANDOM_STATE = 42


@dataclass(frozen=True)
class Feature:
    column: str
    label: str
    unit: str
    min_value: float
    max_value: float
    default: float
    step: float


# Order matters: it is the column order the model is trained on.
# Defaults are a typical rice field reading from the dataset.
FEATURES: tuple[Feature, ...] = (
    Feature("N", "Nitrogen", "kg/ha", 0.0, 200.0, 90.0, 1.0),
    Feature("P", "Phosphorus", "kg/ha", 0.0, 200.0, 42.0, 1.0),
    Feature("K", "Potassium", "kg/ha", 0.0, 250.0, 43.0, 1.0),
    Feature("temperature", "Temperature", "°C", 0.0, 50.0, 21.0, 0.1),
    Feature("humidity", "Humidity", "%", 0.0, 100.0, 82.0, 0.1),
    Feature("ph", "Soil pH", "pH", 0.0, 14.0, 6.5, 0.1),
    Feature("rainfall", "Rainfall", "mm", 0.0, 400.0, 200.0, 1.0),
)

FEATURE_COLUMNS: list[str] = [f.column for f in FEATURES]
