"""Compare models, train the default one and save it with its metrics.

Usage: python scripts/train.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smartcrop import model as crop_model  # noqa: E402
from smartcrop.config import MODEL_PATH  # noqa: E402
from smartcrop.data import load_dataset  # noqa: E402


def main() -> None:
    df = load_dataset()
    print(f"Loaded {len(df)} rows, {df['label'].nunique()} crops\n")

    scores = crop_model.evaluate_models(df)
    print("5-fold cross-validated accuracy:")
    for row in scores.itertuples():
        print(f"  {row.model:<24} {row.accuracy:.2%} ± {row.std:.2%}")

    model = crop_model.train(df)
    path = crop_model.save(model, MODEL_PATH)
    metrics_path = path.with_name("metrics.json")
    metrics_path.write_text(json.dumps(scores.to_dict(orient="records"), indent=2))
    print(f"\nSaved {crop_model.DEFAULT_MODEL} to {path}")


if __name__ == "__main__":
    main()
