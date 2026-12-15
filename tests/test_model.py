import pandas as pd
import pytest

from smartcrop import model as crop_model
from smartcrop.config import FEATURE_COLUMNS
from smartcrop.data import load_dataset, split_features


@pytest.fixture(scope="module")
def df():
    return load_dataset()


@pytest.fixture(scope="module")
def trained(df):
    return crop_model.train(df)


def test_dataset_shape(df):
    assert len(df) == 2200
    assert df["label"].nunique() == 22


def test_features_stay_numeric(df):
    x, y = split_features(df)
    assert list(x.columns) == FEATURE_COLUMNS
    assert all(dtype.kind == "f" for dtype in x.dtypes)
    assert not pd.api.types.is_numeric_dtype(y)


def test_recommends_rice_for_a_rice_row(trained):
    # First row of the dataset is labelled rice.
    reading = {
        "N": 90,
        "P": 42,
        "K": 43,
        "temperature": 20.88,
        "humidity": 82.0,
        "ph": 6.5,
        "rainfall": 202.9,
    }
    ranked = crop_model.recommend(trained, reading, top=3)
    assert ranked[0][0] == "rice"
    assert len(ranked) == 3
    assert ranked[0][1] >= ranked[1][1] >= ranked[2][1]


def test_recommend_rejects_missing_inputs(trained):
    with pytest.raises(ValueError, match="rainfall"):
        crop_model.recommend(
            trained, {"N": 1, "P": 1, "K": 1, "temperature": 1, "humidity": 1, "ph": 7}
        )


def test_cross_validated_accuracy_is_high(df):
    scores = crop_model.evaluate_models(df, folds=3)
    best = scores.iloc[0]
    assert best["accuracy"] > 0.95


def test_save_and_load_round_trip(trained, tmp_path):
    path = crop_model.save(trained, tmp_path / "m.joblib")
    loaded = crop_model.load_or_train(path)
    assert list(loaded.classes_) == list(trained.classes_)
