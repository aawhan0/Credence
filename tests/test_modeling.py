import numpy as np
import pandas as pd
import pytest

from src.data import TARGET
from src.modeling import train_model


def model_frame():
    rng = np.random.default_rng(42)
    n_rows = 120
    return pd.DataFrame({
        "ID": np.arange(1, n_rows + 1),
        "LIMIT_BAL": rng.integers(10000, 500000, n_rows),
        "AGE": rng.integers(21, 70, n_rows),
        "SEX": rng.integers(1, 3, n_rows),
        "EDUCATION": rng.integers(1, 5, n_rows),
        "MARRIAGE": rng.integers(1, 4, n_rows),
        "PAY_0": rng.choice([-2, -1, 0, 1, 2, 3], n_rows),
        "PAY_2": rng.choice([-2, -1, 0, 1, 2, 3], n_rows),
        TARGET: np.tile([0, 1], n_rows // 2),
    })


def test_model_trains_with_uci_string_category_fields():
    result = train_model(model_frame(), "Logistic Regression")

    assert result["test_size"] == 24
    assert set(result["metrics"]) == {"Accuracy", "Precision", "Recall", "F1", "ROC-AUC"}
    assert result["confusion_matrix"].shape == (2, 2)
    assert not result["feature_importance"].empty
    assert result["feature_importance"]["importance"].is_monotonic_decreasing
    feature_names = result["pipeline"].named_steps["preprocess"].get_feature_names_out()
    assert any(str(name).startswith("categorical__PAY_0_") for name in feature_names)
    assert any(str(name).startswith("categorical__PAY_2_") for name in feature_names)


def test_model_rejects_non_binary_target_values():
    frame = model_frame()
    frame.loc[0, TARGET] = 2

    with pytest.raises(ValueError, match="only 0 and 1"):
        train_model(frame)


def test_model_rejects_fractional_target_values_without_truncating():
    frame = model_frame()
    frame[TARGET] = frame[TARGET].astype(float)
    frame.loc[0, TARGET] = 1.5

    with pytest.raises(ValueError, match="only 0 and 1"):
        train_model(frame)


def test_model_rejects_unknown_model_name():
    with pytest.raises(ValueError, match="Unsupported model"):
        train_model(model_frame(), "Gradient Boosting")
