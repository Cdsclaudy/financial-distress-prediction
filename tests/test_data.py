import pandas as pd
import pytest

from financial_distress.data import load_dataset, prepare_features


def test_prepare_features_applies_boundary_and_excludes_identifiers():
    frame = pd.DataFrame(
        {
            "Company": [1, 2, 3],
            "Time": [1, 1, 2],
            "Financial Distress": [-0.5, -0.49, -1.2],
            "x1": [10.0, 20.0, 30.0],
            "x80": ["a", "b", "a"],
        }
    )

    features, distress, companies = prepare_features(frame)

    assert features.columns.tolist() == ["x1"]
    assert distress.tolist() == [1, 0, 1]
    assert companies.tolist() == [1, 2, 3]


def test_load_dataset_rejects_missing_required_columns(tmp_path):
    source = tmp_path / "incomplete.csv"
    pd.DataFrame({"Company": [1], "Financial Distress": [-1.0]}).to_csv(
        source, index=False
    )

    with pytest.raises(ValueError, match="Time"):
        load_dataset(source)


def test_prepare_features_rejects_unexpected_text_predictors():
    frame = pd.DataFrame(
        {
            "Company": [1],
            "Time": [1],
            "Financial Distress": [-1.0],
            "x1": ["not numeric"],
        }
    )

    with pytest.raises(ValueError, match="non-numeric columns"):
        prepare_features(frame)
