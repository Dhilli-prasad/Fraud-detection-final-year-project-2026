"""Tests for leakage-aware cleaning, splitting, and preprocessing."""

import json

import pandas as pd
import pytest

from src.preprocessing.data_cleaning import clean_claims_dataframe, clean_csv
from src.preprocessing.data_split import (
    assign_split_labels,
    build_split_metadata,
)
from src.preprocessing.feature_audit import audit_feature_matrix
from src.preprocessing.preprocessing_pipeline import (
    build_algorithm_preprocessors,
    build_preprocessing_pipeline,
    fit_preprocessor_on_training_data,
)


def _cleaning_config() -> dict:
    return {
        "dataset": {"target_column": "FraudFound"},
        "target_mapping": {"No": 0, "Yes": 1},
        "missing_value_codes": {
            "Age": [0],
            "DayOfWeekClaimed": ["0"],
            "MonthClaimed": ["0"],
        },
    }


def test_cleaning_encodes_target_and_replaces_missing_codes_without_dropping() -> None:
    frame = pd.DataFrame(
        {
            "Age": [0, 25],
            "DayOfWeekClaimed": ["0", "Monday"],
            "MonthClaimed": ["0", "January"],
            "FraudFound": ["Yes", "No"],
        }
    )
    original = frame.copy(deep=True)

    cleaned, transformations = clean_claims_dataframe(frame, _cleaning_config())

    assert cleaned["FraudFound"].tolist() == [1, 0]
    assert cleaned[["Age", "DayOfWeekClaimed", "MonthClaimed"]].isna().sum().to_dict() == {
        "Age": 1,
        "DayOfWeekClaimed": 1,
        "MonthClaimed": 1,
    }
    assert len(cleaned) == len(frame)
    pd.testing.assert_frame_equal(frame, original)
    assert transformations[0]["replaced_count"] == 1


def test_invalid_target_values_are_rejected() -> None:
    frame = pd.DataFrame({"FraudFound": ["No", "Pending"]})

    with pytest.raises(ValueError, match="Unexpected values"):
        clean_claims_dataframe(frame, _cleaning_config())


def test_cleaning_writes_a_copy_and_preserves_original_csv(tmp_path) -> None:
    source = tmp_path / "source.csv"
    output = tmp_path / "cleaned.csv"
    report_path = tmp_path / "cleaning.json"
    pd.DataFrame(
        {
            "Age": [0, 42],
            "DayOfWeekClaimed": ["0", "Monday"],
            "MonthClaimed": ["0", "March"],
            "FraudFound": ["No", "Yes"],
        }
    ).to_csv(source, index=False)
    source_bytes = source.read_bytes()

    report = clean_csv(source, output, report_path, _cleaning_config())

    assert source.read_bytes() == source_bytes
    assert output.is_file()
    assert json.loads(report_path.read_text(encoding="utf-8"))["rows_removed"] == 0
    assert report["source_modified"] is False
    assert report["cleaned_missing_cells"] == 3


def test_feature_audit_keeps_ids_leakage_fields_and_target_out_of_predictors(
    tmp_path,
) -> None:
    matrix = tmp_path / "matrix.csv"
    pd.DataFrame(
        [
            {
                "Feature": "safe_feature",
                "Availability_class": "Available at initial claim assessment",
                "Recommended_action": "Include",
            },
            {
                "Feature": "PolicyNumber",
                "Availability_class": "Identifier",
                "Recommended_action": "Exclude",
            },
            {
                "Feature": "Fault",
                "Availability_class": "Uncertain availability",
                "Recommended_action": "Exclude",
            },
            {
                "Feature": "FraudFound",
                "Availability_class": "Target",
                "Recommended_action": "Target only",
            },
        ]
    ).to_csv(matrix, index=False)
    config = {
        "dataset": {"target_column": "FraudFound"},
        "features": {
            "primary": ["safe_feature"],
            "excluded": ["PolicyNumber", "Fault", "FraudFound"],
        },
    }

    report = audit_feature_matrix(
        ["safe_feature", "PolicyNumber", "Fault", "FraudFound"], matrix, config
    )

    assert report["primary_features"] == ["safe_feature"]
    assert report["target_in_primary_features"] is False
    assert report["matrix_coverage_valid"] is True


def test_feature_audit_rejects_target_as_predictor(tmp_path) -> None:
    matrix = tmp_path / "matrix.csv"
    pd.DataFrame(
        [
            {
                "Feature": "FraudFound",
                "Availability_class": "Target",
                "Recommended_action": "Target only",
            }
        ]
    ).to_csv(matrix, index=False)
    config = {
        "dataset": {"target_column": "FraudFound"},
        "features": {"primary": ["FraudFound"], "excluded": []},
    }

    with pytest.raises(ValueError, match="configured as predictors"):
        audit_feature_matrix(["FraudFound"], matrix, config)


def test_chronological_split_assignments_are_disjoint_and_ordered() -> None:
    frame = pd.DataFrame(
        {
            "Year": [1994, 1994, 1995, 1995, 1996, 1996],
            "FraudFound": [0, 1, 0, 1, 0, 1],
            "PolicyNumber": [1, 2, 3, 4, 5, 6],
        }
    )
    split_years = {"train": [1994], "validation": [1995], "final_test": [1996]}

    labels = assign_split_labels(frame, "Year", split_years)
    metadata = build_split_metadata(
        frame,
        labels,
        "Year",
        "FraudFound",
        {"No": 0, "Yes": 1},
    )

    assert labels.tolist() == [
        "train",
        "train",
        "validation",
        "validation",
        "final_test",
        "final_test",
    ]
    assert metadata["row_overlap"] is False
    assert metadata["splits"]["final_test"]["fraud_positive"] == 1
    assert max(metadata["splits"]["train"]["years"]) < min(
        metadata["splits"]["validation"]["years"]
    )
    assert max(metadata["splits"]["validation"]["years"]) < min(
        metadata["splits"]["final_test"]["years"]
    )


def test_chronological_split_rejects_unmapped_years() -> None:
    frame = pd.DataFrame({"Year": [1994, 1997]})

    with pytest.raises(ValueError, match="unmapped"):
        assign_split_labels(
            frame,
            "Year",
            {"train": [1994], "validation": [1995], "final_test": [1996]},
        )


def test_chronological_split_rejects_non_integer_years() -> None:
    frame = pd.DataFrame({"Year": [1994.5]})

    with pytest.raises(ValueError, match="integer year"):
        assign_split_labels(
            frame,
            "Year",
            {"train": [1994], "validation": [1995], "final_test": [1996]},
        )


def test_preprocessor_fits_training_categories_and_handles_unknown_values() -> None:
    train = pd.DataFrame(
        {
            "age": [20.0, None, 40.0],
            "vehicle": ["sedan", "sport", "sedan"],
        }
    )
    validation = pd.DataFrame({"age": [30.0], "vehicle": ["unseen-category"]})
    pipeline = build_preprocessing_pipeline(["age"], ["vehicle"], "logistic_regression")

    fitted = fit_preprocessor_on_training_data(
        pipeline, train, ["age", "vehicle"]
    )
    train_transformed = fitted.transform(train)
    validation_transformed = fitted.transform(validation)
    output_names = fitted.get_feature_names_out()

    assert train_transformed.shape[1] == validation_transformed.shape[1]
    assert validation_transformed.shape[1] == len(output_names)
    assert "vehicle_unseen-category" not in output_names
    assert validation_transformed.shape[0] == 1


def test_preprocessor_rejects_identifier_and_target_features() -> None:
    with pytest.raises(ValueError, match="forbidden"):
        build_preprocessing_pipeline(
            ["PolicyNumber"], ["FraudFound"], "random_forest"
        )


def test_algorithm_preprocessors_scale_only_for_logistic_regression() -> None:
    preprocessors = build_algorithm_preprocessors(["age"], ["vehicle"])

    assert set(preprocessors) == {
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
    }
    logistic_numeric = preprocessors["logistic_regression"].named_steps[
        "preprocessor"
    ].transformers[0][1]
    forest_numeric = preprocessors["random_forest"].named_steps[
        "preprocessor"
    ].transformers[0][1]
    assert "scaler" in logistic_numeric.named_steps
    assert "scaler" not in forest_numeric.named_steps
