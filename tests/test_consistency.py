import json
from pathlib import Path

from src.features import FEATURE_COLUMNS, N_LAGS
from src.predict import load_model

ROOT = Path(__file__).resolve().parent.parent


def test_saved_feature_schema_matches_code():
    schema = json.loads((ROOT / "models" / "feature_schema.json").read_text())
    assert schema["features"] == FEATURE_COLUMNS
    assert schema["n_lags"] == N_LAGS


def test_trained_model_expects_exactly_the_code_features_in_order():
    assert list(load_model().feature_names_) == FEATURE_COLUMNS


def test_evaluation_report_matches_selected_model_and_test_block():
    params = json.loads((ROOT / "models" / "best_params.json").read_text())
    ev = json.loads((ROOT / "reports" / "evaluation.json").read_text())
    assert ev["hyperparameters"]["catboost"] == params["catboost"]
    assert ev["split"] == params["split"]
