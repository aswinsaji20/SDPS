import json
from pathlib import Path


def test_model_artifacts_exist():
    assert Path("defect_model.pkl").exists(), "defect_model.pkl not found"
    assert Path("model_metadata.json").exists(), "model_metadata.json not found"


def test_metadata_has_expected_fields():
    metadata = json.loads(Path("model_metadata.json").read_text(encoding="utf-8"))
    for key in ["model_name", "model_version", "feature_columns", "feature_schema", "metrics"]:
        assert key in metadata
    assert len(metadata["feature_columns"]) > 0
    assert len(metadata["feature_schema"]) == len(metadata["feature_columns"])
