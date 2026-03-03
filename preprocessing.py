from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "dataset" / "kc1.csv"
TARGET_COLUMN = "defects"


def load_dataset(dataset_path: Path | str = DEFAULT_DATASET) -> pd.DataFrame:
    """Load dataset and ensure target column is numeric binary."""
    data = pd.read_csv(dataset_path)
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset")

    data[TARGET_COLUMN] = pd.to_numeric(data[TARGET_COLUMN], errors="coerce").fillna(0).astype(int)
    data = data.fillna(data.mean(numeric_only=True))
    return data


def get_feature_columns(data: pd.DataFrame) -> list[str]:
    return [col for col in data.columns if col != TARGET_COLUMN]


def split_features_target(
    data: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return train/test split with stratification."""
    feature_columns = get_feature_columns(data)
    X = data[feature_columns]
    y = data[TARGET_COLUMN]

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def get_feature_schema(data: pd.DataFrame) -> list[dict[str, float | str]]:
    """Create feature metadata for UI hints and validation."""
    schema = []
    for col in get_feature_columns(data):
        series = pd.to_numeric(data[col], errors="coerce")
        schema.append(
            {
                "name": col,
                "min": float(series.min()),
                "max": float(series.max()),
                "mean": float(series.mean()),
            }
        )
    return schema


if __name__ == "__main__":
    dataset = load_dataset()
    X_train, X_test, y_train, y_test = split_features_target(dataset)
    print("Preprocessing completed successfully")
    print("Training set shape:", X_train.shape)
    print("Testing set shape:", X_test.shape)
    print("Feature columns:", len(get_feature_columns(dataset)))
