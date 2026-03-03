import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from preprocessing import get_feature_columns, get_feature_schema, load_dataset, split_features_target

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "defect_model.pkl"
METADATA_PATH = BASE_DIR / "model_metadata.json"
REPORT_PATH = BASE_DIR / "model_comparison.csv"


def evaluate_model(name: str, model, X_train, y_train, X_test, y_test) -> dict:
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "tn": int(confusion_matrix(y_test, y_pred).ravel()[0]),
        "fp": int(confusion_matrix(y_test, y_pred).ravel()[1]),
        "fn": int(confusion_matrix(y_test, y_pred).ravel()[2]),
        "tp": int(confusion_matrix(y_test, y_pred).ravel()[3]),
    }

    return metrics


def build_candidates() -> dict[str, ImbPipeline]:
    return {
        "logistic_regression": ImbPipeline(
            steps=[
                ("smote", SMOTE(random_state=42)),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=2000, random_state=42)),
            ]
        ),
        "random_forest": ImbPipeline(
            steps=[
                ("smote", SMOTE(random_state=42)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        random_state=42,
                        class_weight="balanced",
                    ),
                ),
            ]
        ),
        "svm": ImbPipeline(
            steps=[
                ("smote", SMOTE(random_state=42)),
                ("scaler", StandardScaler()),
                ("model", SVC(probability=True, random_state=42)),
            ]
        ),
    }


def main() -> None:
    data = load_dataset()
    X_train, X_test, y_train, y_test = split_features_target(data)

    candidates = build_candidates()
    results = []

    for name, candidate in candidates.items():
        print(f"Training {name}...")
        metrics = evaluate_model(name, candidate, X_train, y_train, X_test, y_test)
        results.append(metrics)
        print({k: v for k, v in metrics.items() if k not in {"tn", "fp", "fn", "tp"}})

    results_df = pd.DataFrame(results).sort_values(by="f1", ascending=False)
    results_df.to_csv(REPORT_PATH, index=False)

    best_name = results_df.iloc[0]["model"]
    best_model = candidates[best_name]
    best_model.fit(X_train, y_train)

    joblib.dump(best_model, MODEL_PATH)

    metadata = {
        "model_name": best_name,
        "model_version": datetime.now(timezone.utc).isoformat(),
        "dataset": "kc1.csv",
        "feature_columns": get_feature_columns(data),
        "feature_schema": get_feature_schema(data),
        "metrics": results_df.to_dict(orient="records"),
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("Model saved:", MODEL_PATH)
    print("Metadata saved:", METADATA_PATH)
    print("Comparison report:", REPORT_PATH)


if __name__ == "__main__":
    main()
