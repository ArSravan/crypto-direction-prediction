import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    balanced_accuracy_score,
    accuracy_score,
    f1_score,
)


def evaluate_classifier(model, X, y, threshold: float = 0.5) -> dict:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)

    return {
        "auc": roc_auc_score(y, proba),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred),
    }


def metrics_to_frame(metrics: dict, model_name: str) -> pd.DataFrame:
    row = {"model": model_name}
    row.update(metrics)
    return pd.DataFrame([row])