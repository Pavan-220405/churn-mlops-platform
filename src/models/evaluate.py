"""Classification metrics for out-of-fold predictions."""

from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)


def evaluate_probabilities(y_true, probabilities) -> tuple[dict, list]:
    """Evaluate binary probabilities at the default 0.5 threshold."""
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
    }
    return metrics, confusion_matrix(y_true, predictions, labels=[0, 1]).tolist()
