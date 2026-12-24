"""Classification metrics shared by the baseline and transformer."""

from sklearn.metrics import accuracy_score, f1_score


def classification_metrics(labels, predictions) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "f1": float(f1_score(labels, predictions, average="binary")),
    }
