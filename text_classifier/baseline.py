"""Train and evaluate the TF-IDF plus logistic-regression baseline."""

import argparse
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from text_classifier.data import load_imdb
from text_classifier.metrics import classification_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-test-samples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/baseline"))
    parser.add_argument("--metrics-path", type=Path, default=Path("reports/baseline.json"))
    args = parser.parse_args()

    dataset = load_imdb(args.max_train_samples, args.max_test_samples, args.seed)
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=100_000, ngram_range=(1, 2), min_df=2)),
            ("classifier", LogisticRegression(max_iter=1_000, random_state=args.seed)),
        ]
    )
    model.fit(dataset["train"]["text"], dataset["train"]["label"])

    predictions = model.predict(dataset["test"]["text"])
    metrics = classification_metrics(dataset["test"]["label"], predictions)
    metrics.update(
        {
            "model": "TF-IDF + Logistic Regression",
            "train_samples": len(dataset["train"]),
            "test_samples": len(dataset["test"]),
        }
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output_dir / "model.joblib")
    args.metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
