"""Fine-tune DistilBERT on IMDb and evaluate it on the held-out test split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from text_classifier.data import load_imdb
from text_classifier.metrics import classification_metrics


MODEL_NAME = "distilbert-base-uncased"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-test-samples", type=int)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/distilbert"))
    parser.add_argument("--metrics-path", type=Path, default=Path("reports/distilbert.json"))
    args = parser.parse_args()

    dataset = load_imdb(args.max_train_samples, args.max_test_samples, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)

    tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])
    train_and_validation = tokenized["train"].train_test_split(
        test_size=0.1,
        seed=args.seed,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label={0: "negative", 1: "positive"},
        label2id={"negative": 0, "positive": 1},
    )

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        logging_steps=50,
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        fp16=torch.cuda.is_available(),
    )

    def compute_metrics(evaluation):
        logits, labels = evaluation
        predictions = np.argmax(logits, axis=-1)
        return classification_metrics(labels, predictions)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_and_validation["train"],
        eval_dataset=train_and_validation["test"],
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    result = trainer.predict(tokenized["test"])
    metrics = classification_metrics(result.label_ids, np.argmax(result.predictions, axis=-1))
    metrics.update(
        {
            "model": MODEL_NAME,
            "train_samples": len(train_and_validation["train"]),
            "validation_samples": len(train_and_validation["test"]),
            "test_samples": len(tokenized["test"]),
        }
    )

    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(args.output_dir)
    args.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
