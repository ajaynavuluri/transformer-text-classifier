# Transformer Text Classifier (Fine-Tuning)

Fine-tune DistilBERT for binary IMDb sentiment classification, compare it with a TF-IDF/logistic-regression baseline, and serve predictions through FastAPI.

## What this project does

- Uses the public [IMDb dataset](https://huggingface.co/datasets/stanfordnlp/imdb), with separate train and test splits.
- Trains and evaluates a TF-IDF plus logistic-regression baseline.
- Fine-tunes `distilbert-base-uncased` with PyTorch and Hugging Face Transformers.
- Reports accuracy and binary F1 for both approaches.
- Exposes the saved DistilBERT model with `/predict`.

## Requirements

- Python 3.10 or newer
- Internet access for the first dataset/model download
- A GPU is recommended for full fine-tuning. CPU works, but full training can take a long time and use substantial memory.

## Setup

From the project directory, create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install PyTorch using the command recommended by the [official PyTorch selector](https://pytorch.org/get-started/locally/) for your OS and CPU/CUDA setup. Then install the project dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Train and compare

Run the baseline:

```powershell
python -m text_classifier.baseline
```

Fine-tune DistilBERT:

```powershell
python -m text_classifier.train
```

Both use all 25,000 training examples and evaluate on all 25,000 test examples by default. Dataset files and pretrained weights are downloaded and cached by Hugging Face. The model is saved under `artifacts/distilbert/`; the baseline is saved under `artifacts/baseline/`. Metrics are written to `reports/baseline.json` and `reports/distilbert.json`.

For a quick smoke run, limit both splits. This is only for checking the pipeline, not for meaningful model comparison:

```powershell
python -m text_classifier.baseline --max-train-samples 500 --max-test-samples 200
python -m text_classifier.train --max-train-samples 500 --max-test-samples 200 --epochs 1
```

To adjust training, use `--help` on either module. For example, `--batch-size`, `--max-length`, `--epochs`, and `--learning-rate` are supported by the fine-tuning command.

## Run the API

Start the server after fine-tuning has saved the model:

```powershell
python -m uvicorn text_classifier.api:app --host 127.0.0.1 --port 8000
```

Health check: `http://127.0.0.1:8000/health`

Interactive API documentation: `http://127.0.0.1:8000/docs`

Example request:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"text":"A thoughtful, funny film with excellent performances."}'
```

The response contains the predicted `label` (`positive` or `negative`), its `confidence`, and probabilities for both labels. The API returns HTTP 503 with a helpful message if the fine-tuned model has not been created. To load a model from another directory, set `MODEL_DIR` before starting Uvicorn.

## Project layout

```text
text_classifier/
  api.py          FastAPI inference endpoint
  baseline.py     TF-IDF/logistic-regression training and evaluation
  data.py         Shared IMDb loading and sample selection
  metrics.py      Accuracy and F1 calculation
  train.py        DistilBERT fine-tuning and evaluation
requirements.txt
```

## Notes

- The test split is held out from training and used to report final test metrics.
- The fine-tuning script reserves 10% of the training split for checkpoint selection, then reports final accuracy and F1 on the untouched test split.
- Training and model artifacts are intentionally excluded from version control.
