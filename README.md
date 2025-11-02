# Sentiment Analysis — IMDB or SST-2 (Hugging Face Transformers)

Binary sentiment classifier with BERT-family backbones. Supports **IMDB** and **GLUE/SST-2** or a custom CSV.

## Features
- Choice of dataset: `imdb` or `sst2` (`--dataset`)
- Choice of model: any HF checkpoint (`--model_name`, default `bert-base-uncased`)
- Reproducible training with `Trainer`
- Metrics: accuracy and macro-F1
- Batch prediction from CSV/JSONL or stdin

## Quickstart
```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Train on IMDB
python -m src.train_hf --dataset imdb --outdir models --epochs 3

# Train on SST-2
python -m src.train_hf --dataset sst2 --outdir models --epochs 3

# Predict a CSV with a 'text' column
python -m src.predict_hf --model models/best --input examples/sample_texts.csv --out results/preds.csv

# Evaluate on the validation split (or test for IMDB)
python -m src.eval_hf --model models/best --dataset imdb
```
