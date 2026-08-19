# Experiment Notes

This file records the experiment setup behind the metrics committed in `outputs/results/`.

## Dataset

The project uses the public Kaggle **Fake and Real News Dataset** (`Fake.csv` and `True.csv`). `prepare_dataset.py` merges title and article body, assigns labels (`fake=0`, `real=1`), removes exact duplicate combined texts, shuffles with a fixed seed, and writes `data/raw/train.csv`.

Raw data is intentionally not committed to the repository.

## Split

All model scripts use the same stratified split with `random_state=42`:

- 70% training
- 15% validation
- 15% test

Text is lowercased and whitespace-normalized before modeling.

## Traditional ML

`tfidf_ablation.py` compares TF-IDF configurations across Multinomial Naive Bayes, Logistic Regression, and Linear SVC. The selected shared vectorizer uses:

- `max_features=20,000`
- `ngram_range=(1, 2)`

`compare_baselines.py` then tunes each classifier on the validation split and reports final test metrics. The best traditional model is Linear SVC.

## DistilBERT

`search_distilbert.py` evaluates a small grid over learning rate and maximum sequence length. Selection is based only on validation performance. The selected configuration in the committed results is:

- learning rate: `2e-5`
- max length: `128`

The selected model is evaluated once on the held-out test split.

## Authoritative Result Files

- `outputs/results/baseline_comparison.csv`
- `outputs/results/tfidf_ablation.csv`
- `outputs/results/distilbert_search.csv`
- `outputs/results/distilbert_metrics.json`

Figures in `outputs/figures/` are generated from these saved results or directly from model predictions.
