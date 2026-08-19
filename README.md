# Fake News Detection with Traditional ML and DistilBERT

An end-to-end NLP classification project that compares **TF-IDF-based machine learning models** with a fine-tuned **DistilBERT** transformer for fake-news detection.

The project covers the complete workflow: dataset preparation, text preprocessing, feature engineering, model selection, hyperparameter search, evaluation, ablation studies, and result visualization.

## Highlights

- Built a reproducible **70/15/15 stratified train/validation/test pipeline** for 39K+ news articles.
- Compared **Multinomial Naive Bayes, Logistic Regression, and Linear SVC** using a shared TF-IDF feature stack.
- Ran a TF-IDF ablation study across vocabulary sizes and n-gram ranges.
- Fine-tuned **DistilBERT** with PyTorch and Hugging Face Transformers and selected hyperparameters on the validation split.
- Achieved **99.97% test accuracy** and **99.97% F1** with the selected DistilBERT configuration.
- Added dataset-quality checks, confusion matrices, classification reports, and a lightweight inference demo.

## Results

| Model | Test Accuracy | Test F1 |
|---|---:|---:|
| Multinomial Naive Bayes | 95.70% | 96.04% |
| Logistic Regression | 99.11% | 99.18% |
| Linear SVC | 99.56% | 99.59% |
| **DistilBERT** | **99.97%** | **99.97%** |

The selected DistilBERT configuration uses a learning rate of `2e-5` and a maximum sequence length of `128`. Exact metrics are stored in `outputs/results/`.

> The dataset contains strong stylistic and source-level differences between fake and real articles, so these results should not be interpreted as equivalent to real-world misinformation detection performance.

### Model Comparison

![Traditional model comparison](outputs/figures/model_comparison.png)

### DistilBERT Confusion Matrix

![DistilBERT confusion matrix](outputs/figures/distilbert_confusion_matrix.png)

## Approach

### 1. Data Preparation

The project uses the public Kaggle **Fake and Real News Dataset**. Titles and article bodies are combined into a single text field, labels are mapped to `fake=0` and `real=1`, exact duplicate combined texts are removed, and the data is shuffled with a fixed random seed.

### 2. Traditional ML Baselines

Text is represented with TF-IDF features. An ablation study compares vocabulary sizes and unigram/bigram configurations, followed by validation-based tuning of:

- Multinomial Naive Bayes
- Logistic Regression
- Linear SVC

The strongest traditional baseline is **Linear SVC**, reaching 99.56% test accuracy.

### 3. DistilBERT

A `distilbert-base-uncased` sequence classifier is fine-tuned using Hugging Face Transformers and PyTorch. A compact search over learning rate and maximum sequence length is performed on the validation split before one final evaluation on the held-out test set.

## Repository Structure

```text
fake-news-detection/
├── data/
│   ├── raw/                     # Local dataset files (not committed)
│   └── processed/
├── docs/
│   └── EXPERIMENTS.md           # Experiment and reproducibility notes
├── outputs/
│   ├── figures/                 # Saved visualizations
│   ├── models/                  # Local trained models (gitignored)
│   ├── reports/                 # Dataset-quality diagnostics
│   └── results/                 # Metrics, reports, and search results
├── scripts/
│   ├── run_baseline.py
│   ├── compare_baselines.py
│   ├── tfidf_ablation.py
│   ├── run_distilbert.py
│   ├── search_distilbert.py
│   ├── generate_plots.py
│   ├── run_demo.py
│   └── check_dataset_quality.py
├── src/
│   ├── baseline_model.py
│   ├── config.py
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── features.py
│   ├── preprocess.py
│   └── utils.py
├── download_dataset.py
├── prepare_dataset.py
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/Leyang-Carl-Zhang/fake-news-detection.git
cd fake-news-detection
pip install -r requirements.txt
```

### 2. Download and prepare the dataset

```bash
python download_dataset.py
python prepare_dataset.py
```

Alternatively, download `Fake.csv` and `True.csv` from the Kaggle dataset page and place them in `data/raw/` before running `prepare_dataset.py`.

### 3. Run traditional ML experiments

```bash
python scripts/run_baseline.py
python scripts/compare_baselines.py
python scripts/tfidf_ablation.py
python scripts/generate_plots.py
```

### 4. Run DistilBERT

For a fixed training configuration:

```bash
python scripts/run_distilbert.py
```

For validation-based hyperparameter search:

```bash
python scripts/search_distilbert.py
```

A CUDA-capable GPU is recommended for transformer training.

### 5. Run the inference demo

After training the baseline pipeline:

```bash
python scripts/run_demo.py
```

## Tech Stack

**Python · pandas · NumPy · scikit-learn · PyTorch · Hugging Face Transformers · Matplotlib · KaggleHub**

## Reproducibility

- Fixed random seed: `42`
- Stratified train/validation/test split
- Raw dataset excluded from Git and downloadable through `download_dataset.py`
- Experiment metrics and figures committed under `outputs/`
- Additional experiment details: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)

## License

This project is released under the [MIT License](LICENSE).
