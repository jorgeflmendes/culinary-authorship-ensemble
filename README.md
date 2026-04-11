# Natural Language Project

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers/index)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![CI](https://img.shields.io/badge/CI-Smoke%20Check-2EA44F)](./.github/workflows/python-smoke-check.yml)

Repository for the Instituto Superior Tecnico Natural Language course project on culinary authorship attribution.

**Topics**  
`natural-language-processing` `text-classification` `authorship-attribution` `ensemble-learning` `stacking` `transformers` `deberta` `pytorch` `lightgbm` `scikit-learn`

## Highlight

**Final 5-fold cross-validation accuracy: `96.30%`**

This was the top reported result in that edition of the course.

## Overview

This project predicts the author (`chef_id`) of a recipe using recipe text, ingredients, tags, and metadata. The core idea is that no single model captures all useful signals equally well, so the final system combines heterogeneous learners through a stacked ensemble.

The full written report is available at [artifacts/report/project-report.pdf](C:\Users\Jorge\Downloads\11\artifacts\report\project-report.pdf).

## Problem Setting

According to the project report, the dataset contains:

- `2,999` recipes
- `6` chefs
- class counts: `1533 (404)`, `3288 (451)`, `4470 (806)`, `5060 (534)`, `6357 (372)`, `8688 (432)`
- `5`-fold stratified cross-validation

The task is evaluated primarily with accuracy, supported by precision, recall, F1-score, calibration error, confusion analysis, and ensemble diversity metrics.

## Method

The pipeline combines several complementary representation and model families:

- composite recipe text built from title, description, steps, tags, and ingredients
- transformer-formatted text with `[SEP]` boundaries between fields
- handcrafted structured features for counts, lengths, temporal signals, culinary signatures, and style indicators
- advanced text statistics such as word count, character count, average word length, and stopword ratio
- TF-IDF over full recipe text and ingredients
- DeBERTa-large semantic embeddings
- GloVe-based CNN inputs

### Base Models

- `DeBERTa-large` fine-tuned with layer-wise learning-rate decay
- `SVM` with RBF kernel
- `LightGBM`
- `MLP` with residual connections, LayerNorm, GELU, and dropout
- enhanced `CNN` with depthwise-separable convolutions, squeeze-and-excitation blocks, and multi-head pooling

### Ensemble Design

The final system follows a three-stage design described in the report:

- stacked meta-model with soft voting over heterogeneous base predictions
- pairwise disambiguation experts for the most confused chef pairs
- isotonic calibration for better confidence reliability

## Results

The report shows that the final ensemble outperformed all individual models.

| Model | Mean CV Accuracy |
|---|---:|
| DeBERTa-large | 93.26% |
| LightGBM | 92.30% |
| MLP | 90.43% |
| CNN | 90.06% |
| SVM | 87.13% |
| **Ensemble** | **96.30%** |

Key findings extracted from the report:

- the ensemble improved on the best standalone model by `3.04` percentage points
- DeBERTa-large was the strongest single model
- SVM had the lowest individual accuracy but still contributed useful ensemble diversity
- the hardest confusions were concentrated around chef pairs `1533/3288`, `8688/3288`, and `1533/8688`
- pairwise disambiguation experts reached roughly `91%` to `93%` accuracy on ambiguous pairs

### Calibration Snapshot

Reported Expected Calibration Error (ECE):

- `LightGBM`: `0.0091`
- `DeBERTa`: `0.0220`
- `SVM`: `0.0222`
- `MLP`: `0.0539`
- `CNN`: `0.0615`

## Main Takeaways

The central conclusion of the report is that ensemble quality depends on complementarity, not just on maximizing each model in isolation.

- heterogeneous models provide useful error diversity
- controlled feature separation can improve ensemble synergy
- specialist experts help resolve recurring ambiguous chef pairs
- calibration matters for trustworthy confidence scores

## Repository Layout

```text
.
|-- .github/
|   `-- workflows/
|       `-- python-smoke-check.yml
|-- artifacts/
|   |-- report/
|   |   `-- project-report.pdf
|   `-- submissions/
|-- docs/
|   |-- ARCHITECTURE.md
|   `-- project-statement.pdf
|-- src/
|   |-- __init__.py
|   |-- __main__.py
|   |-- analysis.py
|   |-- cli.py
|   |-- config.py
|   |-- features.py
|   |-- modeling/
|   |   |-- __init__.py
|   |   |-- classical.py
|   |   |-- ensemble.py
|   |   |-- neural.py
|   |   `-- transformer.py
|   |-- models.py
|   |-- pipeline.py
|   |-- reporting.py
|   |-- runtime.py
|   |-- training.py
|   `-- workflows/
|       |-- __init__.py
|       |-- cross_validation.py
|       |-- evaluation.py
|       `-- inference.py
|-- .gitignore
|-- code.py
|-- pyproject.toml
|-- README.md
`-- requirements.txt
```

## Module Design

- `config.py`: project configuration and path conventions
- `runtime.py`: shared runtime objects such as device selection and console output
- `features.py`: feature engineering, preprocessing, and embedding preparation
- `modeling/`: model implementations split by family
- `models.py`: public modeling API
- `workflows/`: pipeline workflows split by stage
- `training.py`: public workflow API
- `analysis.py`: evaluation, diagnostics, and error analysis
- `reporting.py`: experiment reporting utilities
- `pipeline.py` and `cli.py`: public execution entrypoints

## Getting Started

### 1. Create a virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Place the required input files

Add the following files to the project root:

- `train.csv`
- `test-no-labels.csv`
- `glove.42B.300d.txt`

Optional:

- `best_full_ensemble_params.json` in [artifacts/submissions](C:\Users\Jorge\Downloads\11\artifacts\submissions)

## Usage

Train the pipeline:

```bash
python code.py
```

Train and generate test predictions:

```bash
python code.py --predict
```

Package entrypoint:

```bash
python -m src
```

## Outputs

Generated assets are stored under [artifacts](C:\Users\Jorge\Downloads\11\artifacts):

- `artifacts/report/project-report.pdf` for the final written report
- `artifacts/submissions/cache/` for reusable cached intermediate outputs
- `artifacts/submissions/checkpoints/` for transformer checkpoints
- `artifacts/submissions/models/` for trained full-dataset models
- `artifacts/submissions/training_report.txt` for the experiment report generated by the code
- `artifacts/submissions/predictions.csv` for final test predictions
