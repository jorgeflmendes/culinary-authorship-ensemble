<h1 align="center">Culinary Authorship Ensemble</h1>

<p align="center">
  <strong>Recipe authorship attribution using heterogeneous NLP models, stacking, and calibration.</strong>
</p>

<p align="center">
  Combines DeBERTa-large, LightGBM, SVM, MLP, and CNN with pairwise experts and isotonic calibration â€” 96.30% 5-fold cross-validation accuracy across six chefs.
</p>

<p align="center">
  <a href="https://github.com/jorgeflmendes/culinary-authorship-ensemble/actions/workflows/python-checks.yml"><img src="https://github.com/jorgeflmendes/culinary-authorship-ensemble/actions/workflows/python-checks.yml/badge.svg" alt="CI status"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-20201D" alt="Python 3.10 or newer">
  <img src="https://img.shields.io/badge/5--Fold%20CV-96.30%25-B45309" alt="96.30% 5-fold CV accuracy">
  <img src="https://img.shields.io/badge/Stack-PyTorch%20%2B%20LightGBM-20201D" alt="PyTorch and LightGBM">
</p>

<p align="center">
  <a href="#overview">Overview</a> Â·
  <a href="#results">Results</a> Â·
  <a href="#architecture">Architecture</a> Â·
  <a href="#getting-started">Getting started</a> Â·
  <a href="#limitations">Limitations</a>
</p>

## Overview

This project predicts the author of a recipe from its title, description, steps, ingredients, tags, and structured metadata across 2,999 recipes from six chefs using stratified five-fold cross-validation. Complementary transformer, classical, and neural base models are combined through stacking, pairwise experts for recurring chef confusions, and isotonic confidence calibration.

Full methodology and diagnostics are documented in the [project report](artifacts/report/project-report.pdf).

## Results

Stratified five-fold cross-validation results from the project report:

| Model | Mean CV Accuracy |
| --- | ---: |
| DeBERTa-large | 93.26% |
| LightGBM | 92.30% |
| MLP | 90.43% |
| CNN | 90.06% |
| SVM | 87.13% |
| **Ensemble** | **96.30%** |

The stacked ensemble improves over the strongest single model by 3.04 percentage points. Expected calibration error ranged from `0.0091` (LightGBM) to `0.0615` (CNN), motivating explicit isotonic calibration.

## Key features

- Composite representations from title, description, steps, tags, and ingredients
- Structured culinary and writing-style features
- TF-IDF, DeBERTa-large embeddings, and GloVe-based sequence inputs
- SVM, LightGBM, MLP, CNN, and transformer base learners
- Stacked meta-model, soft-voting ensemble, and pairwise experts
- Isotonic confidence calibration, confusion analysis, and model-diversity diagnostics

## Architecture

```mermaid
flowchart LR
    DATA["Recipe data"] --> REPR["Composite representation"]
    REPR --> STRUCT["Structured features"]
    REPR --> TFIDF["TF-IDF text"]
    REPR --> TRANS["Transformer text"]
    REPR --> GLOVE["GloVe sequences"]

    STRUCT --> LGBM["LightGBM / MLP"]
    TFIDF --> SVM["SVM"]
    TRANS --> DEBERTA["DeBERTa"]
    GLOVE --> CNN["CNN"]

    LGBM --> ENSEMBLE["Stacking + pairwise experts"]
    SVM --> ENSEMBLE
    DEBERTA --> ENSEMBLE
    CNN --> ENSEMBLE
    ENSEMBLE --> CAL["Calibration"]
    CAL --> PRED["Author prediction"]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for module responsibilities.

## Repository structure

```text
.
|-- artifacts/
|   |-- report/             # Final project report
|   `-- submissions/        # Parameters and generated experiment outputs
|-- docs/                   # Architecture and project statement
|-- src/
|   |-- modeling/           # Classical, neural, ensemble, and transformer models
|   |-- workflows/          # Cross-validation, evaluation, and inference
|   |-- features.py         # Feature engineering
|   |-- analysis.py         # Diagnostics and error analysis
|   `-- cli.py              # Package entrypoint
|-- code.py                 # Compatibility entrypoint
|-- pyproject.toml
`-- requirements.txt
```

## Getting started

```bash
git clone https://github.com/jorgeflmendes/culinary-authorship-ensemble.git
cd culinary-authorship-ensemble
python -m venv .venv
python -m pip install -r requirements.txt
```

Place the course-provided input files in the repository root:

- `train.csv`
- `test-no-labels.csv`
- `glove.42B.300d.txt`

Optional ensemble parameters belong under `artifacts/submissions/`.

Train the pipeline or train and generate predictions:

```bash
python code.py
python code.py --predict
# Or via the package entrypoint:
python -m src
```

Generated caches, checkpoints, models, reports, and predictions are written under `artifacts/submissions/`.

## Verification

GitHub Actions runs a portable syntax-compilation check over `src/` and `code.py`. Full end-to-end training is not executed in CI because the course dataset and GloVe vectors are excluded from version control.

## Limitations

- The course dataset and external GloVe file are not distributed in this repository.
- Full training is computationally expensive and tied to the documented 5-fold protocol.
- Model behavior reflects the small, closed six-chef dataset.
- No standalone open-source license is currently included.

## Project origins

Developed for the **Natural Language** course at Instituto Superior TÃ©cnico, University of Lisbon.

## Usage note

Published for technical review and educational reference. Dataset access and reuse remain subject to the original course terms.
