# Culinary Authorship Ensemble

> Authorship attribution for recipe text using heterogeneous NLP models, stacking, calibration, and targeted error analysis.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![CI](https://github.com/jorgeflmendes/culinary-authorship-ensemble/actions/workflows/python-checks.yml/badge.svg)](https://github.com/jorgeflmendes/culinary-authorship-ensemble/actions/workflows/python-checks.yml)

This project predicts the author of a recipe from its text, ingredients, tags,
and structured metadata. The final pipeline combines transformer, classical,
and neural models because their complementary error patterns outperform any
single model in isolation.

**Reported five-fold cross-validation accuracy: 96.30%.**

## Overview

The task contains 2,999 recipes from six chefs and uses stratified five-fold
cross-validation. The system builds composite recipe representations, extracts
structured and text features, trains heterogeneous base models, and combines
their predictions through stacking, pairwise experts, and confidence
calibration.

The project demonstrates experimental ML design, representation engineering,
model diversity, cross-validation, calibration, and systematic error analysis.
The full methodology and reported results are documented in the
[project report](artifacts/report/project-report.pdf).

## Academic Context

This project was developed as part of the **Natural Language** course unit at
**Instituto Superior Técnico, University of Lisbon**.

This project explores authorship attribution, text classification, feature
engineering, and ensemble learning for natural language processing.

## Key Features

- Composite representations from title, description, steps, tags, and ingredients
- Structured culinary and writing-style features
- TF-IDF, DeBERTa-large embeddings, and GloVe-based inputs
- SVM, LightGBM, MLP, CNN, and transformer model families
- Stacked meta-model and soft-voting ensemble
- Pairwise experts for recurring chef confusions
- Isotonic confidence calibration
- Cross-validation, confusion, diversity, and calibration analysis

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

Module responsibilities are documented in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Tech Stack

- Python 3.10+
- PyTorch and Hugging Face Transformers
- scikit-learn
- LightGBM
- NumPy, pandas, SciPy, and Matplotlib

## Repository Structure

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

## Getting Started

Create an environment and install dependencies:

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

Train the pipeline:

```bash
python code.py
```

Train and generate predictions:

```bash
python code.py --predict
```

The package entrypoint is also available:

```bash
python -m src
```

Generated caches, checkpoints, models, reports, and predictions use relative
paths under `artifacts/submissions/`.

## Running Tests

The repository does not currently include a behavioral test suite or the
course dataset required for an end-to-end CI run. GitHub Actions performs a
portable syntax-compilation check over `src/` and `code.py`.

## Results

Results reported in the project report:

| Model | Mean CV Accuracy |
| --- | ---: |
| DeBERTa-large | 93.26% |
| LightGBM | 92.30% |
| MLP | 90.43% |
| CNN | 90.06% |
| SVM | 87.13% |
| **Ensemble** | **96.30%** |

The ensemble improved over the strongest standalone model by 3.04 percentage
points. Reported expected calibration error ranged from `0.0091` for LightGBM
to `0.0615` for the CNN, motivating explicit calibration analysis.

## Limitations

- The course dataset and external GloVe file are not distributed here.
- Full training is computationally expensive and is not run in CI.
- Results are tied to the documented cross-validation protocol.
- The repository currently has no standalone license.
- Model behavior may reflect biases in the small, closed-domain dataset.

## Roadmap

- Add synthetic unit fixtures for feature and pipeline tests
- Record deterministic seeds, environment versions, and hardware details
- Add confusion-matrix and calibration visuals
- Provide a lightweight inference-only example
- Add a model card covering data scope and failure modes

## Usage Note

This repository is published for technical review and educational reference.
Dataset access and reuse remain subject to the original course terms. No
standalone license is currently included.
