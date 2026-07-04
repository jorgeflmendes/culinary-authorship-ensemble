# Culinary Authorship Ensemble Architecture

This document describes the maintained `src/` package boundaries for the
recipe-authorship attribution pipeline.

## Pipeline Overview

```mermaid
flowchart LR
    CSV["Course CSV files"] --> LOAD["Data loading"]
    LOAD --> PREP["Cleaning and composite text"]
    PREP --> FEATURES["Feature families"]

    FEATURES --> STRUCT["Structured culinary and style features"]
    FEATURES --> TFIDF["TF-IDF vectors"]
    FEATURES --> TRANS["Transformer embeddings / fine-tuning inputs"]
    FEATURES --> GLOVE["GloVe token sequences"]

    STRUCT --> CLASSICAL["LightGBM / MLP"]
    TFIDF --> SVM["SVM"]
    TRANS --> DEBERTA["DeBERTa"]
    GLOVE --> CNN["CNN"]

    CLASSICAL --> META["Stacked meta-model"]
    SVM --> META
    DEBERTA --> META
    CNN --> META
    META --> PAIRWISE["Pairwise ambiguity experts"]
    PAIRWISE --> CAL["Isotonic calibration"]
    CAL --> OUTPUT["Predictions and reports"]
```

The architecture intentionally uses heterogeneous base learners because their
errors are not identical. The final prediction path is ensemble-first rather
than centered on a single model family.

## Cross-Validation Flow

```mermaid
sequenceDiagram
    participant CLI
    participant CV as Cross-validation workflow
    participant Features
    participant Models
    participant Ensemble
    participant Reports

    CLI->>CV: run training protocol
    CV->>Features: build fold-safe representations
    Features-->>CV: train/validation matrices
    CV->>Models: train base learners per fold
    Models-->>CV: out-of-fold predictions
    CV->>Ensemble: train stacker and experts
    Ensemble-->>CV: calibrated predictions
    CV->>Reports: metrics, confusion, diversity, calibration
```

Fold-safe feature construction is the critical boundary: validation examples
must not influence training-time transformations or model fitting.

## Component Responsibilities

| Component | Responsibility | Boundary |
| --- | --- | --- |
| `config` | Paths, constants, and runtime defaults | Keeps machine-specific configuration out of model code |
| `features.py` | Text cleaning, representation building, structured features, embeddings | Does not train classifiers |
| `modeling/classical.py` | SVM and LightGBM helpers | Owns classical model setup only |
| `modeling/neural.py` | MLP and CNN models plus training helpers | Does not own cross-validation policy |
| `modeling/transformer.py` | Transformer datasets and training utilities | Isolates Hugging Face integration |
| `modeling/ensemble.py` | Stacking, soft voting, pairwise experts, calibration | Consumes base-model predictions |
| `workflows/cross_validation.py` | Fold orchestration and out-of-fold generation | Owns experiment protocol |
| `workflows/inference.py` | Full-data training and final prediction generation | Consumes validated pipeline components |
| `analysis.py` | Diagnostics, calibration, confusion, and error analysis | Read-only over predictions and metadata |

## Artifact Boundary

```mermaid
flowchart TB
    INPUTS["train.csv / test-no-labels.csv / GloVe"] --> PIPE["Pipeline code"]
    PIPE --> CACHE["Local caches and checkpoints"]
    PIPE --> SUBMISSIONS["Submission artifacts"]
    PIPE --> REPORTS["Metrics and analysis outputs"]

    CACHE -. "ignored or externally supplied" .-> PIPE
    REPORT["Final project report"] -. "documents validated results" .-> REPORTS
```

Datasets, embeddings, caches, checkpoints, and generated outputs are not part
of the importable package contract. This keeps repository review focused on the
pipeline and prevents large or restricted artifacts from becoming source code.

## Architectural Constraints

- The course dataset and external GloVe file are not distributed here.
- Full training is computationally expensive and is not run in CI.
- Reported results are tied to the documented five-fold cross-validation
  protocol.
- Model outputs can reflect biases and leakage risks if the fold boundary is
  violated; new features should be added through fold-safe workflows.
