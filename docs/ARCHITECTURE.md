# Architecture Notes

## Design Goals

The repository is organized around a professional `src/` layout and separates public responsibilities into focused modules:

- `config`: central project settings and deterministic paths
- `runtime`: shared runtime objects such as console and device selection
- `features`: preprocessing, cleaning, feature engineering, and embeddings
- `modeling`: model implementations grouped by family
- `models`: public modeling API
- `workflows`: orchestration split by pipeline stage
- `training`: public workflow API
- `analysis`: diagnostics, calibration analysis, and error inspection
- `reporting`: text-based experiment reporting
- `pipeline` and `cli`: public entrypoints

## Migration Strategy

The original implementation was a single large pipeline file. The project has now been extracted into real thematic modules for configuration, features, models, training, analysis, and reporting.

## Current Package Shape

- `modeling/classical.py`: SVM and LightGBM helpers
- `modeling/ensemble.py`: calibration and ambiguity experts
- `modeling/neural.py`: MLP and CNN architectures plus training helpers
- `modeling/transformer.py`: transformer datasets and transformer training utilities
- `workflows/cross_validation.py`: out-of-fold generation and fold training
- `workflows/evaluation.py`: stacked meta-model evaluation
- `workflows/inference.py`: full-dataset training and final prediction generation

## Future Hardening

Recommended next steps:

- add automated tests for data parsing and feature generation
- add typed configuration objects
- split training and inference pipelines into smaller services
- add benchmark snapshots and ablation reports
