# EcoSort AI — Improvement Study

This folder contains a **separate modular study**. The original notebook remains at [`notebooks/EcoSort_Improvement_Study_00_Setup.ipynb`](notebooks/EcoSort_Improvement_Study_00_Setup.ipynb) and has not been replaced by the Python package.

Official EcoSort AI Phases 1–5 and Phase 4.2 are outside this study. Historical test data, including its images, labels, indices, features and predictions, must never be loaded or inspected for study development. Existing results and checkpoints are treated as immutable.

## Documentation

- [Project overview](docs/PROJECT_OVERVIEW.md)
- [Installation](docs/INSTALLATION.md)
- [Usage guide](docs/USAGE_GUIDE.md)
- [Technical limitations](docs/TECHNICAL_LIMITATIONS.md)
- [Data boundary](docs/DATA_BOUNDARY.md)

## Source package

Reusable code lives under `src/ecosort_improvement/` and is organized into data validation and image preprocessing, handcrafted features, classical ML, Deep Learning, and explicit inference helpers. See the [project overview](docs/PROJECT_OVERVIEW.md) for module responsibilities and the [usage guide](docs/USAGE_GUIDE.md) for caller-driven examples.

No training or model evaluation runs automatically. Model construction, artifact loading, metric calculation and prediction occur only when their explicit functions are called. The evaluation utility calculates metrics from arrays supplied by its caller; it does not run a model.

## Verification status

At the Step 12 synthetic suite run, 77 tests were discovered: 73 passed, 0 failed and 4 were skipped because TensorFlow or OpenCV was unavailable. This does not constitute real-data, checkpoint-compatibility or end-to-end validation.
