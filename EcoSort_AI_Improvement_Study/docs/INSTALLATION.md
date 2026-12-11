# Installation

## Environment

Use an isolated Python environment in the study folder. The source does not declare a verified Python-version range, so this guide does not claim compatibility with a particular interpreter version.

PowerShell:

```powershell
cd D:\Projects\EcoSort_AI\EcoSort_AI_Improvement_Study
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-study.txt
```

Linux or Colab terminal:

```bash
cd /path/to/EcoSort_AI_Improvement_Study
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-study.txt
```

The requirements file intentionally contains no version pins because the study does not have a verified compatibility matrix.

## Dependency groups

The mandatory core packages are:

- `numpy` for arrays and numeric validation.
- `Pillow` for image decoding and the classical EXIF/RGB/resize pipeline.
- `scikit-image` for grayscale conversion, LBP and HOG.
- `scikit-learn` for classical estimators, pipelines and metrics.
- `joblib` for explicit E3 artifact loading.
- `opencv-python` is required by Color features and any combined feature set containing Color; `color.py` raises a clear import error if `cv2` is unavailable.

TensorFlow is optional. It is needed only for Deep Learning model construction, TensorFlow datasets, and Deep Learning inference. It is commented out in `requirements-study.txt`; it is not installed by the standard command above. Select a TensorFlow/Keras version compatible with the chosen interpreter and platform before adding it. No compatible version has been verified here. No standalone `keras` or GPU-specific package is declared.

Tests use Python's standard-library `unittest` and the project dependencies; no separate test runner is required.

## Run the synthetic tests

From the study root:

```powershell
python -m unittest discover -s tests -p "test*.py" -v
```

Some TensorFlow and OpenCV runtime checks may be skipped if those optional/feature dependencies are unavailable. This test command does not run training, load model artifacts or access the historical test partition.
