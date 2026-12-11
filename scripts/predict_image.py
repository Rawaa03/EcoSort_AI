from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add the project root to Python's import path.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from threadpoolctl import threadpool_limits

from src.experiments.final_evaluation import validate_selected_pipeline
from src.features.preprocessing import preprocess_image
from src.features.extractor import extract_feature_set


def predict_image(image_path: Path) -> str:
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Verify and load the exact approved Phase 5 model.
    model, metadata = validate_selected_pipeline()

    # Apply the original Phase 5 preprocessing.
    prepared = preprocess_image(image_path)

    # Extract the exact 60 Color features.
    features, feature_names = extract_feature_set(prepared, "color")

    if len(features) != 60 or len(feature_names) != 60:
        raise ValueError("Expected exactly 60 Color features.")

    # Predict without retraining or modifying the model.
    with threadpool_limits(limits=1):
        prediction = model.predict(features.reshape(1, -1))[0]

    print("\n========== EcoSort AI ==========")
    print(f"Image: {image_path.name}")
    print(f"Model: {metadata['classifier']}")
    print(f"Features: {metadata['n_features']}")
    print(f"Predicted category: {prediction}")
    print("================================\n")

    return str(prediction)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Classify a new waste image using the frozen Phase 5 model."
    )
    parser.add_argument("image", type=Path, help="Path to the image")
    args = parser.parse_args()

    predict_image(args.image)