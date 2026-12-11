"""Save a compact visual diagnostic for real RealWaste examples."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.data_catalog import DEFAULT_IMAGE_ROOT, discover_labeled_images
from src.features.color import COLOR_CHANNELS, COLOR_HISTOGRAM_BINS, HSV_CHANNELS
from src.features.hog import HOG_BLOCK_NORM, HOG_CELLS_PER_BLOCK, HOG_ORIENTATIONS, HOG_PIXELS_PER_CELL, hog_visualization
from src.features.preprocessing import preprocess_image
from src.features.texture import LBP_BINS, LBP_METHOD, LBP_POINTS, LBP_RADIUS, lbp_map

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "reports" / "feature_diagnostics.png"


def color_histograms(rgb: np.ndarray, hsv: np.ndarray) -> tuple[list[np.ndarray], list[str], list[str]]:
    channels = []
    labels = []
    colors = []
    for space, array, names, plot_colors in (
        ("RGB", rgb, ("R", "G", "B"), ("tab:red", "tab:green", "tab:blue")),
        ("HSV", hsv, ("H", "S", "V"), ("darkviolet", "goldenrod", "dimgray")),
    ):
        for index, (name, plot_color) in enumerate(zip(names, plot_colors)):
            values, _ = np.histogram(array[:, :, index], bins=COLOR_HISTOGRAM_BINS, range=(0.0, 1.0))
            channels.append(values.astype(np.float32) / np.float32(array[:, :, index].size))
            labels.append(f"{space}-{name}")
            colors.append(plot_color)
    return channels, labels, colors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-count", type=int, default=3, help="Number of representative images to visualize (default: 3).")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH, help="Output PNG path.")
    args = parser.parse_args()
    if args.sample_count < 1:
        parser.error("--sample-count must be at least 1")

    all_records = discover_labeled_images(DEFAULT_IMAGE_ROOT)
    records = []
    used_labels = set()
    for record in all_records:
        if record.label not in used_labels:
            records.append(record)
            used_labels.add(record.label)
            if len(records) == args.sample_count:
                break
    if len(records) < args.sample_count:
        for record in all_records:
            if record not in records:
                records.append(record)
                if len(records) == args.sample_count:
                    break
    if len(records) < args.sample_count:
        raise SystemExit(f"Only {len(records)} labeled images found in {DEFAULT_IMAGE_ROOT}")

    fig, axes = plt.subplots(len(records), 4, figsize=(16, 4.4 * len(records)), squeeze=False)
    for row, record in enumerate(records):
        prepared = preprocess_image(record.path)
        original_axis, histogram_axis, lbp_axis, hog_axis = axes[row]

        original_axis.imshow(prepared.rgb)
        original_axis.set_title(f"{record.label}\n{record.path.name}")
        original_axis.axis("off")

        histograms, labels, colors = color_histograms(prepared.rgb_float, prepared.hsv)
        bin_centers = (np.arange(COLOR_HISTOGRAM_BINS, dtype=np.float32) + 0.5) / COLOR_HISTOGRAM_BINS
        for values, label, color in zip(histograms, labels, colors):
            histogram_axis.plot(bin_centers, values, marker="o", markersize=2.5, label=label, color=color)
        histogram_axis.set(title="RGB/HSV histograms", xlabel="Normalized channel value", ylabel="Pixel proportion")
        histogram_axis.set_xlim(0, 1)
        histogram_axis.legend(fontsize=7, ncol=2)
        histogram_axis.grid(alpha=0.2)

        lbp_axis.imshow(lbp_map(prepared), cmap="viridis", vmin=0, vmax=LBP_BINS - 1)
        lbp_axis.set_title(f"LBP codes ({LBP_METHOD}, P={LBP_POINTS}, R={LBP_RADIUS})")
        lbp_axis.axis("off")

        hog_axis.imshow(hog_visualization(prepared), cmap="gray")
        hog_axis.set_title(f"HOG ({HOG_ORIENTATIONS} orientations, {HOG_PIXELS_PER_CELL} cell, {HOG_CELLS_PER_BLOCK} block, {HOG_BLOCK_NORM})")
        hog_axis.axis("off")

    fig.suptitle("EcoSort AI — diagnostics des caractéristiques faites à la main", fontsize=15)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Images visualisées: {len(records)}")
    print(f"Figure enregistrée: {args.output}")


if __name__ == "__main__":
    main()
