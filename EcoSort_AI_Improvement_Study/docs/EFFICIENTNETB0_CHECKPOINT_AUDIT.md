# EfficientNetB0 checkpoint audit

**Audit scope:** file integrity and static metadata only. TensorFlow and Keras are unavailable in the project virtual environment, so the checkpoint was not loaded. No model operation was performed.

## Summary

| Audit item | Status | Finding |
|---|---|---|
| Primary checkpoint exists | **VERIFIED** | The specified file exists. |
| File size | **VERIFIED** | 26,165,460 bytes (about 24.95 MiB). |
| SHA-256 | **VERIFIED** | `52b329a4b34ffa87bd9662012b06898708271770a79f7a5f99f51a181955962c`. |
| Backup-manifest hash matches file | **VERIFIED** | The declared `checkpoint_sha256` matches the computed digest. This verifies file identity against that metadata entry, not model structure. |
| TensorFlow/Keras availability | **VERIFIED** | Neither `tensorflow` nor `keras` is installed/discoverable in the project environment; no version is available to report. |
| Inference-mode checkpoint load | **BLOCKED** | TensorFlow/Keras is unavailable. No install was attempted. |
| Actual model architecture/name | **NOT VERIFIED** | The backup manifest labels it EfficientNetB0; the checkpoint structure was not loaded. |
| Actual input shape | **NOT VERIFIED** | The project configuration expects 224 × 224 × 3, but the checkpoint tensor was not inspected. |
| Actual input dtype | **NOT VERIFIED** | The checkpoint input tensor was not inspected. |
| Actual output shape | **NOT VERIFIED** | The output tensor was not inspected. |
| Actual number of output classes | **NOT VERIFIED** | Configuration declares nine classes; checkpoint output structure was not inspected. |
| Layer names and types | **NOT VERIFIED** | No layer inventory was available without loading the model. |
| EfficientNetB0 backbone presence | **NOT VERIFIED** | Architecture is named in metadata only. |
| Classification head | **NOT VERIFIED** | The documented factory describes a nine-unit softmax head, but the checkpoint head was not inspected. |
| Preprocessing/Rescaling layers | **NOT VERIFIED** | No model layers were inspected. |
| `include_preprocessing` value | **NOT VERIFIED** | The available source explicitly leaves this unresolved. |
| Structural consistency with a nine-class model | **NOT VERIFIED** | Metadata and configuration describe nine classes, but the checkpoint structure was not inspected. |
| Inference readiness | **NOT READY** | Internal structure, preprocessing and class-index compatibility remain unknown. |

## Integrity and metadata inspected

The primary file at `deep_learning/fine_tuning/efficientnetb0/efficientnetb0_finetuned_best.keras` is present. Its SHA-256 agrees with `deep_learning/fine_tuning/efficientnetb0/backup_manifest.json`, which labels the experiment DL3.6.1 and names the architecture EfficientNetB0. Those are metadata claims; they do not independently prove the contents of the checkpoint.

The class configuration in `configs/class_names.json` contains nine labels in this order: Cardboard, Food Organics, Glass, Metal, Miscellaneous Trash, Paper, Plastic, Textile Trash, Vegetation. `configs/project_config.json` declares the Deep Learning input as 224 × 224 × 3 and records the TensorFlow/Keras and checkpoint-compatibility limitations. The approved preprocessing specification declares 224 × 224 RGB with architecture-specific preprocessing.

The source in `src/ecosort_improvement/deep_learning/models.py` describes EfficientNetB0 with a 224 × 224 × 3 input, nine output units, Global Average Pooling, Dropout 0.30 and a softmax Dense head. The factory uses `weights=None` and constructs an uncompiled architecture; it does not load this checkpoint. Its EfficientNetB0 `include_preprocessing` setting is `None` because the notebook does not establish the value.

`src/ecosort_improvement/deep_learning/preprocessing.py` documents the `dl2_comparison` profile as bilinear resize to 224 × 224 with antialiasing and raw float32 values in [0, 255]. It also states that EfficientNetB0 preprocessing behavior depends on the Keras constructor default and that the TensorFlow version is not pinned. This describes the documented input path; it does not establish that the saved checkpoint uses a compatible preprocessing layer.

## Structural inspection not completed

TensorFlow/Keras discovery returned no installed package for either import name. Therefore the checkpoint was not opened as a Keras model. The following remain **NOT VERIFIED**: actual model architecture/name; input tensor shape and dtype; output tensor shape and class count; layer names and types; presence and exact form of the EfficientNetB0 backbone; classification-head layers; preprocessing or Rescaling layers; and the stored output-index-to-class mapping.

The nine-class project configuration and the backup manifest’s EfficientNetB0 label are consistent as declarations, but this is not a structural verification. In particular, input/output shapes alone would not establish preprocessing or class-index compatibility.

## Access and action record

- Read the checkpoint bytes only to obtain its size and SHA-256; it was not loaded as a model.
- Inspected `backup_manifest.json`, `configs/class_names.json`, `configs/project_config.json`, `reports/preprocessing_specification_v1_1_approved.json`, and the relevant source declarations in `deep_learning/models.py` and `deep_learning/preprocessing.py`.
- Did not inspect validation metrics or predictions, datasets, images, manifests, splits, feature caches, historical test data, external-test images, or model internals.
- Did not install packages, modify the checkpoint, train, fine-tune, predict, evaluate, or run notebook cells.

## Decision

# NOT READY FOR INFERENCE

The file’s integrity digest is verified, but the model structure, preprocessing behavior and class-index compatibility are not. Do not use this checkpoint for inference until those properties can be checked in an environment with a compatible TensorFlow/Keras runtime and without using prohibited data.
