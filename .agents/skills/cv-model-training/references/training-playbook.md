# Training Playbook

## Stack detection

| Evidence | Framework | Where settings live |
|---|---|---|
| `ultralytics` in requirements, `YOLO(...)`, `data.yaml` | Ultralytics YOLO | train arguments or a `.yaml` override; `runs/` output |
| `torchvision.models`, custom `Dataset` | torchvision | Python training loop |
| `timm.create_model` | timm | script arguments or config |
| `detectron2`, `cfg.merge_from_file` | Detectron2 | YAML config + overrides |
| `mmdet`, `configs/*.py` with `_base_` | MMDetection | Python config inheritance |
| `tf.keras`, `keras` | Keras | `model.fit` arguments |

Read the installed version before using options; argument names change between releases.

## Diagnosis

| Symptom | Likely causes | Check first |
|---|---|---|
| Cannot overfit 10–20 images | Wrong class ids, empty or shifted labels, wrong coordinate format, broken preprocessing | Draw ground-truth boxes on augmented training images |
| Train good, val poor and diverging | Overfitting, train/val domain gap, leakage in reverse (val harder) | Curves, dataset audit, more data or stronger safe augmentation |
| Both poor and flat | Underfitting, learning rate too low, model too small, image too small for the objects | Box-size distribution vs input size, learning-rate range |
| NaN or exploding loss | Learning rate too high, invalid boxes (zero size), mixed-precision overflow | Validate labels, lower LR, check warmup |
| Metric jumps between epochs | Tiny validation set, unstable LR | Validation support counts, LR schedule |
| One class near zero | Too few instances, confusion with a similar class, inconsistent labels | Per-class counts and confusion matrix |
| Small objects missed | Input size too small, aggressive downscaling | Larger input size or tiling; anchor/stride suitability |

## Augmentations and label safety

| Augmentation | Safe when | Unsafe when |
|---|---|---|
| Horizontal flip | Left/right does not change the class | Text, arrows, handedness |
| Vertical flip / rotation 90° | Top-down imagery, microscopy | Gravity-dependent scenes |
| Hue / saturation / colour jitter | Colour is not part of the class definition | Ripeness, defects, colour-coded classes; keep it small or off |
| Brightness / contrast | Lighting varies in deployment | Brightness itself is the signal |
| Random crop / mosaic / scale | Objects remain mostly visible | Crops that cut objects so labels no longer apply; check the framework's minimum-visibility setting |
| Blur / noise / JPEG | Deployment camera is low quality | Fine texture is the signal |

Visualize a batch of augmented training images with their labels before any long run.

## Class imbalance

1. Measure: instances and images per class per split.
2. Prefer more data for the rare class, or relabelling, over tricks.
3. Then: oversampling images containing the rare class, class-weighted or focal loss, per-class thresholds at inference.
4. Judge the effect by per-class recall and precision, never by the overall mean only.

## Order of iteration

Data and labels → input size → model size → training length and LR schedule → augmentation strength → imbalance handling → ensembles or test-time augmentation (only if latency allows).
