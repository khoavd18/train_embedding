# Agent Instructions

<!-- BEGIN data-analyst-skills-library: managed by skills_manager.py, do not edit inside this block -->
## Agent Skills (library-managed)

Installed from `data-analyst-skills` 1.7.1. Skill files under `.agents/skills/<name>/` are owned by the skills library manager. Do not edit them in place; `verify` reports any local change and `update` refuses to overwrite it.

Roles installed: `ai-engineer-cv`.

Precedence: project-specific rules in this file and project documentation (verified definitions, data sources, stack conventions, metrics, deployment rules) override the generic guidance in these skills. Security and privacy rules always apply. Skills use `UNKNOWN` placeholders and detect the project's stack instead of assuming one. Keep real project facts in project files (for example `docs/analytics/` or `docs/ml/`), never in the skill files.

Core rules for every skill: label claims VERIFIED, INFERRED, ASSUMED, UNKNOWN or NOT TESTED; never invent business rules, thresholds or results; never put secrets in code or logs; ask before destructive or irreversible actions.

| Skill | Use for |
|---|---|
| `cv-dataset-engineer` | Audit, prepare and split image datasets for computer vision (object detection, image classification, segmentation) |
| `cv-inference-deployment` | Export, optimize and deploy computer vision models for inference, and prove the deployed model still matches the trained one |
| `cv-model-training` | Train, retrain, fine-tune and debug computer vision models and detectors (object detection, image classification, segmentation) in whatever framework the project already uses, such as Ultralytics YOLO, torchvision, timm, Detectron2, MMDetection or Keras |
| `ml-model-evaluation` | Evaluate, compare and report trained machine learning models for computer vision (detection, classification, segmentation) and tabular classification or regression |
<!-- END data-analyst-skills-library -->

## Project conventions

- Use `train.py` and `evaluate_checkpoint.py` as the server entry points. Implementation modules live in `sku_embedding/`.
- Keep `cropped_dataset`, `gallery` and `valid` read-only. Pass their parent via `--data-root` or use the individual split options.
- Shared root `lookalike_groups.json` and `keyword_labels.json` are intentionally tracked. Keep private brand/lighting labels, images, checkpoints and runs outside the public Git repository. Resolve overrides with `--config-dir` and existing per-file options.
- New training runs default to 320 pixels. Evaluate each checkpoint at the image size stored with it. Rebuild gallery embeddings and their brand index for a new deployed checkpoint.
- Check preflight on a small labeled sample before a training change. When testing the evaluator, report the gallery and query coverage, checkpoint size, and lighting or brand scope used.
