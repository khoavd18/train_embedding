# Experiment Record Template

One record per run. Keep it next to the run output or in the project's tracking tool.

```yaml
run_id: exp-000-baseline
date: YYYY-MM-DD
question: "Does a larger input size improve recall on small objects?"
change_from_parent: "imgsz 640 -> 960"     # exactly one change
parent_run: exp-000-baseline
code_commit: UNKNOWN
dataset:
  version: UNKNOWN          # tag or content hash
  split_files: UNKNOWN
framework: {name: UNKNOWN, version: UNKNOWN}
hardware: UNKNOWN
seed: 0
config_file: UNKNOWN         # the fully resolved config saved by the run
weights:
  init: UNKNOWN              # pretrained checkpoint name
  best: UNKNOWN              # path + sha256
validation_metrics:          # never test metrics here
  primary: null
  per_class: {}
duration_hours: null
conclusion: UNKNOWN          # kept / rejected, and why
evidence: NOT TESTED         # VERIFIED once metrics come from the run's own output
```
