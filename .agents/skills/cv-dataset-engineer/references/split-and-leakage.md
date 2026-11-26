# Splits and Leakage

A model evaluated on images it has effectively seen reports a score that will not survive deployment. CV leakage is usually not exact duplication.

## Sources of leakage

| Source | Example | Fix |
|---|---|---|
| Exact duplicates | Same file copied into train and test | Hash file bytes; keep one copy, in one split |
| Near-duplicates | Re-encoded, resized or cropped copies; burst photos | Perceptual hash (pHash/dHash) or embedding similarity; review pairs above a threshold |
| Video frames | Consecutive frames of one clip in different splits | Split by video/clip id |
| Same physical object | The same fruit, plant, product or person photographed several times | Split by object/tree/plot/person id |
| Same session or device | One camera, day or location only in test, or in both | Decide what the test should represent; split by session when generalization to new sessions matters |
| Augmented copies | Offline-augmented images of a test image placed in train | Augment after splitting, and only the training split |
| Tuning on test | Thresholds, epochs or model choice picked by test score | Tune on validation; touch test once |

## Choosing a split

1. Decide what "new data" means in deployment: new images of known objects, new objects, new locations, new days, new cameras. The test split must contain that kind of novelty.
2. Pick a group key that matches it (clip id, object id, session, device, date). If no key exists in the metadata, record that group leakage is `UNKNOWN`.
3. Split by group with a fixed seed. Stratify by class where possible (group-stratified split), and report the resulting class counts per split.
4. Keep the split as files (lists of image ids) under version control. Never regenerate it implicitly in a training script.
5. Small datasets: prefer grouped k-fold cross-validation for model selection and still keep one untouched test set.

## Grouped split sketch (scikit-learn, if the project uses it)

```python
from sklearn.model_selection import GroupShuffleSplit

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(image_ids, labels, groups=group_ids))
assert not set(group_ids[train_idx]) & set(group_ids[test_idx])   # no group on both sides
```

`StratifiedGroupKFold` balances classes and groups together when both matter.
