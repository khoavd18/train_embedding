# Dataset Audit Checklist

## Format detection

| Evidence in the project | Format | Coordinates |
|---|---|---|
| `data.yaml` with `names`, `labels/**/*.txt`, lines `cls cx cy w h` | YOLO detection | normalized 0–1, box centre + size |
| YOLO lines with more than 5 values (`cls x1 y1 x2 y2 ...`) | YOLO segmentation | normalized polygon points |
| One JSON with `images`, `annotations`, `categories` | COCO | absolute pixels, `bbox = [x, y, w, h]` from top-left |
| One `.xml` per image with `<object><bndbox>` | Pascal VOC | absolute pixels, `xmin ymin xmax ymax` |
| `train/<class>/*.jpg` | Classification folders | none |
| `.png` masks next to images | Semantic segmentation | pixel value = class id (check the palette) |

Category ids differ by format: COCO ids often start at 1 and can have gaps, YOLO ids start at 0 and are contiguous. A conversion that keeps the ids unchanged silently shifts every class.

## Checks per format

**YOLO**: field count; numeric values; `0 ≤ value ≤ 1`; `w, h > 0`; `cx ± w/2` and `cy ± h/2` inside `[0, 1]`; class id `< len(names)`; one label file per image with the same stem; same `names` order in every config.

**COCO**: unique `images.id` and `annotations.id`; every `annotation.image_id` exists; every `category_id` exists; `bbox` inside `width × height`; `area > 0`; `iscrowd` handling understood by the evaluator.

**VOC**: `xmin < xmax ≤ width`, `ymin < ymax ≤ height`; `<size>` matches the real image; `difficult` and `truncated` flags and how the evaluator treats them.

**Images**: decodable; channel count (grayscale / RGB / RGBA); EXIF orientation (a phone photo may be stored rotated, and the boxes may refer to the rotated or unrotated view); size distribution. These need an image library (Pillow, OpenCV) and are not covered by `audit_cv_dataset.py`.

## Distribution snippets (Python, read-only)

```python
from collections import Counter
from pathlib import Path

def yolo_instances(label_dir: str) -> Counter:
    c = Counter()
    for p in Path(label_dir).rglob("*.txt"):
        for line in p.read_text().splitlines():
            if line.strip():
                c[int(line.split()[0])] += 1
    return c

# box-size buckets on a 640 px reference (COCO uses absolute area: small < 32², medium < 96²)
def size_bucket(w_norm: float, h_norm: float, ref: int = 640) -> str:
    area = (w_norm * ref) * (h_norm * ref)
    return "small" if area < 32 ** 2 else "medium" if area < 96 ** 2 else "large"
```

## Report template

```
Dataset: <name> version <hash or tag>   Format: <detected>   Task: <task>
Class map: <id: name, ...>  (source: <file>)

Split    Images  Labeled  Empty  Instances  Per class
train    ...
val      ...
test     ...

Findings (ranked by impact)
1. <finding> — <count> of <denominator> — examples: <paths> — impact: <why it matters>

Leakage: exact duplicates <n>; near-duplicates <checked? method>; group split <yes/no, group key>
Not checked: <list>
Open questions for the data owner: <list>
```
