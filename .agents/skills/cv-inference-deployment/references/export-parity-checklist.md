# Export Parity Checklist

## Record

```yaml
source: {framework: UNKNOWN, version: UNKNOWN, weights_sha256: UNKNOWN}
export:
  format: UNKNOWN            # onnx | engine | openvino | tflite | coreml | torchscript
  runtime_version: UNKNOWN
  input: {shape: [1, 3, 640, 640], layout: NCHW, dtype: float32, color: RGB, range: "0-1"}
  dynamic_axes: false
  precision: fp32            # fp32 | fp16 | int8
  nms: outside_graph         # inside_graph | outside_graph
  command: UNKNOWN
reference_images: UNKNOWN    # list of validation image ids, never test
tolerance: {max_abs_raw: UNKNOWN, metric_drop: UNKNOWN}
```

## Level 1: raw outputs

Run the original and the exported model on the same preprocessed tensor. Compare shapes, then `max(abs(a - b))` and the relative difference. FP32 exports typically agree closely; FP16 and INT8 differ more. If shapes or orders differ, the decoding code must be checked before anything else.

## Level 2: decoded predictions

Apply the same post-processing. Match boxes by IoU, then compare count of detections, score differences, and class agreement per image. Look at the images with the largest disagreement.

## Level 3: metric

Re-run the evaluator on the validation split through the deployed path (including its own preprocessing). Report the metric change overall and per class, with the same evaluator version.

## Preprocessing mismatches to check

| Mismatch | Symptom |
|---|---|
| BGR vs RGB | Colour-dependent classes collapse (for example ripeness) |
| Stretch resize vs letterbox | Boxes shifted or scaled on non-square images |
| Padding colour or position | Small offset in boxes near borders |
| Normalization (0–1 vs 0–255 vs mean/std) | Very low or nonsense scores |
| NCHW vs NHWC | Garbage outputs, sometimes no error |
| EXIF orientation ignored | Rotated phone photos fail |
| Different interpolation | Small metric drift |
| Box coordinates not mapped back to original size | Boxes in the wrong place |

## INT8 calibration

- Calibration images: a few hundred representative training or validation images covering lighting, sizes and classes.
- Never calibrate on test.
- Compare per-class metrics; quantization often hurts small or rare classes first.

## Pitfalls seen in practice

| Pitfall | Symptom | Fix |
|---|---|---|
| Newer PyTorch defaults `torch.onnx.export` to the dynamo exporter | Node names change (no `/model.N/...` prefixes), some ops emitted with attributes the target opset does not accept, ONNX Runtime refuses to load | Pass `dynamo=False` (TorchScript exporter) when the framework does not; record the exporter in the export record |
| INT8 quantization of a YOLO-style detection head | Boxes (pixels, 0–imgsz) and class scores (0–1) share one output tensor; one INT8 scale for both destroys the scores | Keep the head's decode, DFL and concat nodes in FP32 (`nodes_to_exclude`); quantize its convolutions |
| Calibration images taken from the validation split | INT8 looks better on val than it will in use | Calibrate on training images; evaluate on val |
| Exporter writes next to the weights | `best.onnx` appears in the project's model folder | Copy the weights into the run folder first and export there |
| Comparing INT8 with the PyTorch score | Differences include preprocessing, not only quantization | Measure the INT8 drop against the FP32 export of the same graph |
