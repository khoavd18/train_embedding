# Benchmarking Inference

## Method

1. Fix and state: device, driver/runtime versions, power mode, precision, input size, batch size, threads.
2. Warm up (for example 20–50 runs) before timing; the first runs include allocation and kernel selection.
3. Time enough iterations (for example 200+) and report p50, p95 and p99, not only the mean.
4. Measure separately: preprocessing, model, post-processing (NMS, decoding), and end-to-end including image decode and I/O.
5. For GPUs, synchronize before reading the clock so asynchronous work is included.
6. Throughput (images/s at a batch size) and latency (one image) answer different questions; report the one the use case needs.
7. Watch memory (peak RAM / VRAM) and, on edge devices, temperature throttling over a long run.

## Report table

```
Device | Runtime + version | Precision | Input | Batch | Pre ms | Model ms p50/p95 | Post ms | E2E ms p50/p95 | FPS | Peak mem | Metric
```

## Sketch (Python)

```python
import time
import statistics

def bench(run, inputs, warmup=30, iters=200, sync=lambda: None):
    for x in inputs[:warmup]:
        run(x)
    sync()
    times = []
    for i in range(iters):
        x = inputs[i % len(inputs)]
        t0 = time.perf_counter()
        run(x)
        sync()
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    pick = lambda q: times[min(len(times) - 1, int(q * len(times)))]
    return {"p50_ms": pick(0.50), "p95_ms": pick(0.95), "p99_ms": pick(0.99), "mean_ms": statistics.mean(times)}
```

Use real images of deployment size for end-to-end numbers; random tensors are fine for model-only timing.
