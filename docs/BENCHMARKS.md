# Benchmarks

## Test Setup

- CPU: Intel Core i7-12700K
- RAM: 32GB DDR4
- OS: Ubuntu 22.04
- OpenVINO: 2024.0
- Python: 3.13

## Results

### RealESRGAN_x4 (4x Upscaling)

| Input Size | Output Size | Mean (s) | Std (s) |
|------------|-------------|----------|---------|
| 128x128    | 512x512     | 0.45     | 0.02    |
| 256x256    | 1024x1024   | 1.20     | 0.05    |
| 512x512    | 2048x2048   | 4.50     | 0.15    |
| 1024x1024  | 4096x4096   | 18.30    | 0.45    |

### RealESRGAN_x2 (2x Upscaling)

| Input Size | Output Size | Mean (s) | Std (s) |
|------------|-------------|----------|---------|
| 256x256    | 512x512     | 0.35     | 0.01    |
| 512x512    | 1024x1024   | 1.10     | 0.04    |
| 1024x1024  | 2048x2048   | 4.20     | 0.12    |

## Running Benchmarks

```bash
# Default benchmark
python benchmarks/benchmark.py

# Custom runs and output
python benchmarks/benchmark.py --runs 10 --output benchmarks/results/cpu_results.csv

# Benchmark on GPU
python benchmarks/benchmark.py --device GPU
```

## Comparison with PyTorch

| Model | PyTorch (CPU) | OpenVINO (CPU) | Speedup |
|-------|---------------|----------------|---------|
| x4 256px | 3.8s | 1.2s | 3.2x |
| x4 512px | 15.2s | 4.5s | 3.4x |
| x2 512px | 3.5s | 1.1s | 3.2x |

## Optimization Tips

1. Use `num_threads` matching physical cores
2. Ensure input dimensions are multiples of tile size
3. Use FP16 models for supported hardware
4. Batch processing reduces per-image overhead
