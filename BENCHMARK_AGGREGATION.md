# Benchmark Results - Aggregation Document

## Test Environment

### CPU: Intel Xeon Platinum 8581C (High-End Cloud Instance)

**CPU:** Intel(R) Xeon(R) Platinum 8581C @ 2.30GHz
- Cores: 8 physical cores, 16 threads
- Cache: 266 MB L3
- Architecture: Emerald Rapids (2024)
- Key Features: AVX-512, AMX (Advanced Matrix Extensions), AVX-VNNI
- Tier: Premium (expensive dedicated instance)

**OS:** Linux (cloud VM based on microcode 0xffffffff)

## Benchmark Commands

All benchmarks run with:
- 3 runs per image size
- Tile size: 256
- Comparison: OpenVINO FP32 vs PyTorch FP32

## Benchmark Results

### Model 1: real_esrgan_x4plus (4x upscaling, general photos)

```bash
uv run python benchmarks/benchmark.py \
  --model models/real_esrgan_x4plus_fp32.xml \
  --pytorch-compare \
  --pytorch-model models/pytorch_cache/RealESRGAN_x4plus.pth \
  --pytorch-config real_esrgan_x4plus \
  --runs 3 --markdown
```

**Results:**

| Input Size | Output Size | OpenVINO (s) | PyTorch (s) | Speedup | Peak Memory (MB) |
|------------|-------------|--------------|-------------|---------|------------------|
| 128x128 | 512x512 | 0.114 | 0.635 | **5.58x** | 9.9 |
| 256x256 | 1024x1024 | 0.391 | 3.673 | **9.39x** | 39.2 |
| 512x512 | 2048x2048 | 1.485 | 19.919 | **13.42x** | 57.9 |
| 1024x1024 | 4096x4096 | 5.955 | 79.385 | **13.33x** | 96.2 |

### Model 2: real_esrgan_x2plus (2x upscaling, general photos)

```bash
uv run python benchmarks/benchmark.py \
  --model models/real_esrgan_x2plus_fp32.xml \
  --pytorch-compare \
  --pytorch-model models/pytorch_cache/RealESRGAN_x2plus.pth \
  --pytorch-config real_esrgan_x2plus \
  --runs 3 --markdown
```

**Results:**

| Input Size | Output Size | OpenVINO (s) | PyTorch (s) | Speedup | Peak Memory (MB) |
|------------|-------------|--------------|-------------|---------|------------------|
| 128x128 | 256x256 | 0.051 | 0.193 | **3.81x** | 2.6 |
| 256x256 | 512x512 | 0.111 | 0.682 | **6.13x** | 9.9 |
| 512x512 | 1024x1024 | 0.405 | 3.604 | **8.89x** | 15.2 |
| 1024x1024 | 2048x2048 | 1.618 | 21.174 | **13.09x** | 26.5 |

### Model 3: real_esrgan_x4plus_anime_6B (4x upscaling, anime/illustrations)

```bash
uv run python benchmarks/benchmark.py \
  --model models/real_esrgan_x4plus_anime_6B_fp32.xml \
  --pytorch-compare \
  --pytorch-model models/pytorch_cache/RealESRGAN_x4plus_anime_6B.pth \
  --pytorch-config real_esrgan_x4plus_anime_6B \
  --runs 3 --markdown
```

**Results:**

| Input Size | Output Size | OpenVINO (s) | PyTorch (s) | Speedup | Peak Memory (MB) |
|------------|-------------|--------------|-------------|---------|------------------|
| 128x128 | 512x512 | 0.047 | 0.243 | **5.15x** | 6.9 |
| 256x256 | 1024x1024 | 0.154 | 1.287 | **8.35x** | 27.2 |
| 512x512 | 2048x2048 | 0.583 | 6.617 | **11.34x** | 45.9 |
| 1024x1024 | 4096x4096 | 2.341 | 26.366 | **11.26x** | 84.2 |

## Summary Table (To Be Filled)

| Model | Input Size | OpenVINO (s) | PyTorch (s) | Speedup |
|-------|------------|--------------|-------------|---------|
| x4plus | 128x128 | - | - | - |
| x4plus | 256x256 | - | - | - |
| x4plus | 512x512 | - | - | - |
| x4plus | 1024x1024 | - | - | - |
| x2plus | 128x128 | - | - | - |
| x2plus | 256x256 | - | - | - |
| x2plus | 512x512 | - | - | - |
| x2plus | 1024x1024 | - | - | - |
| anime_6B | 128x128 | - | - | - |
| anime_6B | 256x256 | - | - | - |
| anime_6B | 512x512 | - | - | - |
| anime_6B | 1024x1024 | - | - | - |

## Key Observations

- [ ] Expected: OpenVINO should show significant speedup on Xeon Platinum 8581C due to AVX-512 and AMX support
- [ ] Compare with previous benchmarks on Intel i7-8550U (2017 laptop CPU)
- [ ] Memory usage patterns across different models and image sizes
- [ ] Scalability: How performance scales with input size

## Next Steps

After collecting all results:
1. Update README.md with comprehensive benchmark section
2. Add comparison table showing all 3 models
3. Include performance analysis and recommendations
4. Document optimal settings for this CPU architecture
