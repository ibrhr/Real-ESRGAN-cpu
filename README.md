# Real-ESRGAN CPU

Optimized Real-ESRGAN models for Intel CPUs using OpenVINO inference engine.

**Up to 13x faster** than PyTorch for the same accuracy while using less memory.

## Features

- **Highly Optimized**: Leverages Intel OpenVINO with AVX-512 and AMX instructions for maximum CPU performance
- **Pre-Converted Models**: Ready-to-use OpenVINO IR format models on [Hugging Face](https://huggingface.co/ibrhr/Real-ESRGAN-OpenVINO)
- **Auto-Download**: Models download automatically to `./models/` on first use
- **Tiling Support**: Process large images with configurable tile size
- **Export Scripts**: Tools to convert your own Real-ESRGAN models to OpenVINO

## Installation

```bash
# Clone the repository
git clone https://github.com/ibrhr/Real-ESRGAN-cpu.git
cd Real-ESRGAN-cpu

# Install dependencies (uv recommended)
uv sync
```

## Quick Start

### Using a named model (auto-downloads to ./models/)

```bash
# Upscale with x4plus model (downloads automatically on first run)
python -m app.main --input image.png --output upscaled.png --model-name real_esrgan_x4plus

# Available models:
#   real_esrgan_x4plus         - 4x upscaling, general photos
#   real_esrgan_x2plus         - 2x upscaling, general photos
#   real_esrgan_x4plus_anime_6B - 4x upscaling, anime/illustrations
```

### Using a local model directory

```bash
# Point to a directory containing .xml and .bin files
python -m app.main --input image.png --output upscaled.png --model-dir ./models
```

### Download models manually

```bash
# Download all models to ./models/
python scripts/download_models.py

# Download a specific model
python scripts/download_models.py --model real_esrgan_x4plus
```

### Export your own model

```bash
# Export to OpenVINO IR format
python scripts/export_to_openvino.py --model real_esrgan_x4plus --output ./models

# Export with FP16 precision (smaller, faster on supported CPUs)
python scripts/export_to_openvino.py --model real_esrgan_x4plus --output ./models --precision fp16
```

## CLI Usage

```bash
python -m app.main --input <path> --output <path> (--model-name <name> | --model-dir <dir>) [options]
```

**Required (choose one):**
- `--model-name`, `-m`: Named model (auto-downloads to `./models/`)
  - `real_esrgan_x4plus` - 4x upscaling, general photos
  - `real_esrgan_x2plus` - 2x upscaling, general photos
  - `real_esrgan_x4plus_anime_6B` - 4x upscaling, anime/illustrations
- `--model-dir`, `-d`: Directory containing OpenVINO model (.xml + .bin)

**Options:**
- `--input`, `-i`: Input image or directory (required)
- `--output`, `-o`: Output image or directory (required)
- `--device`: Inference device (default: CPU)
- `--tile-size`: Tile size for windowed inference, 0 disables (default: 256)
- `--tile-pad`: Overlap padding between tiles (default: 10)
- `--batch`, `-b`: Enable batch processing for directories
- `--threads`, `-t`: Number of CPU threads

**Examples:**

```bash
# Basic upscaling with auto-download
python -m app.main -i photo.png -o upscaled.png -m real_esrgan_x4plus

# Batch processing with local model
python -m app.main -i ./photos/ -o ./upscaled/ -d ./models --batch

# Custom tile size for large images
python -m app.main -i large.png -o upscaled.png -m real_esrgan_x4plus --tile-size 512
```

## Python API

```python
from app.inference import RealESRGANOpenVINO
from app.utils import download_model
from pathlib import Path

# Option 1: Download and use named model (saves to ./models/)
model_path = download_model("real_esrgan_x4plus")
model = RealESRGANOpenVINO(model_path=model_path)

# Option 2: Use local model
model = RealESRGANOpenVINO(model_path=Path("models/real_esrgan_x4plus_fp32.xml"))

# Upscale
result = model.upscale("input.png", output_path="output.png")
```

## Available Models

| Model | Scale | Parameters | Use Case | HF Link |
|-------|-------|------------|----------|---------|
| `real_esrgan_x4plus` | 4x | 16.7M | General photos | [Download](https://huggingface.co/ibrhr/Real-ESRGAN-OpenVINO) |
| `real_esrgan_x2plus` | 2x | 16.7M | General photos (2x) | [Download](https://huggingface.co/ibrhr/Real-ESRGAN-OpenVINO) |
| `real_esrgan_x4plus_anime_6B` | 4x | 5.9M | Anime/illustrations | [Download](https://huggingface.co/ibrhr/Real-ESRGAN-OpenVINO) |

Models are hosted on [Hugging Face](https://huggingface.co/ibrhr/Real-ESRGAN-OpenVINO) and auto-download to `./models/` on first use.

## Performance

This implementation is up to **13x faster** than PyTorch for the same accuracy. The speedup increases with image size, making it especially efficient for large images.

### Benchmark

For reference, here's the time required to upscale images using different implementations:

* [PyTorch](https://pytorch.org/) - Standard PyTorch inference
* [OpenVINO](https://docs.openvino.ai/) - Optimized for Intel CPUs

### x4plus model on Intel Xeon Platinum 8581C

| Input Size | Output Size | PyTorch (s) | OpenVINO (s) | Speedup | Memory |
|------------|-------------|-------------|--------------|---------|--------|
| 128x128 | 512x512 | 0.635 | 0.114 | **5.58x** | 9.9 MB |
| 256x256 | 1024x1024 | 3.673 | 0.391 | **9.39x** | 39.2 MB |
| 512x512 | 2048x2048 | 19.919 | 1.485 | **13.42x** | 57.9 MB |
| 1024x1024 | 4096x4096 | 79.385 | 5.955 | **13.33x** | 96.2 MB |

### x2plus model on Intel Xeon Platinum 8581C

| Input Size | Output Size | PyTorch (s) | OpenVINO (s) | Speedup | Memory |
|------------|-------------|-------------|--------------|---------|--------|
| 128x128 | 256x256 | 0.193 | 0.051 | **3.81x** | 2.6 MB |
| 256x256 | 512x512 | 0.682 | 0.111 | **6.13x** | 9.9 MB |
| 512x512 | 1024x1024 | 3.604 | 0.405 | **8.89x** | 15.2 MB |
| 1024x1024 | 2048x2048 | 21.174 | 1.618 | **13.09x** | 26.5 MB |

### x4plus_anime_6B model on Intel Xeon Platinum 8581C

| Input Size | Output Size | PyTorch (s) | OpenVINO (s) | Speedup | Memory |
|------------|-------------|-------------|--------------|---------|--------|
| 128x128 | 512x512 | 0.243 | 0.047 | **5.15x** | 6.9 MB |
| 256x256 | 1024x1024 | 1.287 | 0.154 | **8.35x** | 27.2 MB |
| 512x512 | 2048x2048 | 6.617 | 0.583 | **11.34x** | 45.9 MB |
| 1024x1024 | 4096x4096 | 26.366 | 2.341 | **11.26x** | 84.2 MB |

*Benchmarks executed on Intel Xeon Platinum 8581C (8 cores, 16 threads, AVX-512, AMX).*

## Project Structure

```
Real-ESRGAN-cpu/
├── app/                    # Main package
│   ├── main.py            # CLI entry point
│   ├── inference.py       # Inference engine with tiling
│   └── utils.py           # Model download utilities
├── scripts/
│   ├── export_to_openvino.py  # Export PyTorch -> OpenVINO
│   └── download_models.py     # Download pre-converted models
├── benchmarks/
│   └── benchmark.py       # Performance benchmarks
├── tests/                 # Test suite
└── models/                # Downloaded/exported models
```

## License

Apache 2.0

## Acknowledgments

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) - Original model
- [OpenVINO](https://github.com/openvinotoolkit/openvino) - Intel's inference toolkit

## Citation

```bibtex
@software{real_esrgan_cpu,
  author = {Ibrahim},
  title = {Real-ESRGAN CPU: Optimized Super-Resolution for Intel CPUs},
  url = {https://github.com/ibrhr/Real-ESRGAN-cpu},
  year = {2026}
}
```
