# Real-ESRGAN CPU

Optimized Real-ESRGAN models for Intel CPUs using OpenVINO inference engine.

## Features

- **CPU-Optimized**: Leverages Intel OpenVINO for fast inference on CPUs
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

Tested on Intel i7-8550U (4 cores, 8 threads, 2017 laptop CPU).

### OpenVINO vs PyTorch (x2plus model)

| Input Size | Output Size | OpenVINO (s) | PyTorch (s) | Speedup |
|------------|-------------|--------------|-------------|---------|
| 128x128 | 256x256 | 1.27 | 1.43 | 1.13x |
| 256x256 | 512x512 | 5.47 | 5.88 | 1.08x |
| 512x512 | 1024x1024 | 21.35 | 30.42 | 1.42x |
| 1024x1024 | 2048x2048 | 88.72 | 133.82 | 1.51x |

*Note: Performance varies by CPU. Modern Intel CPUs (12th gen+) with AVX-512 will show better speedups.*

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
