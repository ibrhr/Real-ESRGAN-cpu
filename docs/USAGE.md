# Usage Guide

## Installation

```bash
# Using uv (recommended)
uv sync

# Using pip
pip install -e .
```

## Downloading Models

```bash
# Download all models
python scripts/download_models.py

# Download a specific model
python scripts/download_models.py --model real_esrgan_x4
```

## Python API

### Basic Usage

```python
from app import RealESRGANOpenVINO
from app.utils import download_model

model_path = download_model("real_esrgan_x4")
model = RealESRGANOpenVINO(model_path=model_path)

result = model.upscale("input.png", output_path="output.png")
```

### Custom Device and Threads

```python
model = RealESRGANOpenVINO(
    model_path="models/real_esrgan_x4.xml",
    device="CPU",
    num_threads=8,
)
```

### Working with PIL Images

```python
from PIL import Image

image = Image.open("input.png")
result = model.upscale(image)
result.save("output.png")
```

## CLI Usage

```bash
# Basic upscaling
python -m app.main --input image.png --output upscaled.png

# Specify model
python -m app.main --input image.png --output upscaled.png --model real_esrgan_x4

# Batch processing
python -m app.main --input ./images/ --output ./upscaled/ --batch

# Use GPU
python -m app.main --input image.png --output upscaled.png --device GPU

# Set thread count
python -m app.main --input image.png --output upscaled.png --threads 8
```

## Available Models

| Model | Scale | Use Case |
|-------|-------|----------|
| `real_esrgan_x4` | 4x | General purpose |
| `real_esrgan_x2` | 2x | Fast upscaling |
| `real_esrgan_x4_anime` | 4x | Anime/cartoon images |

## Tips

- For best quality, use input images that are multiples of the tile size
- Use `num_threads` matching your CPU's physical core count
- For batch processing, the model is loaded once and reused
- First inference is slower due to model compilation warmup
