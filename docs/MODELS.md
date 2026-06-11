# Available Models

## Pre-Converted Models

All models are available on [Hugging Face Hub](https://huggingface.co/ibrahim07/Real-ESRGAN-OpenVINO).

### RealESRGAN_x4

- **Scale**: 4x
- **Architecture**: RRDBNet (23 blocks, 64 features)
- **Use case**: General purpose photo upscaling
- **Download**: `python scripts/download_models.py --model real_esrgan_x4`

### RealESRGAN_x2

- **Scale**: 2x
- **Architecture**: RRDBNet (23 blocks, 64 features)
- **Use case**: Fast upscaling with lower compute
- **Download**: `python scripts/download_models.py --model real_esrgan_x2`

### RealESRGAN_x4_anime

- **Scale**: 4x
- **Architecture**: RRDBNet (6 blocks, 64 features)
- **Use case**: Anime and cartoon image upscaling
- **Download**: `python scripts/download_models.py --model real_esrgan_x4_anime`

## Model Format

All models are exported to OpenVINO IR format:
- `.xml` file - Model architecture (network topology)
- `.bin` file - Model weights (binary data)

Both files are required and must be in the same directory.

## Custom Models

You can export your own Real-ESRGAN models using the export script. See [EXPORT.md](EXPORT.md) for details.

## Model Selection Guide

| Scenario | Recommended Model |
|----------|-------------------|
| General photos | `real_esrgan_x4` |
| Quick preview | `real_esrgan_x2` |
| Anime/manga | `real_esrgan_x4_anime` |
| Limited RAM | `real_esrgan_x2` |
| Maximum quality | `real_esrgan_x4` |
