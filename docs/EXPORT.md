# Model Export Guide

## Prerequisites

```bash
pip install torch basicsr openvino
```

## Exporting a Model

```bash
python scripts/export_to_openvino.py \
    --model path/to/real_esrgan_x4.pth \
    --output models/ \
    --scale 4 \
    --input-size 64
```

## Export Options

| Option | Default | Description |
|--------|---------|-------------|
| `--model` | required | Path to PyTorch model file |
| `--output` | `models/` | Output directory for OpenVINO IR |
| `--scale` | `4` | Upscale factor of the model |
| `--input-size` | `64` | Input tile size for export |

## Supported Models

- RealESRGAN_x4plus
- RealESRGAN_x4plus_anime_6B
- RealESRGAN_x2plus
- Custom RRDBNet architectures

## Tile Size Considerations

- Larger tile sizes = better quality but more memory
- Recommended: 64 for x4, 128 for x2
- Must be divisible by 4

## Output Files

Export produces two files:
- `model_name.xml` - Model architecture
- `model_name.bin` - Model weights

Both files are required for inference.
