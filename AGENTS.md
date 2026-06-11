# Real-ESRGAN CPU - Agent Context

## Project Overview
Real-ESRGAN CPU is an open-source project that provides optimized versions of Real-ESRGAN models for Intel CPUs using OpenVINO. The project includes export scripts, pre-converted models, usage guides, and benchmarks.

## Project Structure
```
Real-ESRGAN-cpu/
├── app/                    # Main application package
│   ├── __init__.py
│   ├── main.py            # CLI entry point
│   ├── inference.py       # Core inference logic
│   └── utils.py           # Utility functions
├── scripts/               # Export and conversion scripts
│   ├── export_to_openvino.py
│   └── download_models.py
├── benchmarks/            # Performance benchmarks
│   ├── benchmark.py
│   └── results/
├── examples/              # Usage examples
│   ├── basic_usage.py
│   └── batch_processing.py
├── docs/                  # Documentation
│   ├── USAGE.md
│   ├── BENCHMARKS.md
│   └── MODELS.md
├── tests/                 # Test suite
│   ├── __init__.py
│   └── test_inference.py
├── pyproject.toml         # Project configuration
├── AGENTS.md             # This file
└── README.md             # Project documentation
```

## Key Technologies
- **OpenVINO**: Intel's inference optimization toolkit
- **Real-ESRGAN**: Super-resolution model architecture
- **Python 3.13+**: Minimum Python version
- **uv**: Package manager (recommended)

## Common Tasks

### Installation
```bash
uv sync
```

### Running Inference
```bash
python -m app.main --input image.png --output upscaled.png
```

### Exporting Models
```bash
python scripts/export_to_openvino.py
```

### Running Benchmarks
```bash
python benchmarks/benchmark.py
```

### Running Tests
```bash
pytest tests/
```

## Code Style
- Use type hints for all function signatures
- Follow PEP 8 with 100 character line limit
- Use f-strings for string formatting
- Keep functions focused and under 50 lines when possible

## Model Repository
Models are hosted on Hugging Face: `ibrahim07/Real-ESRGAN-OpenVINO`

## Development Guidelines
- Always test with multiple image sizes and scales
- Document performance characteristics
- Include CPU-specific optimizations
- Provide clear error messages for users
