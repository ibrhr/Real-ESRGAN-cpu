"""Utility functions for Real-ESRGAN CPU."""

from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "ibrhr/Real-ESRGAN-OpenVINO"
DEFAULT_MODEL_DIR = Path("models")

MODELS: dict[str, dict] = {
    "real_esrgan_x4plus": {
        "xml_file": "real_esrgan_x4plus_fp32.xml",
        "bin_file": "real_esrgan_x4plus_fp32.bin",
        "scale": 4,
        "num_block": 23,
        "description": "General purpose 4x upscaler (23 RRDB blocks)",
    },
    "real_esrgan_x2plus": {
        "xml_file": "real_esrgan_x2plus_fp32.xml",
        "bin_file": "real_esrgan_x2plus_fp32.bin",
        "scale": 2,
        "num_block": 23,
        "description": "General purpose 2x upscaler (23 RRDB blocks)",
    },
    "real_esrgan_x4plus_anime_6B": {
        "xml_file": "real_esrgan_x4plus_anime_6B_fp32.xml",
        "bin_file": "real_esrgan_x4plus_anime_6B_fp32.bin",
        "scale": 4,
        "num_block": 6,
        "description": "Anime/illustration 4x upscaler (6 RRDB blocks)",
    },
}


def download_model(
    model_name: str,
    model_dir: str | Path | None = None,
) -> Path:
    """Download a pre-converted OpenVINO model from Hugging Face Hub.

    Downloads both .xml and .bin files directly into the model directory.

    Args:
        model_name: Name of the model to download.
        model_dir: Directory to save files (default: ./models).

    Returns:
        Path to the downloaded model XML file.

    Raises:
        ValueError: If model_name is not recognized.
    """
    if model_name not in MODELS:
        available = ", ".join(MODELS.keys())
        raise ValueError(f"Unknown model '{model_name}'. Available: {available}")

    model_info = MODELS[model_name]
    dest = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
    dest.mkdir(parents=True, exist_ok=True)

    for filename in (model_info["xml_file"], model_info["bin_file"]):
        filepath = dest / filename
        if filepath.exists():
            print(f"  Already exists: {filepath}")
            continue
        print(f"  Downloading {filename}...")
        hf_hub_download(
            repo_id=REPO_ID,
            filename=f"models/{filename}",
            local_dir=str(dest),
        )
        # hf_hub_download creates dest/models/filename, move to dest/filename
        downloaded = dest / "models" / filename
        if downloaded.exists():
            downloaded.rename(filepath)

    return dest / model_info["xml_file"]


def list_models() -> list[str]:
    """List all available pre-converted models.

    Returns:
        List of available model names.
    """
    return list(MODELS.keys())


def get_model_info(model_name: str) -> dict:
    """Get metadata for a model.

    Args:
        model_name: Name of the model.

    Returns:
        Dictionary with model metadata.

    Raises:
        ValueError: If model_name is not recognized.
    """
    if model_name not in MODELS:
        available = ", ".join(MODELS.keys())
        raise ValueError(f"Unknown model '{model_name}'. Available: {available}")
    return MODELS[model_name]
