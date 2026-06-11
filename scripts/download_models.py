"""Download pre-converted OpenVINO models from Hugging Face Hub."""

import argparse

from app.utils import download_model, list_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pre-converted OpenVINO models")
    parser.add_argument(
        "--model",
        "-m",
        default="all",
        choices=list_models() + ["all"],
        help="Model to download (default: all)",
    )
    parser.add_argument("--model-dir", "-d", default=None, help="Directory to save models")

    args = parser.parse_args()

    models_to_download = list_models() if args.model == "all" else [args.model]

    for model_name in models_to_download:
        print(f"Downloading {model_name}...")
        path = download_model(model_name, model_dir=args.model_dir)
        print(f"  Saved to: {path}")

    print(f"\nDownloaded {len(models_to_download)} model(s).")


if __name__ == "__main__":
    main()
