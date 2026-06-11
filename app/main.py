"""CLI entry point for Real-ESRGAN CPU."""

import argparse
import sys
import time
from pathlib import Path

from app.inference import RealESRGANOpenVINO
from app.utils import DEFAULT_MODEL_DIR, download_model, list_models


def validate_model_path(model_path: Path) -> None:
    """Validate that the model path is correct and has required files.

    Args:
        model_path: Path to the OpenVINO XML model file.

    Raises:
        SystemExit: If validation fails.
    """
    if not model_path.exists():
        print(f"Error: Model file does not exist: {model_path}", file=sys.stderr)
        sys.exit(1)

    if model_path.suffix != ".xml":
        print(
            f"Error: Model file must be an OpenVINO XML file (.xml), got: {model_path.suffix}",
            file=sys.stderr,
        )
        sys.exit(1)

    bin_path = model_path.with_suffix(".bin")
    if not bin_path.exists():
        print(f"Error: Model binary file not found: {bin_path}", file=sys.stderr)
        print(
            "Hint: OpenVINO models require both .xml and .bin files.",
            file=sys.stderr,
        )
        sys.exit(1)


def resolve_model(model_name: str | None, model_dir: str | None) -> Path:
    """Resolve model path from --model-name or --model-dir.

    Args:
        model_name: Named model to download from HF (or use cached).
        model_dir: Directory containing OpenVINO model files.

    Returns:
        Path to the OpenVINO XML model file.
    """
    if model_name:
        dest = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        model_info_xml = dest / f"{model_name}_fp32.xml"
        model_info_bin = dest / f"{model_name}_fp32.bin"

        if model_info_xml.exists() and model_info_bin.exists():
            print(f"Using cached model: {model_info_xml}")
            return model_info_xml

        print(f"Model '{model_name}' not found locally, downloading...")
        return download_model(model_name, dest)

    dir_path = Path(model_dir)
    if not dir_path.is_dir():
        print(f"Error: Not a directory: {dir_path}", file=sys.stderr)
        sys.exit(1)

    xml_files = list(dir_path.glob("*.xml"))
    if not xml_files:
        print(f"Error: No .xml files found in: {dir_path}", file=sys.stderr)
        sys.exit(1)
    if len(xml_files) > 1:
        print(f"Error: Multiple .xml files found in {dir_path}:", file=sys.stderr)
        for f in xml_files:
            print(f"  - {f.name}", file=sys.stderr)
        print(
            "Hint: Use --model-name or place a single model in the directory.",
            file=sys.stderr,
        )
        sys.exit(1)
    return xml_files[0]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real-ESRGAN CPU - Image super-resolution using OpenVINO",
    )
    parser.add_argument("--input", "-i", required=True, help="Input image or directory")
    parser.add_argument("--output", "-o", required=True, help="Output image or directory")

    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument(
        "--model-name",
        "-m",
        choices=list_models(),
        help="Named model (downloads from HF if not cached)",
    )
    model_group.add_argument(
        "--model-dir",
        "-d",
        help="Directory containing OpenVINO model (.xml + .bin)",
    )

    parser.add_argument(
        "--device",
        default="CPU",
        help="Inference device (default: CPU)",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=256,
        help="Tile size for windowed inference. 0 disables tiling (default: 256)",
    )
    parser.add_argument(
        "--tile-pad",
        type=int,
        default=10,
        help="Overlap padding between tiles (default: 10)",
    )
    parser.add_argument("--batch", "-b", action="store_true", help="Enable batch processing")
    parser.add_argument("--threads", "-t", type=int, default=None, help="Number of CPU threads")

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"Error: Input path does not exist: {input_path}", file=sys.stderr)
        sys.exit(1)

    model_path = resolve_model(args.model_name, args.model_dir)
    validate_model_path(model_path)

    print(f"Loading model from: {model_path}")
    try:
        model = RealESRGANOpenVINO(
            model_path=model_path,
            device=args.device,
            tile_size=args.tile_size,
            tile_pad=args.tile_pad,
            num_threads=args.threads,
        )
    except Exception as e:
        print(f"Error: Failed to load model: {e}", file=sys.stderr)
        sys.exit(1)

    if args.batch and input_path.is_dir():
        output_path.mkdir(parents=True, exist_ok=True)
        image_files = list(input_path.glob("*.png")) + list(input_path.glob("*.jpg"))
        image_files += list(input_path.glob("*.jpeg")) + list(input_path.glob("*.bmp"))

        if not image_files:
            print(f"Error: No images found in directory: {input_path}", file=sys.stderr)
            sys.exit(1)

        for img_file in image_files:
            out_file = output_path / f"upscaled_{img_file.name}"
            start = time.time()
            model.upscale(img_file, output_path=out_file)
            elapsed = time.time() - start
            print(f"  {img_file.name} -> {out_file.name} ({elapsed:.2f}s)")

        print(f"Processed {len(image_files)} images.")
    else:
        start = time.time()
        result = model.upscale(input_path, output_path=output_path)
        elapsed = time.time() - start
        print(f"Output saved to: {output_path}")
        print(f"Output size: {result.size[0]}x{result.size[1]}")
        print(f"Time: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
