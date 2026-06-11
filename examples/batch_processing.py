"""Batch processing example for Real-ESRGAN CPU."""

import time
from pathlib import Path

from app.inference import RealESRGANOpenVINO
from app.utils import download_model


def main() -> None:
    input_dir = Path("./images")
    output_dir = Path("./upscaled")
    output_dir.mkdir(exist_ok=True)

    model_path = download_model("real_esrgan_x4")
    model = RealESRGANOpenVINO(model_path=model_path, device="CPU", num_threads=4)

    image_files = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp"):
        image_files.extend(input_dir.glob(ext))

    print(f"Found {len(image_files)} images to process.\n")

    total_time = 0
    for img_file in image_files:
        out_file = output_dir / f"upscaled_{img_file.name}"
        start = time.time()
        model.upscale(img_file, output_path=out_file)
        elapsed = time.time() - start
        total_time += elapsed
        print(f"  {img_file.name} -> {out_file.name} ({elapsed:.2f}s)")

    print(f"\nProcessed {len(image_files)} images in {total_time:.2f}s")
    print(f"Average: {total_time / len(image_files):.2f}s per image")


if __name__ == "__main__":
    main()
