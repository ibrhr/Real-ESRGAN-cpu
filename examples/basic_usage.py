"""Basic usage example for Real-ESRGAN CPU."""

from app.inference import RealESRGANOpenVINO
from app.utils import download_model


def main() -> None:
    model_path = download_model("real_esrgan_x4")

    model = RealESRGANOpenVINO(model_path=model_path, device="CPU")

    result = model.upscale("input.png", output_path="output.png")
    print(f"Upscaled image size: {result.size[0]}x{result.size[1]}")


if __name__ == "__main__":
    main()
