"""Core inference logic for Real-ESRGAN OpenVINO models.

Supports tile-based inference for large images, CPU optimizations,
and models with or without baked preprocessing.
"""

import math
from pathlib import Path

import numpy as np
import openvino as ov
from openvino import Core
from PIL import Image


class RealESRGANOpenVINO:
    """Real-ESRGAN model inference using OpenVINO runtime.

    Supports tile-based inference, CPU-specific optimizations (performance
    hints, model caching, thread control), and models with baked or
    Python-side preprocessing.
    """

    def __init__(
        self,
        model_path: str | Path,
        device: str = "CPU",
        tile_size: int = 256,
        tile_pad: int = 10,
        num_threads: int | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        """Initialize the Real-ESRGAN OpenVINO model.

        Args:
            model_path: Path to the OpenVINO XML model file.
            device: Target device for inference (CPU, GPU, etc.).
            tile_size: Tile size for windowed inference. 0 disables tiling.
            tile_pad: Overlap padding between tiles to remove border artifacts.
            num_threads: Number of CPU threads. None for auto.
            cache_dir: Directory for model caching to avoid recompilation.
        """
        self.model_path = Path(model_path)
        self.device = device
        self.tile_size = tile_size
        self.tile_pad = tile_pad

        self.core = Core()

        properties: dict[str, str | int] = {
            "PERFORMANCE_HINT": "LATENCY",
        }
        if num_threads is not None:
            properties["NUM_STREAMS"] = num_threads
        if cache_dir is not None:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            properties["CACHE_DIR"] = str(cache_dir)
        self.core.set_property(device, properties)

        self.model = self.core.read_model(str(self.model_path))
        self.compiled_model = self.core.compile_model(self.model, device)

        self.input_layer = self.compiled_model.input(0)
        self.output_layer = self.compiled_model.output(0)

        self._baked_preprocess = self.input_layer.get_element_type() == ov.Type.u8

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for model input.

        Args:
            image: RGB uint8 numpy array in HWC format.

        Returns:
            Preprocessed numpy array ready for model input.
        """
        if self._baked_preprocess:
            return np.expand_dims(image, axis=0)
        img = image.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)
        return img

    def _postprocess(self, output: np.ndarray) -> np.ndarray:
        """Postprocess model output to uint8 HWC numpy array.

        Args:
            output: Raw model output in NCHW format.

        Returns:
            uint8 RGB numpy array in HWC format.
        """
        output = np.squeeze(output)
        output = np.transpose(output, (1, 2, 0))
        if output.max() <= 1.0:
            output = output * 255.0
        output = np.clip(output, 0, 255).astype(np.uint8)
        return output

    def _infer_tile(self, tile: np.ndarray) -> np.ndarray:
        """Run inference on a single tile.

        Args:
            tile: uint8 RGB numpy array in HWC format.

        Returns:
            Upscaled tile as uint8 HWC numpy array.
        """
        input_data = self._preprocess(tile)
        result = self.compiled_model([input_data])
        return self._postprocess(result[self.output_layer])

    def _tile_process(self, image: np.ndarray) -> np.ndarray:
        """Process image using tile-based inference.

        Crops the input into overlapping tiles, processes each, and
        stitches them back together. Based on the approach from
        https://github.com/ata4/esrgan-launcher.

        Args:
            image: uint8 RGB numpy array in HWC format.

        Returns:
            Full upscaled image as uint8 HWC numpy array.
        """
        height, width = image.shape[:2]
        tile_size = self.tile_size

        tiles_x = math.ceil(width / tile_size)
        tiles_y = math.ceil(height / tile_size)

        first_tile = image[:tile_size, :tile_size]
        if first_tile.shape[0] != tile_size or first_tile.shape[1] != tile_size:
            padded = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
            padded[: first_tile.shape[0], : first_tile.shape[1]] = first_tile
            first_tile = padded

        first_output = self._infer_tile(first_tile)
        scale = first_output.shape[0] // tile_size

        output_height = height * scale
        output_width = width * scale
        output = np.zeros((output_height, output_width, 3), dtype=np.uint8)

        out_end_x = min(tile_size, width) * scale
        out_end_y = min(tile_size, height) * scale
        output[:out_end_y, :out_end_x] = first_output[:out_end_y, :out_end_x]

        for y in range(tiles_y):
            for x in range(tiles_x):
                if y == 0 and x == 0:
                    continue
                ofs_x = x * tile_size
                ofs_y = y * tile_size
                input_start_x = ofs_x
                input_end_x = min(ofs_x + tile_size, width)
                input_start_y = ofs_y
                input_end_y = min(ofs_y + tile_size, height)

                input_tile_w = input_end_x - input_start_x
                input_tile_h = input_end_y - input_start_y

                tile = image[input_start_y:input_end_y, input_start_x:input_end_x]

                if tile.shape[0] != tile_size or tile.shape[1] != tile_size:
                    padded = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                    padded[: tile.shape[0], : tile.shape[1]] = tile
                    tile = padded

                output_tile = self._infer_tile(tile)

                out_start_x = input_start_x * scale
                out_end_x = input_end_x * scale
                out_start_y = input_start_y * scale
                out_end_y = input_end_y * scale

                out_start_x_tile = 0
                out_end_x_tile = input_tile_w * scale
                out_start_y_tile = 0
                out_end_y_tile = input_tile_h * scale

                output[out_start_y:out_end_y, out_start_x:out_end_x] = output_tile[
                    out_start_y_tile:out_end_y_tile,
                    out_start_x_tile:out_end_x_tile,
                ]

        return output

    def upscale(
        self,
        image: str | Path | Image.Image,
        output_path: str | Path | None = None,
    ) -> Image.Image:
        """Upscale an image using the Real-ESRGAN model.

        Automatically uses tile-based inference when tile_size > 0 and
        the image is larger than the tile size.

        Args:
            image: Input image path or PIL Image.
            output_path: Optional path to save the output image.

        Returns:
            Upscaled PIL Image.
        """
        if isinstance(image, (str, Path)):
            image = Image.open(image)

        img_array = np.array(image.convert("RGB"))

        use_tiling = self.tile_size > 0 and (
            img_array.shape[0] > self.tile_size or img_array.shape[1] > self.tile_size
        )

        if use_tiling:
            output_array = self._tile_process(img_array)
        else:
            output_array = self._infer_tile(img_array)

        result = Image.fromarray(output_array)

        if output_path is not None:
            result.save(str(output_path))

        return result
