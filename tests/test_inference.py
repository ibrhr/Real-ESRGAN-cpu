"""Tests for the inference module."""

import numpy as np
import pytest
from PIL import Image

from app.inference import RealESRGANOpenVINO


@pytest.fixture
def sample_image() -> Image.Image:
    """Create a sample test image."""
    return Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8))


@pytest.fixture
def large_image() -> Image.Image:
    """Create a large test image that requires tiling."""
    return Image.fromarray(np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8))


class TestRealESRGANOpenVINO:
    """Tests for RealESRGANOpenVINO class."""

    def test_preprocess_no_bake(self, sample_image: Image.Image) -> None:
        """Test image preprocessing without baked preprocessing."""
        model = RealESRGANOpenVINO.__new__(RealESRGANOpenVINO)
        model._baked_preprocess = False
        img_array = np.array(sample_image)
        result = model._preprocess(img_array)
        assert result.shape == (1, 3, 64, 64)
        assert result.dtype == np.float32
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_preprocess_baked(self, sample_image: Image.Image) -> None:
        """Test image preprocessing with baked preprocessing."""
        model = RealESRGANOpenVINO.__new__(RealESRGANOpenVINO)
        model._baked_preprocess = True
        img_array = np.array(sample_image)
        result = model._preprocess(img_array)
        assert result.shape == (1, 64, 64, 3)
        assert result.dtype == np.uint8

    def test_postprocess(self) -> None:
        """Test output postprocessing."""
        model = RealESRGANOpenVINO.__new__(RealESRGANOpenVINO)
        fake_output = np.random.rand(1, 3, 256, 256).astype(np.float32)
        result = model._postprocess(fake_output)
        assert result.shape == (256, 256, 3)
        assert result.dtype == np.uint8
        assert result.min() >= 0
        assert result.max() <= 255

    def test_postprocess_uint8_range(self) -> None:
        """Test postprocessing with output already in 0-255 range."""
        model = RealESRGANOpenVINO.__new__(RealESRGANOpenVINO)
        fake_output = np.random.rand(1, 3, 128, 128).astype(np.float32) * 255
        result = model._postprocess(fake_output)
        assert result.shape == (128, 128, 3)
        assert result.dtype == np.uint8

    def test_tile_process_logic(self) -> None:
        """Test tile processing logic without actual model."""
        model = RealESRGANOpenVINO.__new__(RealESRGANOpenVINO)
        model.scale = 4
        model.tile_size = 64
        model.tile_pad = 10
        model._baked_preprocess = True

        def mock_infer(tile: np.ndarray) -> np.ndarray:
            h, w = tile.shape[:2]
            return np.zeros((h * 4, w * 4, 3), dtype=np.uint8)

        model._infer_tile = mock_infer

        test_image = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
        result = model._tile_process(test_image)

        assert result.shape == (512, 512, 3)
        assert result.dtype == np.uint8

    def test_tile_process_small_image(self) -> None:
        """Test tile processing with image smaller than tile size."""
        model = RealESRGANOpenVINO.__new__(RealESRGANOpenVINO)
        model.scale = 4
        model.tile_size = 64
        model.tile_pad = 10
        model._baked_preprocess = True

        def mock_infer(tile: np.ndarray) -> np.ndarray:
            h, w = tile.shape[:2]
            return np.zeros((h * 4, w * 4, 3), dtype=np.uint8)

        model._infer_tile = mock_infer

        test_image = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
        result = model._tile_process(test_image)

        assert result.shape == (128, 128, 3)
        assert result.dtype == np.uint8
