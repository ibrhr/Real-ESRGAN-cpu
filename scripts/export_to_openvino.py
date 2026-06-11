"""Export Real-ESRGAN PyTorch models to optimized OpenVINO IR format.

Supports multiple model architectures, precision options (FP32/FP16/INT8),
validation against PyTorch, and baking preprocessing into the IR.

The RRDBNet architecture is self-contained (no basicsr dependency required).
"""

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import openvino as ov

if TYPE_CHECKING:
    import torch

MODEL_CONFIGS: dict[str, dict] = {
    "real_esrgan_x4plus": {
        "num_block": 23,
        "num_feat": 64,
        "num_grow_ch": 32,
        "scale": 4,
        "url": (
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
        ),
    },
    "real_esrgan_x2plus": {
        "num_block": 23,
        "num_feat": 64,
        "num_grow_ch": 32,
        "scale": 2,
        "url": (
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
        ),
    },
    "real_esrgan_x4plus_anime_6B": {
        "num_block": 6,
        "num_feat": 64,
        "num_grow_ch": 32,
        "scale": 4,
        "url": (
            "https://github.com/xinntao/Real-ESRGAN/releases/download"
            "/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"
        ),
    },
}


def _build_rrdbnet(
    num_in_ch: int,
    num_out_ch: int,
    scale: int,
    num_feat: int,
    num_block: int,
    num_grow_ch: int,
) -> "torch.nn.Module":
    """Build an RRDBNet model (self-contained, no basicsr dependency).

    Architecture from:
    https://github.com/XPixelGroup/BasicSR/blob/master/basicsr/archs/rrdbnet_arch.py
    """
    import torch
    from torch import nn
    from torch.nn import functional as F  # noqa: N812

    class ResidualDenseBlock(nn.Module):
        def __init__(self, num_feat: int = 64, num_grow_ch: int = 32) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
            self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
            self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
            self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
            self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

            for m in [self.conv1, self.conv2, self.conv3, self.conv4, self.conv5]:
                nn.init.kaiming_normal_(m.weight, 0.2, "fan_in", "leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                m.weight.data *= 0.1

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            x1 = self.lrelu(self.conv1(x))
            x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
            x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
            x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
            x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
            return x5 * 0.2 + x

    class RRDB(nn.Module):
        def __init__(self, num_feat: int, num_grow_ch: int = 32) -> None:
            super().__init__()
            self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
            self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
            self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            out = self.rdb1(x)
            out = self.rdb2(out)
            out = self.rdb3(out)
            return out * 0.2 + x

    class RRDBNet(nn.Module):
        def __init__(
            self,
            num_in_ch: int,
            num_out_ch: int,
            scale: int = 4,
            num_feat: int = 64,
            num_block: int = 23,
            num_grow_ch: int = 32,
        ) -> None:
            super().__init__()
            self.scale = scale
            if scale == 2:
                num_in_ch = num_in_ch * 4
            elif scale == 1:
                num_in_ch = num_in_ch * 16
            self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
            self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
            self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            if self.scale == 2:
                feat = F.pixel_unshuffle(x, downscale_factor=2)
            elif self.scale == 1:
                feat = F.pixel_unshuffle(x, downscale_factor=4)
            else:
                feat = x
            feat = self.conv_first(feat)
            body_feat = self.conv_body(self.body(feat))
            feat = feat + body_feat
            feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
            feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
            out = self.conv_last(self.lrelu(self.conv_hr(feat)))
            return out

    return RRDBNet(
        num_in_ch=num_in_ch,
        num_out_ch=num_out_ch,
        scale=scale,
        num_feat=num_feat,
        num_block=num_block,
        num_grow_ch=num_grow_ch,
    )


def download_pytorch_model(url: str, cache_dir: Path) -> Path:
    """Download PyTorch model weights from URL with redirect support."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    filename = url.split("/")[-1]
    model_path = cache_dir / filename
    if model_path.exists():
        print(f"Using cached model: {model_path}")
        return model_path
    print(f"Downloading model from: {url}")
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": "Real-ESRGAN-CPU/0.1"})
    with urllib.request.urlopen(req) as response:
        total = int(response.headers.get("Content-Length", 0))
        downloaded = 0
        chunk_size = 1024 * 1024
        with open(str(model_path), "wb") as f:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded * 100 / total
                    mb = downloaded / (1024 * 1024)
                    print(f"\r  {mb:.1f} MB / {total / (1024 * 1024):.1f} MB ({pct:.0f}%)", end="")
    print(f"\nDownloaded to: {model_path}")
    return model_path


def load_pytorch_model(
    model_path: Path,
    config: dict,
) -> "torch.nn.Module":
    """Load PyTorch RRDBNet model with given architecture config."""
    import torch

    model = _build_rrdbnet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=config["num_feat"],
        num_block=config["num_block"],
        num_grow_ch=config["num_grow_ch"],
        scale=config["scale"],
    )
    state_dict = torch.load(str(model_path), map_location="cpu", weights_only=False)
    if "params_ema" in state_dict:
        state_dict = state_dict["params_ema"]
    elif "params" in state_dict:
        state_dict = state_dict["params"]
    elif "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def bake_preprocessing(ov_model: ov.Model) -> ov.Model:
    """Bake uint8 NHWC preprocessing into the OpenVINO IR.

    The exported model will accept uint8 NHWC images of shape (1, H, W, 3)
    and internally handle conversion to float32, normalization, and transpose.
    """
    ppp = ov.preprocess.PrePostProcessor(ov_model)
    ppp.input().tensor().set_element_type(ov.Type.u8)
    ppp.input().tensor().set_layout(ov.Layout("NHWC"))
    ppp.input().model().set_layout(ov.Layout("NCHW"))
    ppp.input().preprocess().convert_element_type(ov.Type.f32)
    ppp.input().preprocess().scale(255.0)
    ov_model = ppp.build()
    return ov_model


def export_model(
    model_name: str,
    output_dir: Path,
    precision: str = "fp32",
    input_size: int = 64,
    model_path: Path | None = None,
    bake_preprocess: bool = True,
) -> tuple[Path, Path]:
    """Export a Real-ESRGAN model to OpenVINO IR format.

    Args:
        model_name: Name of the model (must be in MODEL_CONFIGS).
        output_dir: Directory to save the exported model.
        precision: Export precision (fp32, fp16, int8).
        input_size: Input tile size for the dummy input during conversion.
        model_path: Optional path to pre-downloaded PyTorch model.
        bake_preprocess: Whether to bake preprocessing into the IR.

    Returns:
        Path to the exported OpenVINO XML model.
    """
    import torch

    config = MODEL_CONFIGS[model_name]
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{model_name}_{precision}.xml"

    print(f"Exporting: {model_name}")
    print(f"  Architecture: {config['num_block']} blocks, scale={config['scale']}x")
    print(f"  Precision: {precision}")
    print(f"  Input size: {input_size}x{input_size}")
    print(f"  Bake preprocessing: {bake_preprocess}")

    if model_path is None:
        model_path = download_pytorch_model(config["url"], output_dir / "pytorch_cache")

    print("Loading PyTorch model...")
    pt_model = load_pytorch_model(model_path, config)

    dummy_input = torch.randn(1, 3, input_size, input_size)
    print("Converting to OpenVINO IR...")
    dynamic_shape = ov.PartialShape([1, 3, ov.Dimension(-1), ov.Dimension(-1)])
    ov_model = ov.convert_model(
        pt_model,
        example_input=dummy_input,
        input=(dynamic_shape,),
    )

    if precision == "fp16":
        print("Applying FP16 weight compression...")
        import nncf

        ov_model = nncf.compress_weights(ov_model, mode=nncf.CompressWeightsMode.FP16)
    elif precision == "int8":
        print("Applying INT8 weight compression...")
        import nncf

        ov_model = nncf.compress_weights(
            ov_model,
            mode=nncf.CompressWeightsMode.INT8_SYM,
        )

    if bake_preprocess:
        print("Baking preprocessing into IR...")
        ov_model = bake_preprocessing(ov_model)

    ov.save_model(ov_model, str(output_path))
    print(f"Exported to: {output_path}")
    return output_path, model_path


def validate_export(
    model_name: str,
    ov_model_path: Path,
    model_path: Path,
    precision: str,
    input_size: int = 64,
) -> bool:
    """Validate exported model against PyTorch output."""
    import torch

    config = MODEL_CONFIGS[model_name]
    print("\nValidating exported model...")

    pt_model = load_pytorch_model(model_path, config)
    test_input = torch.rand(1, 3, input_size, input_size)

    with torch.no_grad():
        pt_output = pt_model(test_input).numpy()

    core = ov.Core()
    compiled = core.compile_model(str(ov_model_path), "CPU")

    input_type = compiled.input(0).get_element_type()
    if input_type == ov.Type.u8:
        test_uint8 = (test_input.numpy() * 255).clip(0, 255).astype(np.uint8)
        test_uint8 = np.transpose(test_uint8, (0, 2, 3, 1))
        ov_output = compiled([test_uint8])[compiled.output(0)]
    else:
        ov_output = compiled([test_input.numpy()])[compiled.output(0)]

    if precision == "fp32":
        atol, rtol = 5e-3, 5e-3
    elif precision == "fp16":
        atol, rtol = 5e-2, 5e-2
    else:
        atol, rtol = 0.1, 0.1

    max_diff = np.max(np.abs(pt_output - ov_output))
    mse = np.mean((pt_output - ov_output) ** 2)
    psnr = -10 * np.log10(mse) if mse > 0 else float("inf")
    passed = np.allclose(pt_output, ov_output, atol=atol, rtol=rtol)

    print(f"  Max absolute difference: {max_diff:.6f}")
    print(f"  PSNR: {psnr:.2f} dB")
    print(f"  Validation: {'PASSED' if passed else 'FAILED'}")
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Real-ESRGAN models to optimized OpenVINO IR",
    )
    parser.add_argument(
        "--model",
        "-m",
        required=True,
        choices=list(MODEL_CONFIGS.keys()),
        help="Model to export",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="models",
        help="Output directory (default: models)",
    )
    parser.add_argument(
        "--precision",
        "-p",
        default="fp32",
        choices=["fp32", "fp16", "int8"],
        help="Export precision (default: fp32)",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=64,
        help="Input tile size for conversion (default: 64)",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to pre-downloaded PyTorch model",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip validation after export",
    )
    parser.add_argument(
        "--no-bake-preprocess",
        action="store_true",
        help="Do not bake preprocessing into the IR",
    )

    args = parser.parse_args()

    try:
        import torch  # noqa: F401
    except ImportError:
        print("Error: PyTorch is required.", file=sys.stderr)
        print("Install with: pip install torch", file=sys.stderr)
        sys.exit(1)

    if args.precision in ("fp16", "int8"):
        try:
            import nncf  # noqa: F401
        except ImportError:
            print("Error: NNCF required for FP16/INT8.", file=sys.stderr)
            print("Install with: pip install nncf", file=sys.stderr)
            sys.exit(1)

    model_path = Path(args.model_path) if args.model_path else None
    bake_preprocess = not args.no_bake_preprocess

    ov_path, pt_path = export_model(
        model_name=args.model,
        output_dir=Path(args.output),
        precision=args.precision,
        input_size=args.input_size,
        model_path=model_path,
        bake_preprocess=bake_preprocess,
    )

    if not args.no_validate:
        validate_export(args.model, ov_path, pt_path, args.precision, args.input_size)

    print("\nExport complete!")
    print(f"  Model: {args.model}")
    print(f"  Precision: {args.precision}")
    print(f"  Output: {ov_path}")


if __name__ == "__main__":
    main()
