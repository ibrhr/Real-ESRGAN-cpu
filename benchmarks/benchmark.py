"""Performance benchmarks for Real-ESRGAN OpenVINO models."""

import argparse
import time
import tracemalloc
from pathlib import Path

import numpy as np
from PIL import Image

from app.inference import RealESRGANOpenVINO


def benchmark_single(
    model: RealESRGANOpenVINO,
    image_size: tuple[int, int],
    num_runs: int = 5,
    warmup: int = 2,
) -> dict:
    """Benchmark model on a single image size.

    Args:
        model: The RealESRGANOpenVINO model instance.
        image_size: Tuple of (width, height).
        num_runs: Number of timed runs.
        warmup: Number of warmup runs.

    Returns:
        Dictionary with benchmark results.
    """
    w, h = image_size
    test_image = Image.fromarray(np.random.randint(0, 255, (h, w, 3), dtype=np.uint8))

    for _ in range(warmup):
        model.upscale(test_image)

    times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        result = model.upscale(test_image)
        elapsed = time.perf_counter() - start
        times.append(elapsed)

    output_size = (result.size[0], result.size[1])

    return {
        "input_size": f"{w}x{h}",
        "output_size": f"{output_size[0]}x{output_size[1]}",
        "mean_time": np.mean(times),
        "std_time": np.std(times),
        "min_time": np.min(times),
        "max_time": np.max(times),
    }


def benchmark_with_memory(
    model: RealESRGANOpenVINO,
    image_size: tuple[int, int],
    num_runs: int = 3,
) -> dict:
    """Benchmark with memory tracking.

    Args:
        model: The RealESRGANOpenVINO model instance.
        image_size: Tuple of (width, height).
        num_runs: Number of timed runs.

    Returns:
        Dictionary with benchmark results including memory usage.
    """
    w, h = image_size
    test_image = Image.fromarray(np.random.randint(0, 255, (h, w, 3), dtype=np.uint8))

    tracemalloc.start()
    times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        result = model.upscale(test_image)
        elapsed = time.perf_counter() - start
        times.append(elapsed)

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    output_size = (result.size[0], result.size[1])

    return {
        "input_size": f"{w}x{h}",
        "output_size": f"{output_size[0]}x{output_size[1]}",
        "mean_time": np.mean(times),
        "std_time": np.std(times),
        "min_time": np.min(times),
        "max_time": np.max(times),
        "peak_memory_mb": peak / (1024 * 1024),
    }


def benchmark_pytorch(
    model_path: Path,
    config: dict,
    image_size: tuple[int, int],
    num_runs: int = 3,
) -> dict:
    """Benchmark PyTorch model for comparison.

    Args:
        model_path: Path to PyTorch model weights.
        config: Model configuration dict.
        image_size: Tuple of (width, height).
        num_runs: Number of timed runs.

    Returns:
        Dictionary with benchmark results.
    """
    try:
        import torch
    except ImportError:
        print("Error: PyTorch is not installed. Install with: uv sync --extra export")
        raise SystemExit(1)

    from scripts.export_to_openvino import load_pytorch_model

    w, h = image_size
    test_image = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    test_tensor = torch.from_numpy(test_image).permute(2, 0, 1).unsqueeze(0).float() / 255.0

    model = load_pytorch_model(model_path, config)
    model.eval()

    with torch.no_grad():
        for _ in range(2):
            _ = model(test_tensor)

        times = []
        for _ in range(num_runs):
            start = time.perf_counter()
            output = model(test_tensor)
            elapsed = time.perf_counter() - start
            times.append(elapsed)

    output_shape = output.shape
    output_size = (output_shape[3], output_shape[2])

    return {
        "input_size": f"{w}x{h}",
        "output_size": f"{output_size[0]}x{output_size[1]}",
        "mean_time": np.mean(times),
        "std_time": np.std(times),
        "min_time": np.min(times),
        "max_time": np.max(times),
    }


def print_markdown_table(results: list[dict], model_name: str, device: str) -> None:
    """Print results as a markdown table."""
    print(f"\n## Benchmark Results: {model_name} on {device}\n")
    print(
        "| Input Size | Output Size | Mean (s) | Std (s) | Min (s) | Max (s) | Peak Memory (MB) |"
    )
    print(
        "|------------|-------------|----------|---------|---------|---------|------------------|"
    )
    for r in results:
        mem = f"{r.get('peak_memory_mb', 0):.1f}"
        print(
            f"| {r['input_size']} | {r['output_size']} | "
            f"{r['mean_time']:.3f} | {r['std_time']:.3f} | "
            f"{r['min_time']:.3f} | {r['max_time']:.3f} | {mem} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Real-ESRGAN OpenVINO")
    parser.add_argument("--model", "-m", required=True, help="Path to OpenVINO model XML")
    parser.add_argument("--device", "-d", default="CPU", help="Inference device")
    parser.add_argument("--runs", "-r", type=int, default=3, help="Number of benchmark runs")
    parser.add_argument("--output", "-o", default=None, help="Save results to file")
    parser.add_argument(
        "--tile-size",
        type=int,
        default=256,
        help="Tile size for windowed inference (default: 256)",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Output results as markdown table",
    )
    parser.add_argument(
        "--pytorch-compare",
        action="store_true",
        help="Also benchmark PyTorch model for comparison (requires: uv sync --extra export)",
    )
    parser.add_argument(
        "--pytorch-model",
        help="Path to PyTorch model for comparison",
    )
    parser.add_argument(
        "--pytorch-config",
        help="PyTorch model config (e.g., real_esrgan_x4plus)",
    )

    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: Model not found: {model_path}")
        return

    model = RealESRGANOpenVINO(
        model_path=model_path,
        device=args.device,
        tile_size=args.tile_size,
    )

    image_sizes = [
        (128, 128),
        (256, 256),
        (512, 512),
        (1024, 1024),
    ]

    print(f"\nBenchmarking OpenVINO model on {args.device} with {args.runs} runs per size:")
    print(f"  Model: {model_path.name}")
    print(f"  Tile size: {args.tile_size}\n")

    header = (
        f"{'Input Size':<15} {'Output Size':<15} {'Mean (s)':<12} "
        f"{'Std (s)':<12} {'Min (s)':<12} {'Max (s)':<12}"
    )
    print(header)
    print("-" * 78)

    results = []
    for size in image_sizes:
        result = benchmark_with_memory(model, size, num_runs=args.runs)
        results.append(result)
        print(
            f"{result['input_size']:<15} {result['output_size']:<15} "
            f"{result['mean_time']:<12.3f} {result['std_time']:<12.3f} "
            f"{result['min_time']:<12.3f} {result['max_time']:<12.3f}"
        )

    if args.markdown:
        print_markdown_table(results, model_path.stem, args.device)

    if args.pytorch_compare and args.pytorch_model and args.pytorch_config:
        # Check if PyTorch is available
        try:
            import torch  # noqa: F401
        except ImportError:
            print("\nWarning: PyTorch is not installed. Skipping PyTorch comparison.")
            print("Install with: uv sync --extra export")
            args.pytorch_compare = False

    if args.pytorch_compare and args.pytorch_model and args.pytorch_config:
        from scripts.export_to_openvino import MODEL_CONFIGS

        print(f"\n\nBenchmarking PyTorch baseline with {args.runs} runs per size:")
        print(f"  Model: {args.pytorch_model}")
        print(f"  Config: {args.pytorch_config}\n")

        print(header)
        print("-" * 78)

        pt_results = []
        config = MODEL_CONFIGS[args.pytorch_config]
        for size in image_sizes:
            result = benchmark_pytorch(
                Path(args.pytorch_model),
                config,
                size,
                num_runs=args.runs,
            )
            pt_results.append(result)
            print(
                f"{result['input_size']:<15} {result['output_size']:<15} "
                f"{result['mean_time']:<12.3f} {result['std_time']:<12.3f} "
                f"{result['min_time']:<12.3f} {result['max_time']:<12.3f}"
            )

        print("\n\n## Comparison: OpenVINO vs PyTorch\n")
        print("| Input Size | OpenVINO (s) | PyTorch (s) | Speedup |")
        print("|------------|--------------|-------------|---------|")
        for ov_r, pt_r in zip(results, pt_results):
            speedup = pt_r["mean_time"] / ov_r["mean_time"]
            print(
                f"| {ov_r['input_size']} | {ov_r['mean_time']:.3f} | "
                f"{pt_r['mean_time']:.3f} | {speedup:.2f}x |"
            )

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write("input_size,output_size,mean_time,std_time,min_time,max_time,peak_memory_mb\n")
            for r in results:
                f.write(
                    f"{r['input_size']},{r['output_size']},"
                    f"{r['mean_time']:.4f},{r['std_time']:.4f},"
                    f"{r['min_time']:.4f},{r['max_time']:.4f},"
                    f"{r.get('peak_memory_mb', 0):.1f}\n"
                )
        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
