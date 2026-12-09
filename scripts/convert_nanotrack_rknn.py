"""Convert NanoTrack's simplified ONNX models to RK3588 FP16 RKNN models."""

import argparse
from pathlib import Path

from rknn.api import RKNN


def convert(source: Path, output: Path, inputs: dict[str, list[int]]) -> None:
    """Compile and export a model with fixed input dimensions."""
    rknn = RKNN()
    try:
        if rknn.config(target_platform="rk3588") != 0:
            raise RuntimeError("Could not configure the RK3588 compiler")
        if (
            rknn.load_onnx(
                model=str(source),
                inputs=list(inputs),
                input_size_list=list(inputs.values()),
            )
            != 0
        ):
            raise RuntimeError(f"Could not import {source}")
        if rknn.build(do_quantization=False) != 0:
            raise RuntimeError(f"Could not compile {source}")
        if rknn.export_rknn(str(output)) != 0:
            raise RuntimeError(f"Could not export {output}")
    finally:
        rknn.release()


def main() -> None:
    """Convert separate static template and search models and the shared head."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx-dir", type=Path, default=Path("models"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/rknn"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    backbone = args.onnx_dir / "nanotrack_backbone_sim.onnx"
    for name, size in (("template", 127), ("search", 255)):
        convert(
            backbone,
            args.output_dir / f"{name}.rknn",
            {"input": [1, 3, size, size]},
        )
    convert(
        args.onnx_dir / "nanotrack_head_sim.onnx",
        args.output_dir / "head.rknn",
        {"input1": [1, 96, 8, 8], "input2": [1, 96, 16, 16]},
    )


if __name__ == "__main__":
    main()
