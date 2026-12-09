# Simplifying the NanoTrack ONNX models

ONNX simplification rewrites a model graph to remove redundant operations and
make it easier for ONNX Runtime and other inference engines to execute. It does
not quantize the model or change its weights.

The project already contains the prepared models:

```text
models/nanotrack_backbone_sim.onnx
models/nanotrack_head_sim.onnx
```

The corresponding unsimplified models are kept for comparison:

```text
models/nanotrack_backbone.onnx
models/nanotrack_head.onnx
```

## Install the preparation tools

The application only needs NumPy, OpenCV, and ONNX Runtime. Install the two
extra packages only when preparing models:

```bash
uv add --dev onnx onnxsim
```

## Simplify a model

For a regular fixed-shape ONNX model, the `onnxsim` command is enough:

```bash
uv run onnxsim models/nanotrack_head.onnx /tmp/nanotrack_head_sim.onnx
```

The NanoTrack backbone needs one additional step. Its graph is fully
convolutional, but the original metadata describes only the 255x255 input and
16x16 output. NanoTrack also uses a 127x127 template that produces an 8x8
feature map. Set those spatial dimensions to symbolic names before running the
simplifier.

This example prepares the project backbone and head:

```python
from pathlib import Path

import onnx
from onnxsim import simplify


def simplify_model(input_path: Path, output_path: Path) -> None:
    """Simplify one ONNX model and validate the resulting graph."""
    model = onnx.load(input_path)
    if input_path.name == "nanotrack_backbone.onnx":
        for value, names in (
            (model.graph.input[0], ("height", "width")),
            (model.graph.output[0], ("feature_h", "feature_w")),
        ):
            for dimension, name in zip(
                value.type.tensor_type.shape.dim[2:], names
            ):
                dimension.dim_param = name

    simplified, valid = simplify(model)
    if not valid:
        raise RuntimeError(f"Simplifier validation failed for {input_path}")
    onnx.checker.check_model(simplified)
    onnx.save(simplified, output_path)


simplify_model(
    Path("models/nanotrack_backbone.onnx"),
    Path("/tmp/nanotrack_backbone_sim.onnx"),
)
simplify_model(
    Path("models/nanotrack_head.onnx"),
    Path("/tmp/nanotrack_head_sim.onnx"),
)
```

The project’s prepared files were successfully simplified and their hashes are
recorded in [`models/provenance.json`](../models/provenance.json). The prepared
backbone records the change as `dynamic spatial metadata + simplification`.
The prepared head records `simplification`.

The simplifier validates both graphs successfully. Exact output bytes, and
therefore SHA-256 hashes, can differ between ONNX and ONNX Simplifier versions.
The hashes in `provenance.json` belong to the repository’s original preparation
environment.

Use the `_sim.onnx` files for normal inference. Keep the unsimplified files when
you need to compare graphs or reproduce the original export.

