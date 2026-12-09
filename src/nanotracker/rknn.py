"""NanoTrack inference on a Rockchip RK3588 NPU."""

from pathlib import Path

import numpy as np


class NanoTrackRKNN:
    """Load the template backbone, search backbone, and head with RKNNLite."""

    def __init__(self, model_dir: Path) -> None:
        from rknnlite.api import RKNNLite

        self._models = {}
        try:
            for name in ("template", "search", "head"):
                model = RKNNLite()
                self._models[name] = model
                path = model_dir / f"{name}.rknn"
                if model.load_rknn(str(path)) != 0 or model.init_runtime() != 0:
                    raise RuntimeError(
                        f"Could not initialize {path} on the NPU"
                    )
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> "NanoTrackRKNN":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Release all RKNN sessions."""
        for model in self._models.values():
            model.release()
        self._models.clear()

    def _run(self, name: str, *inputs: np.ndarray) -> list[np.ndarray]:
        tensors = [
            np.ascontiguousarray(tensor.transpose(0, 2, 3, 1), dtype=np.float32)
            for tensor in inputs
        ]
        outputs = self._models[name].inference(
            inputs=tensors, data_format=["nhwc"] * len(tensors)
        )
        if outputs is None:
            raise RuntimeError(f"RKNN inference failed for {name}")
        return outputs

    def features(self, tensor: np.ndarray) -> np.ndarray:
        """Dispatch to the backbone compiled for the given input size."""
        name, output_size = {
            (127, 127): ("template", 8),
            (255, 255): ("search", 16),
        }[tensor.shape[-2:]]
        (features,) = self._run(name, tensor)
        if features.shape != (1, 96, output_size, output_size):
            raise RuntimeError(
                f"Unexpected {name} feature shape: {features.shape}"
            )
        return features

    def predict(
        self, template_features: np.ndarray, search_features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run the head and verify its two NCHW outputs."""
        classification, localization = self._run(
            "head", template_features, search_features
        )
        if classification.shape != (1, 2, 15, 15) or localization.shape != (
            1,
            4,
            15,
            15,
        ):
            raise RuntimeError("Unexpected RKNN head output shapes")
        return classification, localization
