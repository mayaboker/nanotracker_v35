"""Inference interface and ONNX Runtime tensor bindings for NanoTrack V3."""

from __future__ import annotations

from collections.abc import Sequence

from typing import Protocol, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import onnxruntime as ort


class NanoTrackInference(Protocol):
    """Model operations required by the tracker."""

    def features(self, tensor: np.ndarray) -> np.ndarray:
        """Extract template or search features."""

    def predict(
        self, template_features: np.ndarray, search_features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return classification logits and localization distances."""


class NanoTrackModels:
    """Load the backbone and head and bind their inputs and outputs."""

    def __init__(
        self,
        backbone_path: str,
        head_path: str,
        *,
        providers: Sequence[str] | None,
        threads: int,
    ) -> None:
        import onnxruntime as ort

        provider_list = (
            ["CPUExecutionProvider"] if providers is None else list(providers)
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        self.backbone = ort.InferenceSession(
            backbone_path, options, providers=provider_list
        )
        self.head = ort.InferenceSession(
            head_path, options, providers=provider_list
        )
        self._bind_tensors()

    def _bind_tensors(self) -> None:
        backbone_inputs = self.backbone.get_inputs()
        backbone_outputs = self.backbone.get_outputs()
        if len(backbone_inputs) != 1 or len(backbone_outputs) != 1:
            raise ValueError("backbone must have one input and one output")
        backbone_input = backbone_inputs[0]
        backbone_output = backbone_outputs[0]
        if (
            backbone_input.type != "tensor(float)"
            or backbone_output.type != "tensor(float)"
        ):
            raise ValueError("backbone input and output must be float tensors")
        if len(backbone_input.shape) != 4 or backbone_input.shape[1] != 3:
            raise ValueError("backbone input must be NCHW with three channels")
        if len(backbone_output.shape) != 4 or backbone_output.shape[1] != 96:
            raise ValueError("backbone output must have 96 channels")
        self._backbone_input = backbone_input.name
        self._backbone_output = backbone_output.name

        head_inputs = self.head.get_inputs()
        head_outputs = self.head.get_outputs()
        if len(head_inputs) != 2 or len(head_outputs) != 2:
            raise ValueError("head must have two inputs and two outputs")
        self._template_input = _find_tensor(head_inputs, (1, 96, 8, 8))
        self._search_input = _find_tensor(head_inputs, (1, 96, 16, 16))
        self._classification_output = _find_tensor(head_outputs, (1, 2, 15, 15))
        self._localization_output = _find_tensor(head_outputs, (1, 4, 15, 15))

    def features(self, tensor: np.ndarray) -> np.ndarray:
        """Extract features from a prepared template or search tensor."""
        return self.backbone.run(
            [self._backbone_output], {self._backbone_input: tensor}
        )[0]

    def predict(
        self, template_features: np.ndarray, search_features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return classification logits and localization distances."""
        classification, localization = self.head.run(
            [self._classification_output, self._localization_output],
            {
                self._template_input: template_features,
                self._search_input: search_features,
            },
        )
        return classification, localization


def _find_tensor(values: Sequence[ort.NodeArg], shape: tuple[int, ...]) -> str:
    matches = [value.name for value in values if tuple(value.shape) == shape]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one tensor with shape {shape}")
    return matches[0]
