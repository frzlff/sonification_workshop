"""
Test doubles for transport.ports's Protocols, shared across test modules
that need to exercise pipeline code without a real OSC/SonoBox connection or
a real ONNX model. Using these (rather than mocking python-osc or
onnxruntime directly) is what makes a test "adapter-agnostic": it asserts on
what the pipeline told the transport/segmentation backend to do, not on how
a specific adapter implements that.
"""
from __future__ import annotations

import numpy as np


class RecordingTransport:
    """
    A transport.ports.SoundEngineTransport that records every call instead
    of sending anything anywhere. `calls` is an ordered list of
    (method_name, args, kwargs) tuples — assert against it directly, or use
    the `calls_to(method_name)` helper below.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []

    def calls_to(self, method_name: str) -> list[tuple[tuple, dict]]:
        """(args, kwargs) for every call to `method_name`, in call order."""
        return [(args, kwargs) for name, args, kwargs in self.calls if name == method_name]

    def _record(self, name, *args, **kwargs) -> None:
        self.calls.append((name, args, kwargs))

    def set_sonification_params(self, config, means, std, damping, classes, **kwargs) -> None:
        self._record("set_sonification_params", config, means, std, damping, classes, **kwargs)

    def sonify_ascan(self, forces, *, separate_f_components: bool = False, ramp: bool = False) -> None:
        self._record("sonify_ascan", forces, separate_f_components=separate_f_components, ramp=ramp)

    def sonify_ilm_rpe(self, f_ilm: float, f_rpe: float) -> None:
        self._record("sonify_ilm_rpe", f_ilm=f_ilm, f_rpe=f_rpe)

    def set_jitter(self, amplitude_jitter: float, cutoff_jitter: float, rate: float = 5.0, enabled: bool = True) -> None:
        self._record("set_jitter", amplitude_jitter=amplitude_jitter, cutoff_jitter=cutoff_jitter, rate=rate, enabled=enabled)

    def start_recording(self, recording_path: str) -> None:
        self._record("start_recording", recording_path=recording_path)

    def stop_recording(self) -> None:
        self._record("stop_recording")

    def send_debug_message(self, message: str) -> None:
        self._record("send_debug_message", message=message)


class FakeSegmentationBackend:
    """
    A transport.ports.SegmentationBackend returning a fixed mask/confidence
    (or one computed by a caller-supplied function of the image path), with
    no ONNX model involved.
    """

    def __init__(self, mask: np.ndarray | None = None, confidence: float = 1.0, *, segment_fn=None) -> None:
        self._mask = mask
        self._confidence = confidence
        self._segment_fn = segment_fn
        self.segmented_paths: list[str] = []

    def segment(self, image_path: str, *, threshold: float = 0.9):
        self.segmented_paths.append(image_path)
        if self._segment_fn is not None:
            return self._segment_fn(image_path)
        return self._mask, self._confidence
