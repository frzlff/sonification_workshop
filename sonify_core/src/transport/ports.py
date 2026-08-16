"""
Interfaces (ports) the sonification pipeline programs against, instead of
against a specific sound engine or segmentation model.

SoundEngineTransport is the surface pipeline.base/pipeline.loop/
ioct_sonification.py actually call — mirrors the OSC messages SonoBox's
ocs.pde understands, but says nothing about OSC itself, so a different
sound engine (e.g. the differentiable JAX physics engine in the
diff_spring_mass repo) could implement it directly instead of going through
SonoBox at all. osc_transport.OSCTransport is the only implementation
today; null_transport.NullTransport is a no-op default for sessions that
never need to send anything (e.g. scripts/export_real_config.py's offline
reconstruction).

SegmentationBackend abstracts "turn a B-scan image into a segmentation
mask" — onnx_segmentation.OnnxSegmentationBackend is the only
implementation today, but callers (ioct_sonification.py, pipeline.loop)
depend only on this Protocol, not on onnxruntime.

Both are typing.Protocol (structural, @runtime_checkable) rather than ABCs:
nothing needs to inherit from these to satisfy them — a test fake just
needs matching method signatures.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class SoundEngineTransport(Protocol):
    """Everything the sonification pipeline sends to a live sound engine."""

    def set_sonification_params(
        self,
        config,
        means,
        std,
        damping,
        classes,
        *,
        remove_diags: bool = True,
        target_classes: list[int] = [2, 3],
        weaken_links: bool = True,
        separate_plates: bool = False,
    ) -> None:
        """Push this session's full mass/stiffness/damping grid, once at session start."""
        ...

    def sonify_ascan(self, forces, *, separate_f_components: bool = False, ramp: bool = False) -> None:
        """Send one A-scan's per-node force magnitudes (the sonification_rate-Hz excitation timer)."""
        ...

    def sonify_ilm_rpe(self, f_ilm: float, f_rpe: float) -> None:
        """Send this frame's ILM/RPE boundary force values (the ilm_rpe_rate-Hz excitation timer)."""
        ...

    def set_jitter(self, amplitude_jitter: float, cutoff_jitter: float, rate: float = 5.0, enabled: bool = True) -> None:
        """Drive audio instability effects from segmentation confidence."""
        ...

    def start_recording(self, recording_path: str) -> None:
        ...

    def stop_recording(self) -> None:
        ...

    def send_debug_message(self, message: str) -> None:
        ...


@runtime_checkable
class SegmentationBackend(Protocol):
    """Turns a B-scan image into a segmentation mask + confidence."""

    def segment(self, image_path: str, *, threshold: float = 0.9) -> tuple[np.ndarray, float]:
        """Returns (segmentation mask remapped to this pipeline's class ids, global_confidence)."""
        ...
