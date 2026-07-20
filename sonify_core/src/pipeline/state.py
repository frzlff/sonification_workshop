"""Thread-safe state handoff between the per-frame loop and SonoBox's excitation timers."""
from __future__ import annotations

import threading
from typing import Optional, Tuple

import numpy as np


class LiveSonificationState:
    """
    Thread-safe container shared between the frame-processing path and the
    audio-playback timers (A-scan and ILM/RPE callbacks).

    The frame thread writes via update().  Timer callbacks read via
    read_for_ascan() / read_for_ilm_rpe(), each of which acquires the lock
    only for the duration of the copy so timers are never blocked for long.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._reset_fields()

    def _reset_fields(self) -> None:
        self.node_magnitudes: Optional[np.ndarray] = None
        self.current_class: int = 0
        self.f_ilm: float = 0.0
        self.f_rpe: float = 0.0
        self.smoothed_f_ilm: float = 0.0
        self.smoothed_f_rpe: float = 0.0
        self.needle_pos: Tuple[Optional[float], Optional[float]] = (None, None)
        self.roi_bounds: Optional[Tuple[int, int, int, int]] = None
        self.dist_to_anatomy: float = float("inf")
        self.dist_to_ilm: float = float("inf")
        self.dist_to_rpe: float = float("inf")
        self.region: str = "vitreous"
        self.ready: bool = False

    # ------------------------------------------------------------------
    # Write path (frame thread)
    # ------------------------------------------------------------------

    def update(self, **kwargs) -> None:
        """Set any subset of fields atomically (e.g. `state.update(current_class=2, ready=True)`)."""
        with self._lock:
            for key, value in kwargs.items():
                setattr(self, key, value)

    def reset(self) -> None:
        """Restore every field to its initial (pre-session) value."""
        with self._lock:
            self._reset_fields()

    # ------------------------------------------------------------------
    # Read paths (timer callbacks)
    # ------------------------------------------------------------------

    def read_for_ascan(self) -> Tuple[Optional[np.ndarray], bool]:
        """Returns (node_magnitudes copy, ready) for the A-scan excitation timer."""
        with self._lock:
            mags = self.node_magnitudes.copy() if self.node_magnitudes is not None else None
            return mags, self.ready

    def read_for_ilm_rpe(
        self,
    ) -> Tuple[int, float, float, Tuple, Optional[Tuple], float, bool]:
        """Returns (current_class, smoothed_f_ilm, smoothed_f_rpe, needle_pos, roi_bounds, dist_to_anatomy, ready) for the ILM/RPE excitation timer."""
        with self._lock:
            return (
                self.current_class,
                self.smoothed_f_ilm,
                self.smoothed_f_rpe,
                self.needle_pos,
                self.roi_bounds,
                self.dist_to_anatomy,
                self.ready,
            )

    def read_for_proximity_rate(self) -> Tuple[str, float, float]:
        """Used by the "sonobox_proximity_rate" mode's variable-rate A-scan timer to read the live ILM/RPE proximity."""
        with self._lock:
            return self.region, self.dist_to_ilm, self.dist_to_rpe
