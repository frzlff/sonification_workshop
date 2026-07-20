"""Adaptive-baseline retinal-deformation force tracking (DeformationTracker)."""
from __future__ import annotations

import numpy as np


class DeformationTracker:
    """
    Computes f_ILM from frame-to-frame retinal thickness changes.

    Maintains a baseline deformation distribution (sampled while the needle is
    in class 0 / background) and flags deformation that exceeds the adaptive
    baseline as a sonification force signal.

    Adaptive threshold: once enough baseline samples are collected the threshold
    is set to max(median_baseline * 1.2, baseline_threshold), so noisy data
    does not trigger spuriously.  A smooth cubic transition prevents clicks at
    the threshold boundary.
    """

    def __init__(
        self,
        *,
        median_filter_size: int = 30,
        baseline_min_samples: int = 5,
        baseline_threshold: float = 0.3,
        soft_transition_width: float = 0.2,
        ilm_scale: float = 2.5,
    ) -> None:
        self.median_filter_size = median_filter_size
        self.baseline_min_samples = baseline_min_samples
        self.baseline_threshold = baseline_threshold
        self.soft_transition_width = soft_transition_width
        self.ilm_scale = ilm_scale

        self._baseline_history: list[float] = []
        self._frame_history: list[float] = []
        self._deformation_ref: float = 5.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        current_thickness: np.ndarray,
        prev_thickness: np.ndarray | None,
        window: tuple[int, int],
        current_class: int,
    ) -> float:
        """
        Compute f_ILM for one frame.

        Args:
            current_thickness: RPE_line - ILM_line for the current frame.
            prev_thickness:    Same array from the previous frame, or None on
                               the first call.
            window:            (start, end) column indices defining the region
                               around the needle tip to measure.
            current_class:     Anatomical class the needle tip is in
                               (0 = background/vitreous).

        Returns:
            f_ILM — negative when deformation exceeds the adaptive baseline,
            0.0 otherwise.
        """
        if prev_thickness is None:
            return 0.0

        w0, w1 = window
        delta = np.nanmedian(np.abs(current_thickness[w0:w1] - prev_thickness[w0:w1]))
        deformation_raw = 0.0 if np.isnan(delta) else max(0.0, float(delta))

        self._update_frame_history(deformation_raw)

        if current_class == 0:
            self._baseline_history.append(deformation_raw)
            if len(self._baseline_history) > self.median_filter_size:
                self._baseline_history = self._baseline_history[-self.median_filter_size:]

        return self._f_ilm(deformation_raw, current_class)

    def reset(self) -> None:
        """Clear all accumulated baseline/frame history — start fresh for a new sequence."""
        self._baseline_history.clear()
        self._frame_history.clear()
        self._deformation_ref = 5.0

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _effective_threshold(self) -> float:
        if len(self._baseline_history) >= self.baseline_min_samples:
            return max(float(np.median(self._baseline_history)) * 1.2, self.baseline_threshold)
        return self.baseline_threshold

    def _f_ilm(self, deformation_raw: float, current_class: int) -> float:
        if current_class == 0:
            return 0.0

        threshold = self._effective_threshold()
        lower = threshold - self.soft_transition_width

        if deformation_raw <= lower:
            return 0.0

        if deformation_raw <= threshold:
            progress = (deformation_raw - lower) / self.soft_transition_width
            smooth = progress * progress * (3.0 - 2.0 * progress)
            above = max(0.0, deformation_raw - threshold) * smooth
        else:
            above = deformation_raw - threshold

        return -above * self.ilm_scale

    def _update_frame_history(self, deformation_raw: float) -> None:
        self._frame_history.append(deformation_raw)
        if len(self._frame_history) > 30:
            self._frame_history = self._frame_history[-30:]
            new_ref = float(np.percentile(self._frame_history, 90))
            self._deformation_ref = 0.8 * self._deformation_ref + 0.2 * max(5.0, new_ref)
