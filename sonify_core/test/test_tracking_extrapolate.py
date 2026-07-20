"""Tests for tracking.extrapolate — ILM/RPE boundary-line extraction and confidence scoring."""
import numpy as np
import pytest

from tracking.extrapolate import (
    ILM_LABEL,
    RPE_LABEL,
    calculate_target_thickness,
    extract_line,
    segmentation_line_confidence,
)


def _synthetic_seg(height=100, width=50, ilm_row=30, rpe_row=60, ilm_thickness=3):
    """A segmentation image with a flat ILM band and a single-pixel RPE line, constant across columns."""
    seg = np.zeros((height, width), dtype=np.uint8)
    seg[ilm_row:ilm_row + ilm_thickness, :] = ILM_LABEL
    seg[rpe_row, :] = RPE_LABEL
    return seg


class TestExtractLine:
    def test_extracts_mean_row_per_column(self):
        seg = _synthetic_seg(ilm_row=30, ilm_thickness=3)
        line = extract_line(seg, ILM_LABEL)
        # Mean of rows [30, 31, 32] is 31.
        assert np.all(line == pytest.approx(31.0))

    def test_single_pixel_line_extracts_exact_row(self):
        seg = _synthetic_seg(rpe_row=60)
        line = extract_line(seg, RPE_LABEL)
        assert np.all(line == pytest.approx(60.0))

    def test_missing_label_returns_all_nan(self):
        seg = _synthetic_seg()
        line = extract_line(seg, label=99)
        assert np.all(np.isnan(line))

    def test_output_length_matches_width(self):
        seg = _synthetic_seg(width=77)
        line = extract_line(seg, ILM_LABEL)
        assert len(line) == 77


class TestCalculateTargetThickness:
    def test_matches_known_ilm_thickness(self):
        seg = _synthetic_seg(ilm_row=30, ilm_thickness=3)
        ilm_line = extract_line(seg, ILM_LABEL)
        thickness = calculate_target_thickness(seg, ilm_line)
        # calculate_target_thickness doubles the raw per-column ILM pixel count.
        assert thickness == pytest.approx(6, abs=1)

    def test_falls_back_to_default_when_ilm_undefined_everywhere(self):
        seg = np.zeros((50, 20), dtype=np.uint8)
        ilm_line = np.full(20, np.nan)
        thickness = calculate_target_thickness(seg, ilm_line)
        assert thickness == 5


class TestSegmentationLineConfidence:
    def test_perfect_match_gives_high_confidence(self):
        seg = _synthetic_seg(ilm_row=30, ilm_thickness=3)
        ilm_line = extract_line(seg, ILM_LABEL)
        confidence = segmentation_line_confidence(seg, fitted_line=ilm_line, reference_line=ilm_line, label=ILM_LABEL)
        assert confidence == pytest.approx(1.0, abs=0.05)

    def test_confidence_is_bounded(self):
        seg = _synthetic_seg(ilm_row=30, ilm_thickness=3)
        ilm_line = extract_line(seg, ILM_LABEL)
        # A wildly different fitted line vs reference should still return a bounded score, not blow up.
        bad_fit = ilm_line + 500.0
        confidence = segmentation_line_confidence(seg, fitted_line=bad_fit, reference_line=ilm_line, label=ILM_LABEL)
        assert 0.0 <= confidence <= 1.0

    def test_label_absent_from_segmentation_gives_zero_confidence(self):
        seg = _synthetic_seg(ilm_row=30, ilm_thickness=3)
        reference = np.full(seg.shape[1], 31.0)
        confidence = segmentation_line_confidence(seg, fitted_line=reference, reference_line=reference, label=99)
        assert confidence == 0.0
