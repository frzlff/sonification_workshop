"""
Tests for event_sonification.proximity_cues — the shared distance-to-ILM/RPE math
behind proximity_beep, proximity_beep_tissue_pitch, and sonobox_proximity_rate.
This is pure numeric logic with no I/O, so it's fully deterministic and cheap
to test exhaustively; it's also the module most likely to silently regress
(a sign flip or off-by-one here changes every proximity-driven mode at once).
"""
import numpy as np
import pytest

from event_sonification.proximity_cues import (
    ILM,
    RETINA,
    RPE,
    VITREOUS,
    classify_region,
    map_distance_to_pulse_rate,
    map_rpe_relative_pulse_rate,
    map_state_to_loudness,
    map_state_to_pulse_rate,
    signed_distances_to_boundaries,
)


class TestSignedDistancesToBoundaries:
    def test_tip_above_ilm_is_positive(self):
        ilm_line = np.full(10, 100.0)
        rpe_line = np.full(10, 160.0)
        dist_ilm, dist_rpe = signed_distances_to_boundaries((5, 50), ilm_line, rpe_line)
        assert dist_ilm == pytest.approx(50.0)
        assert dist_rpe == pytest.approx(110.0)

    def test_tip_past_ilm_is_negative(self):
        ilm_line = np.full(10, 100.0)
        rpe_line = np.full(10, 160.0)
        dist_ilm, dist_rpe = signed_distances_to_boundaries((5, 120), ilm_line, rpe_line)
        assert dist_ilm < 0
        assert dist_ilm == pytest.approx(-20.0)

    def test_missing_tip_returns_inf(self):
        ilm_line = np.full(10, 100.0)
        rpe_line = np.full(10, 160.0)
        dist_ilm, dist_rpe = signed_distances_to_boundaries((None, None), ilm_line, rpe_line)
        assert dist_ilm == float("inf")
        assert dist_rpe == float("inf")

    def test_nan_boundary_column_returns_inf(self):
        ilm_line = np.full(10, np.nan)
        rpe_line = np.full(10, 160.0)
        dist_ilm, dist_rpe = signed_distances_to_boundaries((5, 50), ilm_line, rpe_line)
        assert dist_ilm == float("inf")
        assert dist_rpe == pytest.approx(110.0)

    def test_tip_x_clipped_to_line_bounds(self):
        ilm_line = np.full(10, 100.0)
        rpe_line = np.full(10, 160.0)
        # tip_x far outside [0, len(line)-1] should clip rather than IndexError
        dist_ilm, _ = signed_distances_to_boundaries((999, 50), ilm_line, rpe_line)
        assert dist_ilm == pytest.approx(50.0)


class TestClassifyRegion:
    def test_far_above_is_vitreous(self):
        assert classify_region(dist_to_ilm=50.0, dist_to_rpe=110.0) == VITREOUS

    def test_within_tolerance_is_ilm(self):
        assert classify_region(dist_to_ilm=5.0, dist_to_rpe=65.0, tolerance=10.0) == ILM
        assert classify_region(dist_to_ilm=-5.0, dist_to_rpe=75.0, tolerance=10.0) == ILM

    def test_between_ilm_and_rpe_is_retina(self):
        assert classify_region(dist_to_ilm=-30.0, dist_to_rpe=40.0) == RETINA

    def test_at_or_past_rpe_is_rpe(self):
        assert classify_region(dist_to_ilm=-70.0, dist_to_rpe=5.0) == RPE
        assert classify_region(dist_to_ilm=-80.0, dist_to_rpe=-10.0) == RPE

    def test_undetermined_defaults_to_vitreous(self):
        assert classify_region(dist_to_ilm=float("inf"), dist_to_rpe=float("inf")) == VITREOUS


class TestMapDistanceToPulseRate:
    def test_far_distance_gives_min_freq(self):
        rate = map_distance_to_pulse_rate(100.0, max_distance=100.0, min_freq=4.0, max_freq=50.0, min_distance=20.0)
        assert rate == pytest.approx(4.0)

    def test_close_distance_gives_max_freq(self):
        rate = map_distance_to_pulse_rate(20.0, max_distance=100.0, min_freq=4.0, max_freq=50.0, min_distance=20.0)
        assert rate == pytest.approx(50.0)

    def test_monotonically_decreasing_with_distance(self):
        distances = np.linspace(20.0, 100.0, 20)
        rates = [map_distance_to_pulse_rate(d, max_distance=100.0, min_freq=4.0, max_freq=50.0, min_distance=20.0) for d in distances]
        assert all(earlier >= later for earlier, later in zip(rates, rates[1:]))

    def test_non_finite_distance_gives_min_freq(self):
        assert map_distance_to_pulse_rate(float("inf"), min_freq=4.0) == 4.0

    def test_never_below_min_freq(self):
        # Far beyond max_distance should still clamp at min_freq, not go negative.
        rate = map_distance_to_pulse_rate(1000.0, max_distance=100.0, min_freq=4.0, max_freq=50.0, min_distance=20.0)
        assert rate >= 4.0


class TestMapStateToLoudness:
    def test_far_in_vitreous_is_much_quieter_than_plateau(self):
        # At max_distance (100px) the sigmoid hasn't started rising yet (default
        # center=55px, steepness=18px puts it well below halfway), but it's not
        # pinned at quiet_gain either — it's a smooth curve, not a hard floor.
        gain = map_state_to_loudness(VITREOUS, dist_to_ilm=100.0, dist_to_rpe=200.0, quiet_gain=0.06, plateau_gain=1.0)
        assert gain < 0.2

    def test_near_ilm_approaches_plateau(self):
        gain = map_state_to_loudness(VITREOUS, dist_to_ilm=0.0, dist_to_rpe=100.0, quiet_gain=0.06, plateau_gain=1.0)
        assert gain > 0.9

    def test_ilm_and_retina_are_at_plateau(self):
        assert map_state_to_loudness(ILM, dist_to_ilm=0.0, dist_to_rpe=60.0, plateau_gain=1.0) == pytest.approx(1.0)
        assert map_state_to_loudness(RETINA, dist_to_ilm=-30.0, dist_to_rpe=40.0, plateau_gain=1.0) == pytest.approx(1.0)

    def test_falls_off_past_rpe(self):
        at_rpe = map_state_to_loudness(RPE, dist_to_ilm=-60.0, dist_to_rpe=0.0, plateau_gain=1.0)
        past_rpe = map_state_to_loudness(RPE, dist_to_ilm=-90.0, dist_to_rpe=-30.0, plateau_gain=1.0)
        assert at_rpe == pytest.approx(1.0)
        assert past_rpe < at_rpe
        assert past_rpe < 0.2

    def test_loudness_is_monotonic_approaching_ilm(self):
        distances = np.linspace(0.0, 100.0, 25)  # increasing distance from the ILM
        gains = [map_state_to_loudness(VITREOUS, dist_to_ilm=d, dist_to_rpe=d + 60) for d in distances]
        # increasing distance -> quieter or equal (never louder further away)
        assert all(earlier >= later for earlier, later in zip(gains, gains[1:]))


class TestMapRpeRelativePulseRate:
    """
    This is the one used by both proximity_beep/proximity_beep_tissue_pitch
    and SonoBox's own "sonobox_proximity_rate" excitation — a regression here
    silently detunes three sonification modes plus a live SonoBox pass at once.
    """

    def test_right_after_ilm_is_min_freq(self):
        # relative depth ~1 (dist_to_rpe == full thickness) -> min_freq
        rate = map_rpe_relative_pulse_rate(ILM, dist_to_ilm=0.0, dist_to_rpe=100.0, min_freq=4.0, max_freq=25.0)
        assert rate == pytest.approx(4.0)

    def test_at_rpe_is_max_freq(self):
        rate = map_rpe_relative_pulse_rate(RPE, dist_to_ilm=-100.0, dist_to_rpe=0.0, min_freq=4.0, max_freq=25.0)
        assert rate == pytest.approx(25.0)

    def test_past_rpe_stays_pinned_at_max_freq(self):
        rate = map_rpe_relative_pulse_rate(RPE, dist_to_ilm=-120.0, dist_to_rpe=-20.0, min_freq=4.0, max_freq=25.0)
        assert rate == pytest.approx(25.0)

    def test_halfway_is_halfway_between_min_and_max(self):
        rate = map_rpe_relative_pulse_rate(RETINA, dist_to_ilm=-50.0, dist_to_rpe=50.0, min_freq=4.0, max_freq=25.0)
        assert rate == pytest.approx((4.0 + 25.0) / 2, abs=1e-6)

    def test_rate_curve_is_thickness_invariant(self):
        """A thin and a thick retina should produce the *same* rate at the same relative depth."""
        thin_rate = map_rpe_relative_pulse_rate(RETINA, dist_to_ilm=-5.0, dist_to_rpe=15.0, min_freq=4.0, max_freq=25.0)  # 20px thick, 25% in
        thick_rate = map_rpe_relative_pulse_rate(RETINA, dist_to_ilm=-15.0, dist_to_rpe=45.0, min_freq=4.0, max_freq=25.0)  # 60px thick, 25% in
        assert thin_rate == pytest.approx(thick_rate)

    def test_vitreous_falls_back_to_absolute_ilm_distance(self):
        rate = map_rpe_relative_pulse_rate(
            VITREOUS, dist_to_ilm=20.0, dist_to_rpe=120.0,
            min_distance=20.0, max_distance=100.0, min_freq=4.0, max_freq=25.0,
        )
        assert rate == pytest.approx(25.0)  # at min_distance -> max_freq, matching map_distance_to_pulse_rate

    def test_degenerate_zero_thickness_falls_back_to_max_freq(self):
        # dist_to_rpe == dist_to_ilm (zero/negative thickness column) shouldn't raise or divide by zero.
        rate = map_rpe_relative_pulse_rate(RETINA, dist_to_ilm=-10.0, dist_to_rpe=-10.0, min_freq=4.0, max_freq=25.0)
        assert rate == pytest.approx(25.0)


class TestMapStateToPulseRate:
    """The absolute-distance rate mapping (not used by the entry point's own modes, but kept as a general utility)."""

    def test_faster_when_closer_in_vitreous(self):
        far = map_state_to_pulse_rate(VITREOUS, dist_to_ilm=100.0, dist_to_rpe=200.0)
        near = map_state_to_pulse_rate(VITREOUS, dist_to_ilm=20.0, dist_to_rpe=120.0)
        assert near > far

    def test_uses_rpe_distance_once_past_ilm(self):
        rate = map_state_to_pulse_rate(RETINA, dist_to_ilm=-50.0, dist_to_rpe=20.0, min_freq=4.0, max_freq=50.0)
        expected = map_distance_to_pulse_rate(20.0, min_freq=4.0, max_freq=50.0)
        assert rate == pytest.approx(expected)
