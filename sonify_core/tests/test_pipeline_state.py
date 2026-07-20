"""Tests for pipeline.state.LiveSonificationState — the handoff between the frame loop and SonoBox's excitation timers."""
import threading
import time

import numpy as np
import pytest

from pipeline.state import LiveSonificationState


class TestDefaults:
    def test_fresh_state_is_not_ready(self):
        state = LiveSonificationState()
        assert state.ready is False

    def test_fresh_state_has_infinite_distances(self):
        state = LiveSonificationState()
        assert state.dist_to_ilm == float("inf")
        assert state.dist_to_rpe == float("inf")
        assert state.dist_to_anatomy == float("inf")

    def test_fresh_state_region_is_vitreous(self):
        state = LiveSonificationState()
        assert state.region == "vitreous"


class TestUpdateAndRead:
    def test_update_is_visible_to_read_for_ascan(self):
        state = LiveSonificationState()
        mags = np.array([1.0, 2.0, 3.0])
        state.update(node_magnitudes=mags, ready=True)
        read_mags, ready = state.read_for_ascan()
        assert ready is True
        np.testing.assert_array_equal(read_mags, mags)

    def test_read_for_ascan_returns_a_copy_not_the_original(self):
        state = LiveSonificationState()
        mags = np.array([1.0, 2.0, 3.0])
        state.update(node_magnitudes=mags)
        read_mags, _ = state.read_for_ascan()
        read_mags[0] = 999.0
        assert state.node_magnitudes[0] == 1.0  # caller's mutation shouldn't leak back

    def test_read_for_ascan_with_no_magnitudes_returns_none(self):
        state = LiveSonificationState()
        mags, ready = state.read_for_ascan()
        assert mags is None
        assert ready is False

    def test_read_for_ilm_rpe_reflects_updates(self):
        state = LiveSonificationState()
        state.update(current_class=2, smoothed_f_ilm=0.5, smoothed_f_rpe=0.1, needle_pos=(10, 20), roi_bounds=(0, 0, 100, 100), dist_to_anatomy=42.0, ready=True)
        current_class, f_ilm, f_rpe, needle_pos, roi_bounds, dist_to_anatomy, ready = state.read_for_ilm_rpe()
        assert current_class == 2
        assert f_ilm == pytest.approx(0.5)
        assert f_rpe == pytest.approx(0.1)
        assert needle_pos == (10, 20)
        assert roi_bounds == (0, 0, 100, 100)
        assert dist_to_anatomy == pytest.approx(42.0)
        assert ready is True

    def test_read_for_proximity_rate_reflects_updates(self):
        state = LiveSonificationState()
        state.update(region="retina", dist_to_ilm=-30.0, dist_to_rpe=40.0)
        region, dist_to_ilm, dist_to_rpe = state.read_for_proximity_rate()
        assert region == "retina"
        assert dist_to_ilm == pytest.approx(-30.0)
        assert dist_to_rpe == pytest.approx(40.0)

    def test_reset_restores_defaults(self):
        state = LiveSonificationState()
        state.update(current_class=4, ready=True, region="RPE")
        state.reset()
        assert state.current_class == 0
        assert state.ready is False
        assert state.region == "vitreous"


class TestThreadSafety:
    def test_concurrent_updates_and_reads_do_not_raise(self):
        """Not a strict correctness proof, but exercises the lock under real concurrent load —
        the scenario this class exists for (frame thread writing, timer threads reading)."""
        state = LiveSonificationState()
        stop = threading.Event()
        errors = []

        def writer():
            i = 0
            while not stop.is_set():
                state.update(current_class=i % 5, dist_to_ilm=float(i), ready=True)
                i += 1

        def reader():
            while not stop.is_set():
                try:
                    state.read_for_ascan()
                    state.read_for_ilm_rpe()
                    state.read_for_proximity_rate()
                except Exception as e:  # pragma: no cover - failure path
                    errors.append(e)

        threads = [threading.Thread(target=writer), threading.Thread(target=reader), threading.Thread(target=reader)]
        for t in threads:
            t.start()
        time.sleep(0.2)
        stop.set()
        for t in threads:
            t.join(timeout=2.0)

        assert errors == []
