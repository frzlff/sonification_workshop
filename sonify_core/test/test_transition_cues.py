"""
Tests for event_sonification.transition_cues — sonification-mode synthesis.
Uses only synthetic audio/traces (no SonoBox, no real OCT data), so these run
fast and deterministically anywhere.
"""
import numpy as np
import pytest
import scipy.io.wavfile as wavfile

from event_sonification.transition_cues import (
    ALL_SONIFICATION_MODES,
    PROXIMITY_BEEP_MODES,
    SONOBOX_MODES,
    TRANSITION_MODES,
    _build_trace_interpolators,
    _extract_spectral_partials,
    synthesize_proximity_cue,
    synthesize_transition_audio,
)


def _make_tone(freq_hz, sr=44100, duration_s=1.0, amplitude=0.5):
    t = np.arange(int(sr * duration_s)) / sr
    return (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


class TestModeRegistry:
    def test_all_modes_is_union_of_the_three_families(self):
        assert set(ALL_SONIFICATION_MODES) == set(TRANSITION_MODES) | set(SONOBOX_MODES) | set(PROXIMITY_BEEP_MODES)

    def test_six_modes_no_duplicates(self):
        assert len(ALL_SONIFICATION_MODES) == 6
        assert len(set(ALL_SONIFICATION_MODES)) == 6

    def test_expected_mode_names(self):
        assert set(ALL_SONIFICATION_MODES) == {
            "transition_transient", "transition_earcon",
            "sonobox_fixed_rate", "sonobox_proximity_rate",
            "proximity_beep", "proximity_beep_tissue_pitch",
        }


class TestExtractSpectralPartials:
    def test_recovers_dominant_frequency_of_a_pure_tone(self):
        sr = 44100
        audio = _make_tone(440.0, sr=sr, duration_s=1.0)
        freqs, amps, rms = _extract_spectral_partials(audio, sr, start_sec=0.0, window_sec=0.5)
        assert freqs[0] == pytest.approx(440.0, abs=5.0)
        assert amps[0] == pytest.approx(1.0)  # normalized so the strongest partial is 1.0
        assert rms > 0

    def test_silent_window_returns_fallback(self):
        sr = 44100
        audio = np.zeros(sr, dtype=np.float32)
        freqs, amps, rms = _extract_spectral_partials(audio, sr, start_sec=0.0, window_sec=0.5)
        assert rms == 0.0
        assert freqs[0] == pytest.approx(440.0)  # documented fallback

    def test_window_past_end_of_audio_returns_fallback(self):
        sr = 44100
        audio = _make_tone(440.0, sr=sr, duration_s=0.1)
        freqs, amps, rms = _extract_spectral_partials(audio, sr, start_sec=10.0, window_sec=0.5)
        assert rms == 0.0


class TestBuildTraceInterpolators:
    def _trace(self):
        return [
            {"time": 0.0, "dist_to_ilm": 100.0, "dist_to_rpe": 200.0, "region": "vitreous", "current_class": 0},
            {"time": 1.0, "dist_to_ilm": 0.0, "dist_to_rpe": 100.0, "region": "ILM", "current_class": 2},
            {"time": 2.0, "dist_to_ilm": -50.0, "dist_to_rpe": 50.0, "region": "retina", "current_class": 4},
        ]

    def test_distance_interpolates_linearly_between_samples(self):
        dist_ilm_at, dist_rpe_at, region_at, class_at = _build_trace_interpolators(self._trace())
        assert dist_ilm_at(0.5) == pytest.approx(50.0)
        assert dist_ilm_at(0.0) == pytest.approx(100.0)
        assert dist_ilm_at(1.0) == pytest.approx(0.0)

    def test_region_and_class_are_step_functions(self):
        dist_ilm_at, dist_rpe_at, region_at, class_at = _build_trace_interpolators(self._trace())
        assert region_at(0.5) == "vitreous"  # holds the earlier sample's value until the next one
        assert region_at(1.5) == "ILM"
        assert class_at(1.5) == 2


class TestSynthesizeProximityCue:
    def _trace(self, total_duration=2.0, n=200):
        times = np.linspace(0, total_duration, n)
        # Linear approach from vitreous into ILM crossing partway through.
        dist_ilm = np.linspace(80.0, -20.0, n)
        return [
            {
                "time": float(t),
                "dist_to_ilm": float(d),
                "dist_to_rpe": float(d + 100.0),
                "region": "vitreous" if d > 10 else ("ILM" if abs(d) <= 10 else "retina"),
                "current_class": 0 if d > 10 else 2,
            }
            for t, d in zip(times, dist_ilm)
        ]

    def test_rejects_unknown_mode(self, tmp_path):
        with pytest.raises(ValueError):
            synthesize_proximity_cue(self._trace(), total_duration=2.0, mode="not_a_real_mode", output_path=str(tmp_path / "out.wav"))

    def test_empty_trace_skips_without_raising(self, tmp_path, capsys):
        out_path = tmp_path / "out.wav"
        synthesize_proximity_cue([], total_duration=2.0, mode="proximity_beep", output_path=str(out_path))
        assert not out_path.exists()
        assert "skipping" in capsys.readouterr().out

    def test_proximity_beep_produces_nonempty_nonsilent_wav(self, tmp_path):
        out_path = tmp_path / "beep.wav"
        synthesize_proximity_cue(
            self._trace(), total_duration=2.0, mode="proximity_beep", output_path=str(out_path),
        )
        assert out_path.exists()
        sr, data = wavfile.read(str(out_path))
        assert sr == 44100
        assert len(data) > 0
        assert np.abs(data).max() > 0  # not silent — beeps were actually scheduled

    def test_beep_rate_increases_approaching_rpe(self, tmp_path):
        """
        Coarse sanity check on the full offline-synthesis pipeline: a trace
        that spends its whole duration inside the retina, moving steadily
        toward the RPE, should produce a denser (more energy) second half
        than first half — beep rate ramps up with relative depth. Kept to a
        single retina-only phase (no vitreous-to-ILM transition) since
        map_rpe_relative_pulse_rate resets its rate basis at the ILM
        crossing, which would confound a simple two-halves energy comparison.
        """
        out_path = tmp_path / "beep.wav"
        sr = 44100
        total_duration = 4.0
        n = 400
        times = np.linspace(0, total_duration, n)
        # Retina is 100px thick; dist_to_rpe shrinks from 90 (just past ILM) to 5 (near RPE).
        dist_to_rpe = np.linspace(90.0, 5.0, n)
        dist_to_ilm = dist_to_rpe - 100.0
        trace = [
            {"time": float(t), "dist_to_ilm": float(di), "dist_to_rpe": float(dr), "region": "retina", "current_class": 4}
            for t, di, dr in zip(times, dist_to_ilm, dist_to_rpe)
        ]
        synthesize_proximity_cue(
            trace, total_duration=total_duration, mode="proximity_beep", output_path=str(out_path), sr=sr,
        )
        _, data = wavfile.read(str(out_path))
        midpoint = len(data) // 2
        first_half_energy = np.sum(np.abs(data[:midpoint].astype(np.float64)))
        second_half_energy = np.sum(np.abs(data[midpoint:].astype(np.float64)))
        assert second_half_energy > first_half_energy


class TestSynthesizeTransitionAudioFallback:
    def test_produces_nonsilent_output_for_tissue_entries(self, tmp_path):
        out_path = tmp_path / "fallback.wav"
        class_changes_log = [
            {"time_seconds": 0.5, "from_class": 0, "to_class": 2},
            {"time_seconds": 1.5, "from_class": 2, "to_class": 4},
        ]
        synthesize_transition_audio(class_changes_log, total_duration=3.0, mode="transition_transient", output_path=str(out_path))
        sr, data = wavfile.read(str(out_path))
        assert np.abs(data).max() > 0

    def test_background_only_log_produces_silence(self, tmp_path):
        out_path = tmp_path / "silent.wav"
        class_changes_log = [{"time_seconds": 0.5, "from_class": None, "to_class": 0}]
        synthesize_transition_audio(class_changes_log, total_duration=1.0, mode="transition_transient", output_path=str(out_path))
        _, data = wavfile.read(str(out_path))
        assert np.abs(data).max() == 0
