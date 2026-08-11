"""Tests for event_sonification.generate_cue — low-level tone/envelope building blocks."""
import numpy as np
import pytest

from event_sonification.generate_cue import (
    apply_proximity,
    erb_to_hz,
    generate_event,
    generate_pitch_event,
    hz_to_erb,
    hz_to_mel,
    mel_to_hz,
)


class TestPerceptualScales:
    @pytest.mark.parametrize("freq", [100.0, 440.0, 1000.0, 4000.0])
    def test_mel_round_trip(self, freq):
        assert mel_to_hz(hz_to_mel(freq)) == pytest.approx(freq, rel=1e-6)

    @pytest.mark.parametrize("freq", [100.0, 440.0, 1000.0, 4000.0])
    def test_erb_round_trip(self, freq):
        assert erb_to_hz(hz_to_erb(freq)) == pytest.approx(freq, rel=1e-6)

    def test_mel_is_monotonically_increasing(self):
        freqs = np.linspace(50, 8000, 50)
        mels = [hz_to_mel(f) for f in freqs]
        assert all(a < b for a, b in zip(mels, mels[1:]))


class TestGenerateEvent:
    def test_output_length_matches_envelope(self):
        sr = 44100
        signal, out_sr = generate_event(attack=0.01, sustain=0.02, decay=0.01, sr=sr)
        assert out_sr == sr
        expected_len = int(0.01 * sr) + int(0.02 * sr) + int(0.01 * sr)
        assert len(signal) == expected_len

    def test_peak_amplitude_is_bounded(self):
        signal, _ = generate_event(peak_amp=0.8, attack=0.01, sustain=0.0, decay=0.01)
        assert np.abs(signal).max() <= 0.8 + 1e-6

    def test_zero_peak_amp_is_silent(self):
        signal, _ = generate_event(peak_amp=0.0, attack=0.01, sustain=0.0, decay=0.01)
        assert np.allclose(signal, 0.0)

    def test_dtype_is_float32(self):
        signal, _ = generate_event(attack=0.01, sustain=0.0, decay=0.01)
        assert signal.dtype == np.float32


class TestGeneratePitchEvent:
    def test_output_length_matches_envelope(self):
        sr = 44100
        signal, out_sr = generate_pitch_event(attack=0.01, sustain=0.0, decay=0.01, sr=sr)
        expected_len = int(0.01 * sr) + int(0.01 * sr)
        assert len(signal) == expected_len

    @pytest.mark.parametrize("pitch_scale", ["mel", "erb", "linear"])
    def test_all_pitch_scales_produce_finite_output(self, pitch_scale):
        signal, _ = generate_pitch_event(
            freq_start_hz=300.0, freq_end_hz=800.0, attack=0.01, sustain=0.0, decay=0.01, pitch_scale=pitch_scale,
        )
        assert np.all(np.isfinite(signal))


class TestApplyProximity:
    def test_zero_distance_is_unattenuated(self):
        signal = np.ones(100, dtype=np.float32)
        out = apply_proximity(signal, distance=0.0, max_distance=1.0)
        assert np.allclose(out, signal)

    def test_max_distance_matches_min_gain_db(self):
        signal = np.ones(100, dtype=np.float32)
        out = apply_proximity(signal, distance=1.0, max_distance=1.0, min_gain_db=-20.0)
        expected_gain = 10.0 ** (-20.0 / 20.0)
        assert np.allclose(out, expected_gain, atol=1e-6)

    def test_distance_beyond_max_is_clipped(self):
        signal = np.ones(100, dtype=np.float32)
        at_max = apply_proximity(signal, distance=1.0, max_distance=1.0, min_gain_db=-20.0)
        beyond_max = apply_proximity(signal, distance=5.0, max_distance=1.0, min_gain_db=-20.0)
        assert np.allclose(at_max, beyond_max)
