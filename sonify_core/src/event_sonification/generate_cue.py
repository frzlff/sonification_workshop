"""
Low-level tone/envelope building blocks shared by every sonification mode in
event_sonification.transition_cues:

    generate_event       — amplitude-only transient (pure sine + ASR envelope).
    generate_pitch_event — amplitude + pitch earcon (mel/ERB-scale frequency sweep).

Any rendered event can additionally be proximity-modified via apply_proximity().
"""
from __future__ import annotations

import numpy as np
import scipy.io.wavfile as wav


# ---------------------------------------------------------------------------
# Perceptual scale helpers
# ---------------------------------------------------------------------------

def hz_to_mel(f: float) -> float:
    return 2595.0 * np.log10(1.0 + f / 700.0)


def mel_to_hz(m: float) -> float:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def hz_to_erb(f: float) -> float:
    """Glasberg & Moore (1990) ERB-rate scale."""
    return 21.4 * np.log10(0.00437 * f + 1.0)


def erb_to_hz(e: float) -> float:
    return (10.0 ** (e / 21.4) - 1.0) / 0.00437


# ---------------------------------------------------------------------------
# Envelope building blocks
# ---------------------------------------------------------------------------

def _raised_cosine_rise(n: int) -> np.ndarray:
    """Half Hann window rising 0 → 1 over n samples."""
    return 0.5 * (1.0 - np.cos(np.pi * np.arange(n) / max(n, 1)))


def _make_asr_envelope(attack: float, sustain: float, decay: float, sr: int) -> np.ndarray:
    n_a = int(attack * sr)
    n_s = int(sustain * sr)
    n_d = int(decay * sr)
    return np.concatenate([
        _raised_cosine_rise(n_a),
        np.ones(n_s),
        _raised_cosine_rise(n_d)[::-1],
    ])


# ---------------------------------------------------------------------------
# Amplitude-only transient
# ---------------------------------------------------------------------------

def generate_event(
    freq: float = 440.0,
    attack: float = 0.5,
    sustain: float = 0.0,
    decay: float = 0.5,
    sr: int = 44100,
    peak_amp: float = 0.8,
) -> tuple[np.ndarray, int]:
    """
    Synthesize a single amplitude transient: a fixed-frequency sine shaped by
    an attack/sustain/decay envelope. Used for transition_transient and live
    playback fallbacks.

    Returns (samples: float32, sample_rate).
    """
    env = _make_asr_envelope(attack, sustain, decay, sr)
    t = np.arange(len(env)) / sr
    carrier = np.sin(2.0 * np.pi * freq * t)
    return (peak_amp * env * carrier).astype(np.float32), sr


# ---------------------------------------------------------------------------
# Amplitude + pitch earcon
# ---------------------------------------------------------------------------

def generate_pitch_event(
    freq_start_hz: float = 300.0,
    freq_end_hz: float = 800.0,
    attack: float = 0.5,
    sustain: float = 0.0,
    decay: float = 0.5,
    sr: int = 44100,
    peak_amp: float = 0.8,
    pitch_scale: str = "mel",
) -> tuple[np.ndarray, int]:
    """
    Synthesize an amplitude + pitch earcon: a frequency sweep shaped by an
    attack/sustain/decay envelope, currently unused by name but available for
    modes wanting a swept (rather than fixed) carrier.

    Frequency trajectory is linear on the mel or ERB scale.  Phase is
    accumulated via cumsum so there are no inter-sample discontinuities.

    pitch_scale: "mel" | "erb" | "linear"
    """
    env = _make_asr_envelope(attack, sustain, decay, sr)
    n = len(env)
    t_norm = np.linspace(0.0, 1.0, n)

    if pitch_scale == "mel":
        m0, m1 = hz_to_mel(freq_start_hz), hz_to_mel(freq_end_hz)
        freq_array = np.array([mel_to_hz(m0 + (m1 - m0) * t) for t in t_norm])
    elif pitch_scale == "erb":
        e0, e1 = hz_to_erb(freq_start_hz), hz_to_erb(freq_end_hz)
        freq_array = np.array([erb_to_hz(e0 + (e1 - e0) * t) for t in t_norm])
    else:
        freq_array = freq_start_hz + (freq_end_hz - freq_start_hz) * t_norm

    carrier = np.sin(2.0 * np.pi * np.cumsum(freq_array) / sr)
    return (peak_amp * env * carrier).astype(np.float32), sr


# ---------------------------------------------------------------------------
# Proximity modification — applied identically to all cue types
# ---------------------------------------------------------------------------

def apply_proximity(
    signal: np.ndarray,
    distance: float,
    max_distance: float = 1.0,
    min_gain_db: float = -20.0,
) -> np.ndarray:
    """
    Distance-based gain rolloff (linear in dB).

    distance=0.0 → no attenuation; distance=max_distance → min_gain_db.
    Consistent rolloff curve across all three cue types ensures proximity
    is not confounded with cue type in the experiment.
    """
    d = float(np.clip(distance, 0.0, max_distance))
    gain_db = min_gain_db * (d / max_distance)
    gain_linear = 10.0 ** (gain_db / 20.0)
    return signal * gain_linear


# ---------------------------------------------------------------------------
# WAV export
# ---------------------------------------------------------------------------

def save_wav(path: str, signal: np.ndarray, sr: int = 44100) -> None:
    """Write a float32 signal as a 32-bit IEEE float WAV file."""
    wav.write(path, sr, signal)
