"""
Class-transition cue playback for Cue 1 and Cue 2.

Triggered on tissue-entry events (needle crossing from class 0 into a tissue class).
Plays asynchronously alongside the SonoBox physics model, or synthesised offline into
a WAV file time-aligned with the video.

Cue 1 — neutral amplitude transient.
         Carrier frequency and timbre are extracted from the SonoBox recording at the
         moment of transition.  No class identity: any entry event sounds like
         "SonoBox right now."

Cue 2 — class-identity earcon.
         Carrier frequency and timbre are the MEDIAN SonoBox spectral profile for the
         entered class, computed across all occurrences in the session.  Each class
         always produces the same timbral cue, letting the listener learn the mapping.

Both cues are loudness-matched to the SonoBox RMS at the transition moment.
Both use additive synthesis (top-N spectral partials) to approximate SonoBox timbre.
"""
from __future__ import annotations

import os
import threading
from collections import defaultdict

import numpy as np
import scipy.io.wavfile as wavfile
import sounddevice as sd
from scipy.signal import find_peaks

from psychoacoustics.generate_cue import generate_event, apply_proximity, _make_asr_envelope
from psychoacoustics.proximity_cues import map_state_to_loudness, map_rpe_relative_pulse_rate

# ── Constants ──────────────────────────────────────────────────────────────────
SR = 44100          # sample rate used throughout
N_PARTIALS = 5      # spectral partials to extract per window
CUE2_SETTLE_S = 0.3  # seconds after transition before sampling Cue 2 class reference

# Cue names produced by the physics-based pipeline's --cue_type mechanism.
# cue3 is the base SonoBox recording (fixed-rate excitation, no synthesis needed).
ALL_CUE_TYPES = ["cue1", "cue2", "cue3", "cue4", "cue5", "cue6"]


def parse_cue_types(cue_type) -> list[str]:
    """
    Normalise --cue_type into an ordered list of cue names. Accepts None, a
    single name, a comma-separated combo ("cue1,cue4"), or "all" (meaning
    every name in ALL_CUE_TYPES).
    """
    if not cue_type:
        return []
    if cue_type == "all":
        return list(ALL_CUE_TYPES)
    return [c.strip() for c in cue_type.split(",") if c.strip()]

# Fallback frequencies for live playback (before SonoBox recording is available)
_CUE1_LIVE_HZ: float = 440.0
_CLASS_LIVE_HZ: dict[int, float] = {2: 330.0, 3: 523.0, 4: 784.0}

_play_lock = threading.Lock()


# ── Live playback (simple sine, used during the session) ───────────────────────

def _play_async(signal: np.ndarray, sr: int) -> None:
    def _worker():
        with _play_lock:
            sd.play(signal, samplerate=sr, blocking=True)
    threading.Thread(target=_worker, daemon=True).start()


def play_cue1(
    current_class: int,
    *,
    attack: float = 0.03,
    sustain: float = 0.0,
    decay: float = 0.08,
    peak_amp: float = 0.8,
    distance: float = 0.0,
    max_distance: float = 1.0,
) -> None:
    """Live Cue 1: neutral transient at a fixed carrier (timbral matching is offline)."""
    signal, sr = generate_event(
        freq=_CUE1_LIVE_HZ, attack=attack, sustain=sustain, decay=decay, peak_amp=peak_amp,
    )
    _play_async(apply_proximity(signal, distance, max_distance=max_distance), sr)


def play_cue2(
    current_class: int,
    *,
    attack: float = 0.03,
    sustain: float = 0.05,
    decay: float = 0.08,
    peak_amp: float = 0.8,
    distance: float = 0.0,
    max_distance: float = 1.0,
) -> None:
    """Live Cue 2: class-specific tone (timbral matching is offline)."""
    freq = _CLASS_LIVE_HZ.get(current_class, _CUE1_LIVE_HZ)
    signal, sr = generate_event(
        freq=freq, attack=attack, sustain=sustain, decay=decay, peak_amp=peak_amp,
    )
    _play_async(apply_proximity(signal, distance, max_distance=max_distance), sr)


# ── Spectral analysis ──────────────────────────────────────────────────────────

def _extract_spectral_partials(
    audio: np.ndarray,
    sr: int,
    start_sec: float,
    window_sec: float = 1.0,
    n_partials: int = N_PARTIALS,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Extract the N strongest spectral partials from a SonoBox audio window.

    Returns:
        freqs    (n_partials,) — partial frequencies in Hz, strongest first
        rel_amps (n_partials,) — relative amplitudes normalised to 1.0 at the peak
        rms      — RMS of the window (for loudness matching)

    Both arrays are zero-padded to length n_partials if fewer peaks are found.
    Falls back to (440 Hz, 1.0) on empty/silent windows.
    """
    _zeros = np.zeros(n_partials, dtype=np.float32)
    _fallback_f = _zeros.copy(); _fallback_f[0] = 440.0
    _fallback_a = _zeros.copy(); _fallback_a[0] = 1.0

    start_s = int(start_sec * sr)
    end_s   = min(start_s + int(window_sec * sr), len(audio))
    if start_s >= len(audio) or (end_s - start_s) < 64:
        return _fallback_f.copy(), _fallback_a.copy(), 0.0

    window = audio[start_s:end_s].astype(np.float32)
    rms = float(np.sqrt(np.mean(window ** 2)))
    if rms < 1e-9:
        return _fallback_f.copy(), _fallback_a.copy(), rms

    # Hann window reduces spectral leakage
    fft_mag = np.abs(np.fft.rfft(window * np.hanning(len(window))))
    freqs_all = np.fft.rfftfreq(len(window), d=1.0 / sr)

    mask = (freqs_all >= 50) & (freqs_all <= 4000)
    f = freqs_all[mask]
    m = fft_mag[mask]
    if len(m) < 3:
        return _fallback_f.copy(), _fallback_a.copy(), rms

    # Minimum 40 Hz separation between peaks
    min_dist = max(1, int(40.0 * len(window) / sr))
    peaks, _ = find_peaks(m, distance=min_dist, height=np.max(m) * 0.05)
    if len(peaks) == 0:
        peaks = np.array([int(np.argmax(m))])

    top = sorted(peaks, key=lambda p: m[p], reverse=True)[:n_partials]

    out_f = _zeros.copy()
    out_a = _zeros.copy()
    for i, p in enumerate(top):
        out_f[i] = float(f[p])
        out_a[i] = float(m[p])
    if out_a[0] > 1e-9:
        out_a /= out_a[0]

    return out_f, out_a, rms


def _compute_class_reference_partials(
    tissue_entries: list[dict],
    audio: np.ndarray,
    sb_sr: int,
    analysis_window_s: float = 1.0,
    settle_s: float = CUE2_SETTLE_S,
    n_partials: int = N_PARTIALS,
) -> dict[int, tuple[np.ndarray, np.ndarray, float]]:
    """
    Compute median spectral partials per tissue class from the SonoBox recording.

    For each entry event into class X, the window [t + settle_s, t + settle_s + window_s]
    is analysed (settle_s lets the physics model stabilise into the new class).
    Partials are then averaged (median) across all occurrences to produce a stable
    class identity signature.

    Returns {class_id: (freqs_hz, rel_amps, median_rms)}.
    """
    per_class: dict[int, list] = defaultdict(list)

    for event in tissue_entries:
        cls = int(event["to_class"])
        t = float(event["time_seconds"]) + settle_s
        freqs, amps, rms = _extract_spectral_partials(audio, sb_sr, t, analysis_window_s, n_partials)
        if rms > 1e-9:
            per_class[cls].append((freqs, amps, rms))

    result: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    for cls, samples in per_class.items():
        all_f   = np.stack([s[0] for s in samples])   # (n_events, n_partials)
        all_a   = np.stack([s[1] for s in samples])
        all_rms = [s[2] for s in samples]

        med_f = np.median(all_f, axis=0).astype(np.float32)
        med_a = np.median(all_a, axis=0).astype(np.float32)
        if med_a[0] > 1e-9:
            med_a /= med_a[0]   # re-normalise after median

        result[cls] = (med_f, med_a, float(np.median(all_rms)))
        print(f"   class {cls}: fundamental={med_f[0]:.1f} Hz  "
              f"partials={[f'{v:.0f}' for v in med_f if v > 0]}  "
              f"median_rms={result[cls][2]:.4f}")

    return result


# ── Timbral synthesis ──────────────────────────────────────────────────────────

def _synthesize_timbral_cue(
    partial_freqs: np.ndarray,
    partial_amps: np.ndarray,
    attack: float,
    sustain: float,
    decay: float,
    sr: int = SR,
) -> np.ndarray:
    """
    Additive synthesis: sum of sinusoids at partial_freqs weighted by partial_amps,
    all shaped by a shared ASR envelope.

    Output is peak-normalised to 1.0; the caller applies RMS-based loudness scaling.
    """
    env = _make_asr_envelope(attack, sustain, decay, sr)
    n   = len(env)
    t   = np.arange(n) / float(sr)

    signal = np.zeros(n, dtype=np.float64)
    for freq, amp in zip(partial_freqs, partial_amps):
        if float(freq) > 1.0 and float(amp) > 1e-9:
            signal += float(amp) * np.sin(2.0 * np.pi * float(freq) * t)

    peak = np.max(np.abs(signal))
    if peak > 1e-9:
        signal /= peak

    return (env * signal).astype(np.float32)


# ── Offline synthesis — SonoBox-matched cues ──────────────────────────────────

def synthesize_sonobox_matched_cues(
    class_changes_log: list,
    sonobox_wav_path: str,
    total_duration: float,
    cue_type: str,
    output_path: str,
    analysis_window_s: float = 1.0,
    sr: int = SR,
) -> None:
    """
    Synthesize Cue 1 or Cue 2 events with timbre, frequency, and loudness matched
    to the SonoBox recording.

    Cue 1 — neutral transient: partials extracted at the transition moment.
             Sounds like "SonoBox right now" — no class information in the cue.
    Cue 2 — class-identity earcon: partials are the MEDIAN SonoBox profile for the
             entered class (computed across all occurrences).  Sounds the same every
             time a given class is entered.

    Loudness: both cues are RMS-normalised to match the SonoBox window at the
    transition timestamp, so the cue blends with the ongoing SonoBox level.

    Falls back to fixed-frequency synthesis if the SonoBox WAV cannot be read.
    """
    try:
        sb_sr, sb_data = wavfile.read(sonobox_wav_path)
    except Exception as e_scipy:
        try:
            import soundfile as sf
            sb_data, sb_sr = sf.read(sonobox_wav_path, always_2d=False)
            sb_data = sb_data.astype(np.float32)
        except Exception as e_sf:
            print(f"⚠️  Cannot read SonoBox WAV (scipy: {e_scipy}; soundfile: {e_sf}); "
                  f"falling back to fixed-frequency synthesis")
            synthesize_transition_audio(class_changes_log, total_duration, cue_type, output_path, sr=sr)
            return

    # Normalise to float32 mono
    if sb_data.ndim > 1:
        sb_data = sb_data[:, 0]
    if np.issubdtype(sb_data.dtype, np.integer):
        sb_data = sb_data.astype(np.float32) / float(np.iinfo(sb_data.dtype).max)
    else:
        sb_data = sb_data.astype(np.float32)

    tissue_entries = [
        e for e in class_changes_log
        if e.get("to_class") != 0
    ]
    print(f"🔬 Analysing {len(tissue_entries)} tissue-entry events for {cue_type} …")

    # Pre-compute per-class partials for Cue 2
    class_refs: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    if cue_type == "cue2" and tissue_entries:
        print("   Computing class reference partials for Cue 2 …")
        class_refs = _compute_class_reference_partials(
            tissue_entries, sb_data, sb_sr, analysis_window_s,
        )

    n_samples = int(total_duration * sr) + sr
    track     = np.zeros(n_samples, dtype=np.float32)

    for event in tissue_entries:
        t_sec       = float(event["time_seconds"])
        target_cls  = int(event["to_class"])

        # --- frequency + timbre ---
        if cue_type == "cue1":
            # Extract partials at the transition moment
            freqs, amps, sb_rms = _extract_spectral_partials(
                sb_data, sb_sr, t_sec, analysis_window_s,
            )
            signal = _synthesize_timbral_cue(freqs, amps, attack=0.03, sustain=0.0, decay=0.08, sr=sr)
        else:
            # Use class reference partials (same profile for every entry into this class)
            if target_cls in class_refs:
                freqs, amps, _ = class_refs[target_cls]
            else:
                freqs, amps, _ = _extract_spectral_partials(sb_data, sb_sr, t_sec, analysis_window_s)
            # RMS at the actual transition moment (loudness = current SonoBox level, not class median)
            _, _, sb_rms = _extract_spectral_partials(sb_data, sb_sr, t_sec, analysis_window_s, n_partials=1)
            signal = _synthesize_timbral_cue(freqs, amps, attack=0.03, sustain=0.05, decay=0.08, sr=sr)

        # --- loudness matching ---
        cue_rms = float(np.sqrt(np.mean(signal ** 2)))
        if cue_rms > 1e-9 and sb_rms > 1e-9:
            signal = signal * (sb_rms / cue_rms)

        offset = int(t_sec * sr)
        end    = min(offset + len(signal), n_samples)
        track[offset:end] += signal[: end - offset]

    peak = np.max(np.abs(track))
    if peak > 1.0:
        track /= peak

    wavfile.write(output_path, sr, track)
    print(f"🎵 Synthesized SonoBox-matched {cue_type} ({len(tissue_entries)} events) → {output_path}")


# ── Offline synthesis — fixed-frequency fallback ──────────────────────────────

def synthesize_transition_audio(
    class_changes_log: list,
    total_duration: float,
    cue_type: str,
    output_path: str,
    sr: int = SR,
) -> None:
    """
    Render transition events using fixed frequencies (fallback — no SonoBox analysis).
    """
    n_samples = int(total_duration * sr) + sr
    track     = np.zeros(n_samples, dtype=np.float32)

    for event in class_changes_log:
        if event.get("to_class") == 0:
            continue
        offset = int(event["time_seconds"] * sr)
        cls    = event["to_class"]

        if cue_type == "cue1":
            signal, _ = generate_event(freq=_CUE1_LIVE_HZ, attack=0.03, sustain=0.0, decay=0.08)
        else:
            signal, _ = generate_event(
                freq=_CLASS_LIVE_HZ.get(cls, _CUE1_LIVE_HZ),
                attack=0.03, sustain=0.05, decay=0.08,
            )

        end = min(offset + len(signal), n_samples)
        track[offset:end] += signal[: end - offset]

    peak = np.max(np.abs(track))
    if peak > 1.0:
        track /= peak

    wavfile.write(output_path, sr, track)
    print(f"🎵 Synthesized {cue_type} (fixed-freq fallback, {len(class_changes_log)} events) → {output_path}")


# ── Offline synthesis — proximity beep cues (Cue 4 / Cue 5) ────────────────────
#
# Unlike Cue 1/2 (one-shot earcons at discrete class-transition events), Cue 4/5
# are continuous: a beep train whose rate and loudness track the needle's
# distance to the ILM/RPE boundaries throughout the whole session. They're
# rendered from a per-frame "distance trace" (see ioct_sonification.py's main
# loop) rather than from class_changes_log alone.
#
# Cue 4 — fixed carrier tone; pure proximity information (rate + loudness).
# Cue 5 — same rate/loudness envelope, but carrier is the per-class SonoBox
#          median spectral profile, computed exactly as for Cue 2 — so pitch
#          carries tissue identity while rate/loudness carry proximity.

_CUE4_CARRIER_HZ = 440.0
_PROXIMITY_MIN_DISTANCE_PX = 20.0
_PROXIMITY_MAX_DISTANCE_PX = 100.0
_PROXIMITY_MIN_PULSE_HZ = 4.0
_PROXIMITY_MAX_PULSE_HZ = 50.0
_PROXIMITY_QUIET_GAIN = 0.06
_PROXIMITY_PLATEAU_GAIN = 1.0
_PROXIMITY_RPE_FALLOFF_PX = 12.0
_PROXIMITY_BEEP_DURATION_S = 0.05
_PROXIMITY_CONTROL_HZ = 400.0  # bumped from 200Hz so beep-onset timing stays precise up to the new 50Hz pulse-rate ceiling


def _build_trace_interpolators(distance_trace: list):
    """
    Build continuous lookups over a per-frame proximity trace:
      dist_to_ilm(t), dist_to_rpe(t) — linear interpolation between frames
      region(t), current_class(t)    — step function (most recent sample <= t)
    """
    times = np.array([e["time"] for e in distance_trace], dtype=np.float64)
    dist_ilm = np.array([e["dist_to_ilm"] for e in distance_trace], dtype=np.float64)
    dist_rpe = np.array([e["dist_to_rpe"] for e in distance_trace], dtype=np.float64)
    regions = [e["region"] for e in distance_trace]
    classes = [e["current_class"] for e in distance_trace]

    # np.interp needs finite bounds; clip inf to a large-but-finite stand-in.
    # The rate/loudness mappings already saturate well before this range, so
    # the exact cap value doesn't matter.
    finite_cap = 1.0e4
    dist_ilm_f = np.clip(dist_ilm, -finite_cap, finite_cap)
    dist_rpe_f = np.clip(dist_rpe, -finite_cap, finite_cap)

    def dist_ilm_at(t):
        return float(np.interp(t, times, dist_ilm_f))

    def dist_rpe_at(t):
        return float(np.interp(t, times, dist_rpe_f))

    def _step_lookup(t, values):
        idx = int(np.searchsorted(times, t, side="right")) - 1
        idx = max(0, min(idx, len(values) - 1))
        return values[idx]

    def region_at(t):
        return _step_lookup(t, regions)

    def class_at(t):
        return _step_lookup(t, classes)

    return dist_ilm_at, dist_rpe_at, region_at, class_at


def _render_beep(freqs, amps, gain: float, sr: int, duration: float = _PROXIMITY_BEEP_DURATION_S) -> np.ndarray:
    """Short percussive tone burst: additive partials shaped by a fast attack/decay envelope."""
    attack = min(0.005, duration * 0.2)
    decay = duration - attack
    env = _make_asr_envelope(attack, 0.0, decay, sr)
    n = len(env)
    t = np.arange(n) / float(sr)

    signal = np.zeros(n, dtype=np.float64)
    for freq, amp in zip(freqs, amps):
        if float(freq) > 1.0 and float(amp) > 1e-9:
            signal += float(amp) * np.sin(2.0 * np.pi * float(freq) * t)

    peak = np.max(np.abs(signal))
    if peak > 1e-9:
        signal /= peak

    return (gain * env * signal).astype(np.float32)


def synthesize_proximity_cue(
    distance_trace: list,
    total_duration: float,
    cue_type: str,
    output_path: str,
    *,
    sonobox_wav_path: str | None = None,
    class_changes_log: list | None = None,
    fixed_carrier_hz: float = _CUE4_CARRIER_HZ,
    min_distance: float = _PROXIMITY_MIN_DISTANCE_PX,
    max_distance: float = _PROXIMITY_MAX_DISTANCE_PX,
    min_pulse_hz: float = _PROXIMITY_MIN_PULSE_HZ,
    max_pulse_hz: float = _PROXIMITY_MAX_PULSE_HZ,
    quiet_gain: float = _PROXIMITY_QUIET_GAIN,
    plateau_gain: float = _PROXIMITY_PLATEAU_GAIN,
    rpe_falloff_distance_px: float = _PROXIMITY_RPE_FALLOFF_PX,
    beep_duration_s: float = _PROXIMITY_BEEP_DURATION_S,
    control_hz: float = _PROXIMITY_CONTROL_HZ,
    sr: int = SR,
) -> None:
    """
    Cue 4 / Cue 5 — continuous proximity beep.

    Beep RATE increases as the needle approaches the ILM (absolute distance,
    while still in the vitreous); once past the ILM, rate tracks *relative*
    depth toward the RPE — dist_to_rpe as a fraction of the local ILM-to-RPE
    thickness — landing at min_pulse_hz right after the ILM crossing and
    ramping to max_pulse_hz at the RPE, same mapping as Cue 6's SonoBox
    excitation rate (see psychoacoustics.proximity_cues.map_rpe_relative_pulse_rate).
    Beep LOUDNESS ramps up approaching the ILM, plateaus between ILM and RPE,
    then falls off quickly once the RPE is crossed (map_state_to_loudness).

    Cue 4 uses one fixed carrier tone for every beep (pure proximity cue, no
    tissue-identity information).
    Cue 5 uses the same rate/loudness envelope, but the carrier is the
    per-class SonoBox spectral profile (median partials), computed exactly as
    for Cue 2 — so pitch tells you *what tissue*, rate/loudness tell you *how
    close*.

    `distance_trace` is a list of per-frame dicts (one per processed OCT
    frame), each with keys: time, dist_to_ilm, dist_to_rpe, region,
    current_class.
    """
    if not distance_trace:
        print(f"⚠️  No proximity trace recorded; skipping {cue_type}")
        return
    if cue_type not in ("cue4", "cue5"):
        raise ValueError(f"synthesize_proximity_cue only handles cue4/cue5, got {cue_type!r}")

    class_refs: dict = {}
    if cue_type == "cue5":
        if not sonobox_wav_path or not os.path.exists(sonobox_wav_path):
            print("⚠️  Cue 5 needs the SonoBox recording for per-class carriers; falling back to fixed carrier")
        else:
            try:
                sb_sr, sb_data = wavfile.read(sonobox_wav_path)
                if sb_data.ndim > 1:
                    sb_data = sb_data[:, 0]
                if np.issubdtype(sb_data.dtype, np.integer):
                    sb_data = sb_data.astype(np.float32) / float(np.iinfo(sb_data.dtype).max)
                else:
                    sb_data = sb_data.astype(np.float32)
                tissue_entries = [e for e in (class_changes_log or []) if e.get("to_class") != 0]
                if tissue_entries:
                    print("   Computing class reference partials for Cue 5 (same method as Cue 2) …")
                    class_refs = _compute_class_reference_partials(tissue_entries, sb_data, sb_sr)
            except Exception as e:
                print(f"⚠️  Could not compute Cue 5 class carriers ({e}); falling back to fixed carrier")

    dist_ilm_at, dist_rpe_at, region_at, class_at = _build_trace_interpolators(distance_trace)

    n_samples = int(total_duration * sr) + sr
    track = np.zeros(n_samples, dtype=np.float32)

    control_dt = 1.0 / control_hz
    n_steps = int(total_duration * control_hz) + 1
    phase = 0.0

    fixed_freqs = np.array([fixed_carrier_hz, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    fixed_amps = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    n_beeps = 0
    for step in range(n_steps):
        t = step * control_dt
        d_ilm = dist_ilm_at(t)
        d_rpe = dist_rpe_at(t)
        region = region_at(t)

        pulse_hz = map_rpe_relative_pulse_rate(
            region, d_ilm, d_rpe,
            min_distance=min_distance, max_distance=max_distance,
            min_freq=min_pulse_hz, max_freq=max_pulse_hz,
        )
        gain = map_state_to_loudness(
            region, d_ilm, d_rpe,
            min_distance=min_distance, max_distance=max_distance,
            quiet_gain=quiet_gain, plateau_gain=plateau_gain,
            rpe_falloff_distance_px=rpe_falloff_distance_px,
        )

        phase += pulse_hz * control_dt
        if phase >= 1.0:
            phase -= 1.0
            if cue_type == "cue5" and class_refs:
                freqs, amps, _ = class_refs.get(class_at(t), (fixed_freqs, fixed_amps, 0.0))
            else:
                freqs, amps = fixed_freqs, fixed_amps

            beep = _render_beep(freqs, amps, gain, sr, duration=beep_duration_s)
            offset = int(t * sr)
            end = min(offset + len(beep), n_samples)
            if end > offset:
                track[offset:end] += beep[: end - offset]
                n_beeps += 1

    peak = np.max(np.abs(track))
    if peak > 1.0:
        track /= peak

    wavfile.write(output_path, sr, track)
    print(f"🎵 Synthesized {cue_type} proximity beep ({n_beeps} beeps) → {output_path}")
