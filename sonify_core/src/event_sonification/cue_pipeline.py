"""
Post-run sonification-mode synthesis and video muxing for the physics-based
entry point (ioct_sonification.py).

Given the artifacts a single sonification pass produces (the SonoBox
recording, the discrete class-transition log, and the continuous ILM/RPE
distance trace), synthesize_all_sonification_modes() renders every mode in
event_sonification.transition_cues.ALL_SONIFICATION_MODES and mixes each into
its own audio track / video, so the entry point only needs to call it once
at the end of a run.
"""
from __future__ import annotations

import os

from event_sonification.transition_cues import (
    TRANSITION_MODES,
    PROXIMITY_BEEP_MODES,
    synthesize_transition_cue,
    synthesize_proximity_cue,
)
from utils.sim_viz import mux_video_audio


def synthesize_all_sonification_modes(
    *,
    run_folder_path: str,
    class_changes_log: list,
    distance_trace: list,
    total_duration: float,
    sonification_rate: float,
    save_video: bool,
    run_sonobox_proximity_rate_subpass,
) -> None:
    """
    Render every sonification mode into `{mode}_audio.wav` and, if
    save_video, `video_{mode}.mp4` inside run_folder_path.

    Modes rendered:
      sonobox_fixed_rate          — this pass's own SonoBox recording, as-is.
      sonobox_proximity_rate      — a second live SonoBox pass with distance-
                                     driven excitation (via run_sonobox_proximity_rate_subpass).
      transition_transient,
      transition_earcon           — synthesize_transition_cue(), from class_changes_log.
      proximity_beep,
      proximity_beep_tissue_pitch — synthesize_proximity_cue(), from distance_trace.

    Args:
        run_folder_path: this run's output directory (already contains
            recording.wav and, if save_video, simulation_video.mp4).
        class_changes_log: session's class-transition events.
        distance_trace: per-frame ILM/RPE distance trace (see pipeline/loop.py).
        total_duration: session duration in seconds, for the proximity modes.
        sonification_rate: this run's fixed A-scan rate — used as the proximity
            beep/excitation modes' rate ceiling, so all modes agree on "how fast
            is fast."
        save_video: whether to also mux each mode into its own video.
        run_sonobox_proximity_rate_subpass: zero-arg callable that runs a second,
            distance-driven SonoBox pass and returns its recording path copied
            into run_folder_path (as "sonobox_proximity_rate_audio.wav"), or
            None on failure. Passed in rather than imported, since producing it
            means recursively re-running the whole entry-point sonification
            function — keeping that call out of this module avoids a circular
            import.
    """
    sonobox_wav = os.path.join(run_folder_path, "recording.wav")

    # sonobox_fixed_rate IS this pass's own recording — nothing to synthesize.
    audio_tracks: dict[str, str] = {"sonobox_fixed_rate": sonobox_wav}

    for mode in TRANSITION_MODES:
        try:
            output_path = os.path.join(run_folder_path, f"{mode}_audio.wav")
            synthesize_transition_cue(
                class_changes_log=class_changes_log,
                sonobox_wav_path=sonobox_wav,
                total_duration=total_duration,
                mode=mode,
                output_path=output_path,
            )
            audio_tracks[mode] = output_path
        except Exception as e:
            print(f"Error during {mode} audio synthesis: {e}")

    for mode in PROXIMITY_BEEP_MODES:
        try:
            output_path = os.path.join(run_folder_path, f"{mode}_audio.wav")
            synthesize_proximity_cue(
                distance_trace=distance_trace,
                total_duration=total_duration,
                mode=mode,
                output_path=output_path,
                sonobox_wav_path=sonobox_wav,
                class_changes_log=class_changes_log,
                max_pulse_hz=sonification_rate,
            )
            audio_tracks[mode] = output_path
        except Exception as e:
            print(f"Error during {mode} audio synthesis: {e}")

    print("🔁 Running sonobox_proximity_rate sub-pass (distance-driven SonoBox excitation rate)...")
    try:
        proximity_rate_audio_path = run_sonobox_proximity_rate_subpass()
        if proximity_rate_audio_path:
            audio_tracks["sonobox_proximity_rate"] = proximity_rate_audio_path
            print(f"🎵 sonobox_proximity_rate audio → {proximity_rate_audio_path}")
    except Exception as e:
        print(f"Error producing sonobox_proximity_rate: {e}")

    if save_video:
        silent_video = os.path.join(run_folder_path, "simulation_video.mp4")
        for mode, audio_path in audio_tracks.items():
            if os.path.exists(silent_video) and os.path.exists(audio_path):
                out = os.path.join(run_folder_path, f"video_{mode}.mp4")
                try:
                    mux_video_audio(silent_video, audio_path, out)
                    print(f"🎬 Saved {mode} video → {out}")
                except Exception as e:
                    print(f"⚠️ Could not mux {mode} video: {e}")
