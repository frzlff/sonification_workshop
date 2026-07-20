"""
Post-run cue synthesis and video muxing for the physics-based entry point
(ioct_sonification.py).

Given the artifacts a single sonification pass produces (the SonoBox
recording, the discrete class-transition log, and the continuous ILM/RPE
distance trace), this module renders whichever cues were requested and mixes
each into its own audio track / video, so the entry point itself only needs
to call synthesize_and_mux_cues() once at the end of a run.
"""
from __future__ import annotations

import os

from psychoacoustics.transition_cues import synthesize_sonobox_matched_cues, synthesize_proximity_cue
from utils.sim_viz import mux_video_audio


def synthesize_and_mux_cues(
    requested_cues: list[str],
    *,
    run_folder_path: str,
    class_changes_log: list,
    distance_trace: list,
    total_duration: float,
    sonification_rate: float,
    save_video: bool,
    run_cue6_subpass,
) -> None:
    """
    Render every requested cue into `{cue}_audio.wav` and, if save_video,
    `video_{cue}.mp4` inside run_folder_path.

    run_cue6_subpass: zero-arg callable that runs Cue 6's second, distance-
    driven SonoBox pass and returns its recording path copied into
    run_folder_path (as "cue6_audio.wav"), or None on failure. Passed in
    rather than imported, since producing it means recursively re-running the
    whole entry-point sonification function — keeping that call out of this
    module avoids a circular import.
    """
    if not requested_cues:
        return

    sonobox_wav = os.path.join(run_folder_path, "recording.wav")

    audio_tracks: dict[str, str] = {}
    if "cue3" in requested_cues:
        # Cue 3 IS the base SonoBox recording (fixed-rate excitation) — nothing to synthesize.
        audio_tracks["cue3"] = sonobox_wav

    for cue_type in [c for c in requested_cues if c not in ("cue3", "cue6")]:
        try:
            output_path = os.path.join(run_folder_path, f"{cue_type}_audio.wav")
            if cue_type in ("cue1", "cue2"):
                synthesize_sonobox_matched_cues(
                    class_changes_log=class_changes_log,
                    sonobox_wav_path=sonobox_wav,
                    total_duration=total_duration,
                    cue_type=cue_type,
                    output_path=output_path,
                )
            else:  # cue4, cue5
                synthesize_proximity_cue(
                    distance_trace=distance_trace,
                    total_duration=total_duration,
                    cue_type=cue_type,
                    output_path=output_path,
                    sonobox_wav_path=sonobox_wav,
                    class_changes_log=class_changes_log,
                    max_pulse_hz=sonification_rate,
                )
            audio_tracks[cue_type] = output_path
        except Exception as e:
            print(f"Error during {cue_type} audio synthesis: {e}")

    if "cue6" in requested_cues:
        print("🔁 Running Cue 6 sub-pass (distance-driven SonoBox excitation rate)...")
        try:
            cue6_audio_path = run_cue6_subpass()
            if cue6_audio_path:
                audio_tracks["cue6"] = cue6_audio_path
                print(f"🎵 Cue 6 audio (distance-driven SonoBox) → {cue6_audio_path}")
        except Exception as e:
            print(f"Error producing Cue 6: {e}")

    if save_video:
        silent_video = os.path.join(run_folder_path, "simulation_video.mp4")
        for label, audio_path in audio_tracks.items():
            if os.path.exists(silent_video) and os.path.exists(audio_path):
                out = os.path.join(run_folder_path, f"video_{label}.mp4")
                try:
                    mux_video_audio(silent_video, audio_path, out)
                    print(f"🎬 Saved {label} video → {out}")
                except Exception as e:
                    print(f"⚠️ Could not mux {label} video: {e}")
