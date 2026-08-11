"""
The per-frame sonification loop for the offline (folder-based) physics
pipeline: advances through B-scan frames, runs tracking/segmentation, feeds
SonoBox via the session's live state, and collects everything a run needs
for sonification-mode synthesis afterward (class-transition log, continuous
ILM/RPE distance trace, buffered video frames) — see
event_sonification.cue_pipeline.synthesize_all_sonification_modes.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import List

import cv2
import numpy as np

from event_sonification.proximity_cues import classify_region, signed_distances_to_boundaries
from utils.util import handle_video_controls

# Matches the ~11fps pacing handle_video_controls' cv2.waitKey(90) gives the
# interactive path — audio timing (SonoBox's excitation threads) runs on its
# own wall-clock schedule independent of frame speed, so headless runs need
# the same real-time pacing here, just without a GUI backend driving it.
HEADLESS_FRAME_PERIOD_S = 0.09


@dataclass
class FrameLoopOutcome:
    """
    Everything a run_frame_loop() pass collects, for the caller to persist
    and hand to synthesize_all_sonification_modes() afterward.

    Attributes:
        class_changes_log: one dict per tissue-transition event (see
            BaseIOCTSonification.create_class_change_record) — frame index,
            elapsed time, from/to class, needle position.
        distance_trace: one dict per processed frame — elapsed time,
            dist_to_ilm, dist_to_rpe, region, current_class. The continuous
            counterpart to class_changes_log's discrete events.
        video_frames_buffer: (frame, timestamp) pairs buffered for
            utils.sim_viz.write_synced_video, if save_video was set.
    """
    class_changes_log: List[dict] = field(default_factory=list)
    distance_trace: List[dict] = field(default_factory=list)
    video_frames_buffer: List[tuple] = field(default_factory=list)


def run_frame_loop(
    session,
    folder: str,
    frame_files: list,
    seg_files_path: str,
    seg_files: list,
    *,
    remap_with_segmentation: bool,
    dynamic_segs: bool,
    separate_ilm: bool,
    save_video: bool,
    sonification_start_time: float,
    roi_bounds,
    use_confidence_weights: bool,
    jitter_max_hz: float,
    headless: bool,
    recording_path: str,
    segmentation_backend,
) -> FrameLoopOutcome:
    """
    Run every frame in `frame_files` through tracking/segmentation and the
    session's sound model, recording video/audio and the sonification-mode
    inputs (FrameLoopOutcome), until the sequence ends (or, interactively,
    Escape).

    Args:
        session: a pipeline.base.VariableRateIOCTSonifier already past
            initial geometry/sound-model setup (see ioct_sonification.run_sonification).
            Frames are sent to SonoBox via session.transport (a
            transport.ports.SoundEngineTransport) — this function never talks
            to OSC/SonoBox directly.
        folder: the OCT sequence directory being processed.
        frame_files, seg_files_path, seg_files: from
            BaseIOCTSonification.prepare_offline_initial_data's InitialData.
        remap_with_segmentation, dynamic_segs, separate_ilm: tracking/segmentation options.
        save_video: whether to buffer frames for a synced video afterward.
        sonification_start_time: time.time() at session start, for elapsed-time fields.
        roi_bounds: (x0, y0, side_x, side_y), mirrored into session.live_state.
        use_confidence_weights: whether to drive OSC jitter from segmentation confidence.
        jitter_max_hz: ceiling for that confidence-driven jitter.
        headless: if True, skip all cv2 GUI windows and pace frames with
            time.sleep instead of cv2.waitKey (see HEADLESS_FRAME_PERIOD_S).
        recording_path: absolute path SonoBox should write its live WAV
            recording to (sent over OSC on /record/start).
        segmentation_backend: transport.ports.SegmentationBackend used as the
            fallback when a frame has no precomputed segmentation mask (see
            remap_with_segmentation/dynamic_segs).

    Returns:
        FrameLoopOutcome collecting the class-change log, distance trace, and
        buffered video frames from this pass.
    """
    outcome = FrameLoopOutcome()

    prev_class = None
    paused = False
    show_force = True
    audio_started = False
    video_start_time = None
    index = 0

    while index < len(frame_files):
        frame_file, frame = session.load_frame_at_index(folder, frame_files, index)
        if frame is None:
            print(f"Could not load frame: {frame_file}")
            index += 1
            continue

        seg_img_current = None
        global_confidence = 1.0
        if remap_with_segmentation or dynamic_segs:
            seg_file = os.path.join(seg_files_path, seg_files[index]) if index < len(seg_files) else None
            seg_img_current, global_confidence = session.load_runtime_segmentation(
                seg_file,
                fallback_loader=lambda: segmentation_backend.segment(frame_file),
                cls_to_use=(4 if separate_ilm else 2),
            )

        result = session.process_frame_once(
            frame,
            seg_img_current,
            prev_class=prev_class,
            frame_index=index,
            spline_every_n=3,
            f_ilm_scale=1.0 if "injection" in folder.lower() else 0.05,
        )

        if result.class_changed:
            print(f"⚡ Class change detected: {prev_class} → {result.current_class}")
            outcome.class_changes_log.append(
                session.create_class_change_record(
                    index, prev_class, result.current_class, result.needle_tip_pos, sonification_start_time,
                )
            )

        prev_class = result.current_class

        # Continuous ILM/RPE proximity: recorded for the proximity_beep* modes'
        # offline synthesis, and mirrored into session.live_state for
        # sonobox_proximity_rate's live variable-rate excitation.
        dist_to_ilm, dist_to_rpe = signed_distances_to_boundaries(
            result.needle_tip_pos, session.prev_ILM_line, session.prev_RPE_line,
        )
        region = classify_region(dist_to_ilm, dist_to_rpe)
        outcome.distance_trace.append({
            "time": time.time() - sonification_start_time,
            "dist_to_ilm": dist_to_ilm,
            "dist_to_rpe": dist_to_rpe,
            "region": region,
            "current_class": result.current_class,
        })

        if use_confidence_weights:
            c_min = 0.5
            u = np.clip((c_min - global_confidence) / c_min, 0.0, 1.0)
            session.transport.set_jitter(u**2 * jitter_max_hz, 0.1 + u * 0.8, 0.2 + u * 0.3)

        smoothed_f_ilm, smoothed_f_rpe = session.smooth_force_values(result.f_ilm, result.f_rpe, alpha=0.2)
        session.live_state.update(
            node_magnitudes=result.node_magnitudes,
            current_class=result.current_class,
            f_ilm=result.f_ilm,
            f_rpe=result.f_rpe,
            smoothed_f_ilm=smoothed_f_ilm,
            smoothed_f_rpe=smoothed_f_rpe,
            needle_pos=result.needle_tip_pos,
            roi_bounds=roi_bounds,
            dist_to_anatomy=abs(result.dist) if result.dist != 0 else float("inf"),
            dist_to_ilm=dist_to_ilm,
            dist_to_rpe=dist_to_rpe,
            region=region,
            ready=True,
        )

        if not headless:
            cv2.imshow("Video Visualization Tool", frame)

        if save_video:
            video_start_time, audio_started = session.buffer_video_frame(
                outcome.video_frames_buffer,
                frame,
                video_start_time,
                audio_started=audio_started,
                start_audio_callback=lambda: session.transport.start_recording(recording_path),
            )
        elif not audio_started:
            session.transport.start_recording(recording_path)
            audio_started = True

        if headless:
            time.sleep(HEADLESS_FRAME_PERIOD_S)
            index += 1
            continue

        control_result = handle_video_controls(paused, index, len(frame_files), show_force)
        if control_result["exit"]:
            break
        paused = control_result["paused"]
        index = control_result["index"]
        show_force = control_result["show_force"]

    if not headless:
        cv2.destroyAllWindows()
    if audio_started:
        session.transport.stop_recording()

    return outcome
