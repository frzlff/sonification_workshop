from pathlib import Path
import subprocess
import shutil
import time
from time import sleep
import cv2
import os
import argparse
import numpy as np
import threading
from pipeline.base import BaseIOCTSonification
from utils.util import load_force_data, handle_video_controls
from osc_communication.sonification_main import set_sonification_params, send_debug_message, start_recording, stop_recording, transmitter
from segmentation.inference import preprocess_and_segment_bscan
from tracking.needle_tracker import NeedleTracker
from utils.sim_viz import *
from utils.util import *
from tracking.extrapolate import extract_line, RPE_LABEL, ILM_LABEL
from utils.processing_utils import kill_process_processing
from psychoacoustics.transition_cues import (
    play_cue1, play_cue2, synthesize_sonobox_matched_cues,
    synthesize_proximity_cue, parse_cue_types,
)
from psychoacoustics.proximity_cues import (
    signed_distances_to_boundaries, classify_region, map_rpe_relative_pulse_rate,
)

def _mux_video_audio(video_path: str, audio_path: str, output_path: str) -> None:
    """Mux a silent video with an audio track using ffmpeg."""
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", audio_path,
            "-c:v", "copy",
            "-c:a", "aac",
            "-shortest",
            output_path,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _repair_wav_header(path: str, search_window: int = 4096) -> None:
    """
    Defensive fixup for a SonoBox recording whose WAV header isn't at offset 0
    — observed occasionally (root cause not fully isolated; Minim's WavWriter
    is third-party/compiled). The file otherwise looks well-formed once the
    real 'RIFF....WAVE' header is found, just preceded by some stray bytes,
    so strip everything before it. No-op if the file already starts cleanly.
    """
    try:
        with open(path, "rb") as f:
            head = f.read(search_window)
        if head[:4] == b"RIFF":
            return
        idx = head.find(b"RIFF")
        if idx <= 0:
            print(f"⚠️  {path} doesn't start with RIFF and no header found in the first {search_window} bytes; leaving as-is")
            return
        print(f"🔧 Repairing WAV header in {path} (stripping {idx} leading bytes before RIFF)")
        with open(path, "rb") as f:
            data = f.read()
        with open(path, "wb") as f:
            f.write(data[idx:])
    except Exception as e:
        print(f"⚠️  Could not check/repair WAV header for {path}: {e}")


class VariableRateIOCTSonifier(BaseIOCTSonification):
    """Offline (folder-based) physics-based sonifier with dual-rate threading."""

    def __init__(self, *, sonification_rate, ilm_rpe_rate, **kwargs):
        super().__init__(sonification_rate=sonification_rate, ilm_rpe_rate=ilm_rpe_rate, **kwargs)
        self._stop_event = threading.Event()
        self._ilm_rpe_stop_event = threading.Event()
        self._timer_thread = None
        self._ilm_rpe_thread = None

    def start_sonification_timer(self, *, ascan_rate_provider=None):
        """
        ascan_rate_provider: optional callable returning the current A-scan
        excitation rate in Hz. When given, the A-scan timer re-reads it every
        iteration instead of using a fixed self.sonification_rate — this is
        how Cue 6 drives SonoBox's excitation cadence from live distance-to-
        ILM/RPE instead of a constant rate. The ILM/RPE timer is unaffected.
        """
        self._stop_event.clear()
        self._ilm_rpe_stop_event.clear()

        def _worker(callback, rate_hz, stop_event, rate_provider=None):
            period = 1.0 / rate_hz
            if rate_provider is None:
                print(f'🎵 Timer started at {rate_hz}Hz ({period * 1000:.1f}ms period)')
            else:
                print(f'🎵 Timer started at variable (distance-driven) rate, starting at {rate_hz}Hz')
            while not stop_event.is_set():
                callback()
                if rate_provider is not None:
                    period = 1.0 / max(rate_provider(), 0.1)
                time.sleep(period)

        self._timer_thread = threading.Thread(
            target=_worker,
            args=(self.a_scan_callback, self.sonification_rate, self._stop_event, ascan_rate_provider),
            daemon=True,
        )
        self._ilm_rpe_thread = threading.Thread(
            target=_worker, args=(self.ilm_rpe_callback, self.ilm_rpe_rate, self._ilm_rpe_stop_event, None), daemon=True,
        )
        self._timer_thread.start()
        self._ilm_rpe_thread.start()

    def stop_sonification_timer(self):
        self._stop_event.set()
        self._ilm_rpe_stop_event.set()
        if self._timer_thread:
            self._timer_thread.join(timeout=1.0)
        if self._ilm_rpe_thread:
            self._ilm_rpe_thread.join(timeout=1.0)
        print('🎵 Sonification timers stopped')


def parameterize_and_sonify_oct(
        folder, 
        num_nodes_x=5, 
        num_nodes_y=60, 
        extend_roi_to_needle_tip=False, 
        add_margin_to_roi=80, 
        sep_f_components=False, 
        remap_with_segmentation=True,
        use_handle_forces=False,
        static_mapping_type="dClass",
        dynamic_detuning=False,
        use_deflection_scaling=True,
        deflection_debug=False,
        use_dynamic_intensity_mapping=True,
        separate_ilm=True,
        refine_with_sam=[],
        ranges="INCREMENTAL",
        dynamic_segs=True,
        simulator_path=Path(__file__).parent / "scripts" / "simulator_script.sh",
        save_video=True,
        use_confidence_weights=True,
        include_retina_in_ilm_rpe_drivers=True,
        thickness_statistic="median",
        target_resolution=(512, 512),  # (width, height) - normalize to injection resolution
        sonification_rate=60.0,  # Hz - A-scan sonification frequency (Cue 3's fixed excitation rate; also the ceiling for Cue 4/5/6's proximity-driven rate)
        ilm_rpe_rate=10.0,  # Hz - ILM/RPE boundary sonification frequency
        use_huber_regressor=True,  # Use Huber regressor instead of polyfit for robust fitting
        max_needle_position_jump=100.0,  # Maximum allowed needle position jump in pixels to prevent artifacts
        cue_type=None,  # None | comma-separated cue names (cue1,cue2,cue4,cue5,cue6) | "all" (all five)
        _cue6_pass=False,  # internal: True when this call IS the Cue 6 distance-driven sub-pass
    ):
    print(f"Visualizing folder: {folder}")
    deforming = False

    if "injection" not in folder.lower():
        extend_roi_to_needle_tip = True
        add_margin_to_roi = 120

    assert static_mapping_type in ["intensity", "dRPE", "dClass"], "static_mapping_type must be 'intensity', 'dRPE' or 'dClass'"
    requested_cues = parse_cue_types(cue_type)
    session = VariableRateIOCTSonifier(
        sonification_rate=sonification_rate,
        ilm_rpe_rate=ilm_rpe_rate,
        num_nodes_x=num_nodes_x,
        num_nodes_y=num_nodes_y,
        extend_roi_to_needle_tip=extend_roi_to_needle_tip,
        add_margin_to_roi=add_margin_to_roi,
        sep_f_components=sep_f_components,
        static_mapping_type=static_mapping_type,
        separate_ilm=separate_ilm,
        ranges=ranges,
        simulator_path=simulator_path,
        include_retina_in_ilm_rpe_drivers=include_retina_in_ilm_rpe_drivers,
        thickness_statistic=thickness_statistic,
        use_confidence_weights=use_confidence_weights,
        target_resolution=target_resolution,
        max_needle_position_jump=max_needle_position_jump,
    )
    print(f"🎵 Sonification rate set to {sonification_rate}Hz, ILM/RPE rate set to {ilm_rpe_rate}Hz")

    initial_data = session.prepare_offline_initial_data(
        folder,
        add_margin_to_roi,
        fallback_loader=lambda frame_path, _: preprocess_and_segment_bscan(frame_path),
    )
    if initial_data is None:
        print(f"No frames found in folder {folder}. Skipping...")
        return

    frame_files = initial_data.frame_files
    seg_files_path = initial_data.seg_files_path
    seg_files = initial_data.seg_files

    # Other control variables
    paused = False
    label = ""
    show_force = True
    prev_class = None
    debug = False
 
    # Control information
    print(f"Found {len(frame_files)} frames")
    print("Controls:")
    print("  Space: Pause/Resume")
    print("  B: Jump to beginning")
    print("  Left Arrow: Previous frame")
    print("  Right Arrow: Next frame")
    print("  G: Toggle Gaussian blur")
    print("  F: Toggle force display mode")
    print("  Escape: Exit")

    index = 0

    frame_0 = initial_data.frame_0
    seg_img_0 = initial_data.seg_img_0
    global_confidence = initial_data.initial_confidence
    scale_x = initial_data.scale_x
    scale_y = initial_data.scale_y
    add_margin_to_roi = initial_data.add_margin_to_roi
    if target_resolution is not None and (abs(scale_x - 1.0) > 0.05 or abs(scale_y - 1.0) > 0.05):
        target_width, target_height = target_resolution
        print(f"🔄 Resizing from {initial_data.original_shape[1]}x{initial_data.original_shape[0]} to {target_width}x{target_height}")
        print(f"   Scale factors: x={scale_x:.3f}, y={scale_y:.3f}")
        print(f"   Scaled add_margin_to_roi: {add_margin_to_roi}")

    geometry = session.prepare_initial_geometry(
        frame_0,
        seg_img_0,
        rpe_thickness_pixels=5 if "injection" in folder.lower() else 3,
        injection_mode="injection" in folder.lower(),
        use_huber_regressor=use_huber_regressor,
        margin=add_margin_to_roi,
        extend_tip=extend_roi_to_needle_tip,
    )
    seg_img_0 = geometry.seg_img_0
    ILM_0 = geometry.ilm_line
    RPE_0 = geometry.rpe_line
    frame_0_rotated = geometry.frame_0_rotated
    seg_0_rotated = geometry.seg_0_rotated
    needle_tip_pos = geometry.needle_tip_pos
    ROI = geometry.roi
    rotated_line_points = geometry.rotated_line_points
    M = session.M
    angle = session.angle

    state = session.state
    target_thickness = session.target_thickness
    prev_thickness = session.prev_thickness.copy()
    prev_ILM_line = session.prev_ILM_line.copy()
    prev_RPE_line = session.prev_RPE_line.copy()

    # === DEFORMATION TRACKING INITIALIZATION ===
    JITTER_MAX_HZ = 4.0

    
    
    # seg_img_0[seg_img_0 == 2] = 4
    seg_colors = [(255,255,0), (0,255,255), (255,0,255), (255,255,255)]
    seg_img_colored = frame_0.copy()
    for i, label in enumerate(np.unique(seg_img_0)):
        if label == 0:
            continue  # skip background
        mask = (seg_img_0 == label).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        color = seg_colors[i % len(seg_colors)]
        cv2.drawContours(seg_img_colored, contours, -1, color, 1)
    
    # Store ROI dimensions needed for dynamic segmentation
    side_x, side_y = None, None

    print("Initial Needle Position and ROI alignment")

    # Show frame_0 and seg_img_0 with cv2
    if debug:
        cv2.imshow("Initial Position 0", frame_0)
        cv2.imshow("Initial Position 0", seg_img_colored)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    seg_0_rotated_rgb = cv2.warpAffine(seg_img_colored, M, (frame_0.shape[1], frame_0.shape[0]))

    # === INITIALIZE ROTATED FRAME THICKNESS TRACKING AFTER M IS DEFINED ===
    # Apply rotation to initial segmentation for accurate thickness measurements
    ILM_0_rotated = extract_line(seg_0_rotated, ILM_LABEL)
    RPE_0_rotated = extract_line(seg_0_rotated, RPE_LABEL)
    baseline_thickness_rotated = RPE_0_rotated - ILM_0_rotated
    prev_thickness_rotated = baseline_thickness_rotated.copy()
    prev_ILM_line_rotated = ILM_0_rotated.copy()
    prev_RPE_line_rotated = RPE_0_rotated.copy()

    if ROI is None:
        x0, y0, side_x, side_y = 0, 0, 1, 1
    else:
        x0, y0, side_x, side_y = ROI
        # Visualize ROI
        frame_with_roi = frame_0_rotated.copy()
        if debug:
            cv2.rectangle(frame_with_roi, (x0, y0), (x0 + side_x, y0 + side_y), (0, 0, 255), 2)
            cv2.polylines(frame_with_roi, [rotated_line_points], False, (0, 255, 0), 1)
            cv2.imshow("ROI Intersection", frame_with_roi)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    """ Initialize Sound Model """
    
    model_setup = session.initialize_sound_model_setup(
        geometry,
        classification_mode="median",
        enforce_consistency=False,
        debug=debug,
    )
    frame_roi = model_setup.frame_roi
    seg_roi = model_setup.seg_roi
    rotated_patch_centers = model_setup.rotated_patch_centers
    patch_centers_class = model_setup.patch_centers_class
    sound_model_config = model_setup.sound_model_config
    RANGE_PARAMS = model_setup.range_params
    masses = model_setup.masses
    stiffnesses = model_setup.stiffnesses
    damping = model_setup.damping
    node_info = model_setup.node_info
    scales = session.scales

    """Start simulator with given path using routine"""
    os.makedirs("inference", exist_ok=True)  # SonoBox saves recording to ./inference/recording.wav
    # Start subprocess in new process group to capture all child processes (Java/Processing)
    simulator_process = session.start_simulator(
        new_process_group=True,
        log_path="sonobox.log",
    )
    """ Visualization before Sonification Loop """
    
    print("Starting Sonification. Close the visualization window to end.")
    # Open Viw until user opens sonification window
    session.show_startup_preview(frame_roi, wait_ms=5000)

    """ Set Physical Parameters and get superimposed node positions"""

    set_sonification_params(sound_model_config, masses, stiffnesses, damping, patch_centers_class.reshape((num_nodes_y, num_nodes_x)))
    send_debug_message("Sonification parameters set.")
    
    print("Beginning Sonification Loop")

    # Initialize fixed ROI parameters for deflection scaling (using the existing ROI calculation)
    # Store both the ROI coordinates and rotation matrix for proper frame alignment
    fixed_roi_params = None
    rotation_matrix = M if M is not None else np.eye(2, 3, dtype=np.float32)  # Store rotation matrix or identity

    # Audio recording will start with first frame to sync with video
    prev_frame = frame_0.copy()

    # Initialize timing for class changes
    sonification_start_time = time.time()
    class_changes_log = []

    # Continuous ILM/RPE proximity trace, used by Cue 4/5 (offline synthesis)
    # and, during a Cue 6 sub-pass, to drive SonoBox's excitation rate live.
    distance_trace = []
    live_boundary_state = {"dist_to_ilm": float("inf"), "dist_to_rpe": float("inf"), "region": "vitreous"}

    def _cue6_ascan_rate_provider():
        return map_rpe_relative_pulse_rate(
            live_boundary_state["region"], live_boundary_state["dist_to_ilm"], live_boundary_state["dist_to_rpe"],
            max_freq=sonification_rate,
        )

    # Initialize parameter tracking for dynamic intensity mapping
    parameter_evolution = {
        'frame_indices': [],
        'timestamps': [],
        'class_averages': {
            'masses': {},      # {class_id: [values_over_time]}
            'stiffnesses': {},
            'damping': {}
        }
    }

    M_t = M.copy() if M is not None else np.eye(2, 3, dtype=np.float32)
    W,H = frame_0.shape[1], frame_0.shape[0]

    del frame_0_rotated, seg_0_rotated, seg_0_rotated_rgb

    # === INITIALIZE NEEDLE TIP TRACKER ===
    # Always create a NeedleTracker but configure it based on dynamic_segs parameter
    tracker = NeedleTracker(
        init_frame=frame_0, 
        tip_pos=get_needle_tip_pos_from_seg(seg_img_0 == 1),
        alpha=0.6,  # Same smoothing as tissue_reorient
        init_segmentation=seg_img_0 if "injection" not in folder.lower() else None
    )
    
    print(f"Using {'segmentation' if dynamic_segs else 'template'}-based needle tracking")
    session.tracker = tracker
    baseline_frame = frame_0.copy()  # Store first frame as baseline for temporal comparison

    # === INITIALIZE SPLINE-BASED LINE FITTING ===
    spline_prior_lines = [ILM_0.copy(), RPE_0.copy()]
    print(f"🔧 Initialized spline-based fitting:")
    print(f"   RPE line: {np.sum(~np.isnan(RPE_0))}/{len(RPE_0)} valid points")
    print(f"   ILM line: {np.sum(~np.isnan(ILM_0))}/{len(ILM_0)} valid points")

    # === INITIALIZE BACKGROUND SPLINE FITTING ===
    session.start_spline_worker(debug=False)
    print("🚀 Started background spline fitting thread")
    
    # === INITIALIZE VIDEO WRITER ===
    video_writer = None
    video_frames_buffer = []  # Buffer frames with timestamps
    video_start_time = None
    if save_video:
        print(f"📹 Dynamic framerate video recording enabled")

    frame_last = None

    audio_started = False  # Flag to track audio recording state

    # Start sonification timer before main loop
    session.start_sonification_timer(
        ascan_rate_provider=_cue6_ascan_rate_provider if _cue6_pass else None,
    )
    print("🎵 Sonification timer started - audio synthesis separated from video processing")
    
    while index < len(frame_files):
        frame_file, frame = session.load_frame_at_index(folder, frame_files, index)
        frame_last = frame
        
        if frame is None:
            print(f"Could not load frame: {frame_file}")
            index += 1
            continue

        # Update label if this frame has one
        # if index in labels.values():
            # label = time_to_labels[index]

        # === NEEDLE POSITION TRACKING & DYNAMIC SEGMENTATION ===
        seg_img_current = None
        if remap_with_segmentation or dynamic_segs:
            seg_file = os.path.join(seg_files_path, seg_files[index]) if index < len(seg_files) else None
            seg_img_current, global_confidence = session.load_runtime_segmentation(
                seg_file,
                fallback_loader=lambda: preprocess_and_segment_bscan(frame_file),
                cls_to_use=(4 if separate_ilm else 2),
            )
        
        # === PER-FRAME SONIFICATION PROCESSING ===
        result = session.process_frame_once(
            frame,
            seg_img_current,
            prev_class=prev_class,
            frame_index=index,
            spline_every_n=3,
            f_ilm_scale=1.0 if "injection" in folder.lower() else 0.05,
        )

        if debug and result.needle_tip_pos[0] is not None:
            cv2.circle(frame, (int(result.needle_tip_pos[0]), int(result.needle_tip_pos[1])), 8, (0, 255, 0), 2)
            cv2.putText(frame, f"Tip: ({result.needle_tip_pos[0]:.1f}, {result.needle_tip_pos[1]:.1f})",
                       (int(result.needle_tip_pos[0]) + 10, int(result.needle_tip_pos[1]) - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        if result.class_changed:
            print(f"⚡ Class change detected: {prev_class} → {result.current_class}")
            class_changes_log.append(
                session.create_class_change_record(
                    index, prev_class, result.current_class, result.needle_tip_pos, sonification_start_time,
                )
            )
            if len(requested_cues) == 1 and result.current_class != 0:
                if requested_cues[0] == "cue1":
                    play_cue1(result.current_class)
                elif requested_cues[0] == "cue2":
                    play_cue2(result.current_class)

        prev_class = result.current_class

        # === CONTINUOUS ILM/RPE PROXIMITY TRACE (Cue 4/5/6) ===
        dist_to_ilm, dist_to_rpe = signed_distances_to_boundaries(
            result.needle_tip_pos, session.prev_ILM_line, session.prev_RPE_line,
        )
        region = classify_region(dist_to_ilm, dist_to_rpe)
        live_boundary_state["dist_to_ilm"] = dist_to_ilm
        live_boundary_state["dist_to_rpe"] = dist_to_rpe
        live_boundary_state["region"] = region
        distance_trace.append({
            "time": time.time() - sonification_start_time,
            "dist_to_ilm": dist_to_ilm,
            "dist_to_rpe": dist_to_rpe,
            "region": region,
            "current_class": result.current_class,
        })

        # Confidence-based jitter (caller-specific)
        if use_confidence_weights:
            C_min = 0.5
            u = np.clip((C_min - global_confidence) / C_min, 0.0, 1.0)
            transmitter.oscTransmittProc_SetJitter(u**2 * JITTER_MAX_HZ, 0.1 + u * 0.8, 0.2 + u * 0.3)

        smoothed_f_ilm, smoothed_f_rpe = session.smooth_force_values(result.f_ilm, result.f_rpe, alpha=0.2)
        session.live_state.update(
            node_magnitudes=result.node_magnitudes,
            current_class=result.current_class,
            f_ilm=result.f_ilm,
            f_rpe=result.f_rpe,
            smoothed_f_ilm=smoothed_f_ilm,
            smoothed_f_rpe=smoothed_f_rpe,
            needle_pos=result.needle_tip_pos,
            roi_bounds=(x0, y0, side_x, side_y),
            dist_to_anatomy=abs(result.dist) if result.dist != 0 else float("inf"),
            ready=True,
        )
        
        ## Other frame info for debugging
        # draw_information(frame,
        #                  index,
        #                  frame_files,
        #                  label,
        #                  force_data,
        #                  show_force,
        #                  rotated_patch_centers,
        #                  patch_centers_class,
        #                  debug=debug
        # )
        

        ## CONTROLS
        cv2.imshow('Video Visualization Tool', frame)
        # Show overlay of segmentation: ILM is yellow, RPE is blue and needle is red
        # Everything else is 0 (black)
        display_frame = frame  # Default to original frame
        # if seg_img_orig is not None:
        #     overlay = np.zeros_like(frame)
        #     overlay[seg_img_orig == ILM_LABEL] = (0, 255, 255)  # Yellow for ILM
        #     overlay[seg_img_orig == RPE_LABEL] = (255, 0, 0)    # Blue for RPE
        #     if needle_tip_pos[0] is not None and needle_tip_pos[1] is not None:
        #         cv2.circle(overlay, (int(needle_tip_pos[0]), int(needle_tip_pos[1])), 8, (0, 0, 255), -1)  # Red for needle tip
        #     blended = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
        #     display_frame = blended  # Use blended frame for both display and recording
        #     cv2.imshow('Video Visualization Tool', blended)
        
        # Record frame with timestamp for dynamic video
        if save_video:
            video_start_time, audio_started = session.buffer_video_frame(
                video_frames_buffer,
                display_frame,
                video_start_time,
                audio_started=audio_started,
                start_audio_callback=start_recording,
            )
        
        # Handle controls and get updated state
        control_result = handle_video_controls(
            paused, index, len(frame_files), show_force
        )
        
        # Unpack results
        should_exit = control_result['exit']
        paused = control_result['paused']
        index = control_result['index']
        show_force = control_result['show_force']
        
        # Break if exit was requested
        if should_exit:
            break
    
    cv2.destroyAllWindows()
    
    # Stop audio recording immediately when loop exits to match video timing
    if audio_started:
        stop_recording()

    # Clean up sonification timer
    session.stop_sonification_timer()
    
    # Create run folder first to save video there
    folder_name = os.path.basename(folder)
    config = SonificationConfig(
        script_type=folder_name,  # Use folder name instead of generic tracking type
        num_nodes_x=num_nodes_x, num_nodes_y=num_nodes_y,
        extend_roi_to_needle_tip=extend_roi_to_needle_tip,
        add_margin_to_roi=add_margin_to_roi,
        sep_f_components=sep_f_components,
        remap_with_segmentation=remap_with_segmentation,
        use_handle_forces=use_handle_forces,
        static_mapping_type=static_mapping_type,
        dynamic_detuning=dynamic_detuning,
        use_deflection_scaling=use_deflection_scaling,
        deflection_debug=deflection_debug,
        separate_ilm=separate_ilm,
        refine_with_sam=refine_with_sam,
        ranges=ranges,
        simulator_path=simulator_path,
        use_dynamic_intensity_mapping=use_dynamic_intensity_mapping,
        # Pass computed data with appropriate defaults
        has_needle=True,  # Manual tracking assumes needle presence
        is_synthetic=False,  # Manual tracking uses real data
        ROI=ROI if 'ROI' in locals() else None,
        angle=0,  # Default angle
        needle_tip_pos=needle_tip_pos if 'needle_tip_pos' in locals() else (None, None),
        RANGE_PARAMS=RANGE_PARAMS if 'RANGE_PARAMS' in locals() else None,
        masses=masses if 'masses' in locals() else None,
        stiffnesses=stiffnesses if 'stiffnesses' in locals() else None,
        damping=damping if 'damping' in locals() else None,
        seg_img_0=seg_img_0 if 'seg_img_0' in locals() else None,
        patch_centers_class=patch_centers_class if 'patch_centers_class' in locals() else None,
        parameter_evolution=parameter_evolution if 'parameter_evolution' in locals() else None
    )
    
    run_folder_path = create_run_folder_and_save_data(
        folder="inference",
        sonification_start_time=sonification_start_time,
        class_changes_log=class_changes_log,
        sound_model_config=sound_model_config if 'sound_model_config' in locals() else None,
        config=config,
        sample_name=folder.split(os.sep)[-1]
    )
    
    # Create dynamic framerate video and save to run folder
    if save_video and len(video_frames_buffer) > 1:
        print(f"🎬 Creating synced video with {len(video_frames_buffer)} frames...")
        
        # Calculate dynamic framerate based on actual viewing time
        total_time = video_frames_buffer[-1][1] - video_frames_buffer[0][1]
        if total_time > 0:
            avg_framerate = len(video_frames_buffer) / total_time
            # Clamp framerate to reasonable bounds
            avg_framerate = max(5.0, min(avg_framerate, 60.0))
        else:
            avg_framerate = 30.0
        
        # Get video dimensions from first frame
        height, width = video_frames_buffer[0][0].shape[:2]
        video_filename = os.path.join(run_folder_path, 'simulation_video.mp4')
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(video_filename, fourcc, avg_framerate, (width, height))
        
        # Write all buffered frames
        for frame, timestamp in video_frames_buffer:
            video_writer.write(frame)
        
        video_writer.release()
        
        # Save timing metadata for audio synchronization
        timing_file = os.path.join(run_folder_path, 'video_timing.json')
        timing_data = {
            'total_frames': len(video_frames_buffer),
            'total_duration_seconds': total_time,
            'average_framerate': avg_framerate,
            'frame_timestamps': [timestamp for _, timestamp in video_frames_buffer],
            'video_filename': 'synced_visualization.mp4'
        }
        
        import json
        with open(timing_file, 'w') as f:
            json.dump(timing_data, f, indent=2)
        
        print(f"📹 Synced video saved: {video_filename}")
        print(f"⏱️  Video duration: {total_time:.2f}s at {avg_framerate:.1f} FPS")
        print(f"📋 Timing data saved: {timing_file}")
    elif save_video:
        print("⚠️ No video frames recorded or insufficient frames for video creation")
    
    # Stop background spline fitting thread
    print("🛑 Stopping background spline fitting thread...")
    try:
        session.stop_spline_worker(timeout=2.0)
    except Exception as e:
        print(f"⚠️  Warning during thread cleanup: {e}")

    # Poll until SonoBox recording file has a stable size (WAV finalized) before killing.
    # Minim's WavWriter streams samples then seeks back to rewrite the RIFF header once
    # recording stops; killing the process mid-rewrite corrupts that header. Require
    # several consecutive stable readings plus a grace period, not just one match, so we
    # don't kill during that rewrite window (this runs twice per Cue 6 invocation, so it's
    # worth being conservative here).
    _recording_src = os.path.join("inference", "recording.wav")
    _prev_size = -1
    _stable_count = 0
    for _ in range(30):  # up to 15 s
        sleep(0.5)
        if os.path.exists(_recording_src):
            _sz = os.path.getsize(_recording_src)
            if _sz > 0 and _sz == _prev_size:
                _stable_count += 1
                if _stable_count >= 3:
                    print(f"🎙️  Recording finalized ({_sz} bytes)")
                    break
            else:
                _stable_count = 0
            _prev_size = _sz
    sleep(1.5)  # extra grace period for WAV header finalization before terminating
    kill_process_processing(simulator_process)

    sonobox_log_src = "sonobox.log"
    if os.path.exists(sonobox_log_src):
        shutil.move(sonobox_log_src, os.path.join(run_folder_path, "sonobox.log"))
    if os.path.exists(_recording_src):
        _repair_wav_header(_recording_src)
    try:
        move_recording_and_generate_spectrogram(
            run_folder_path=run_folder_path,
            class_changes_log=class_changes_log,
            sonification_start_time=sonification_start_time
        )
    except Exception as e:
        print(f"Error during recording move/spectrogram generation: {e}")

    if _cue6_pass:
        # This call IS the Cue 6 sub-pass (variable-rate SonoBox excitation).
        # The outer call pulls recording.wav out of run_folder_path itself;
        # no cue synthesis or further recursion happens from here.
        return run_folder_path

    if requested_cues:
        sonobox_wav = os.path.join(run_folder_path, "recording.wav")
        if save_video and len(video_frames_buffer) > 1:
            total_time = video_frames_buffer[-1][1] - video_frames_buffer[0][1]
        else:
            total_time = time.time() - sonification_start_time

        audio_tracks = {}
        if "cue3" in requested_cues:
            # Cue 3 IS the base SonoBox recording (fixed-rate excitation) — nothing to synthesize.
            audio_tracks["cue3"] = sonobox_wav

        for ct in [c for c in requested_cues if c not in ("cue3", "cue6")]:
            try:
                output_path = os.path.join(run_folder_path, f"{ct}_audio.wav")
                if ct in ("cue1", "cue2"):
                    synthesize_sonobox_matched_cues(
                        class_changes_log=class_changes_log,
                        sonobox_wav_path=sonobox_wav,
                        total_duration=total_time,
                        cue_type=ct,
                        output_path=output_path,
                    )
                else:  # cue4, cue5
                    synthesize_proximity_cue(
                        distance_trace=distance_trace,
                        total_duration=total_time,
                        cue_type=ct,
                        output_path=output_path,
                        sonobox_wav_path=sonobox_wav,
                        class_changes_log=class_changes_log,
                        max_pulse_hz=sonification_rate,
                    )
                audio_tracks[ct] = output_path
            except Exception as e:
                print(f"Error during {ct} audio synthesis: {e}")

        if "cue6" in requested_cues:
            # Cue 6 needs its own live SonoBox session (excitation rate driven
            # by distance instead of a fixed clock) — a second, independent
            # pass through the same frames. Its silent video is identical to
            # this pass's (tracking/segmentation don't depend on SonoBox's
            # excitation), so we only need its recording, not its video.
            #
            # Belt-and-suspenders: kill_process_processing() above sends
            # SIGTERM/SIGKILL but can return before the OS has fully torn the
            # process down. Both passes write to the same staging path
            # (inference/recording.wav); if pass 1's process is still alive
            # when pass 2 starts a fresh one there, their writes interleave
            # and corrupt the WAV header. Actively wait for the process group
            # to be gone before starting the second SonoBox instance.
            try:
                _pass1_pgid = os.getpgid(simulator_process.pid)
                for _ in range(25):  # up to 5s
                    try:
                        os.killpg(_pass1_pgid, 0)
                    except (OSError, ProcessLookupError):
                        break
                    sleep(0.2)
                else:
                    print("⚠️  Pass 1's SonoBox process group did not fully exit within 5s")
            except (OSError, ProcessLookupError):
                pass  # already gone

            print("🔁 Running Cue 6 sub-pass (distance-driven SonoBox excitation rate)...")
            try:
                cue6_run_folder = parameterize_and_sonify_oct(
                    folder,
                    num_nodes_x=num_nodes_x, num_nodes_y=num_nodes_y,
                    extend_roi_to_needle_tip=extend_roi_to_needle_tip, add_margin_to_roi=add_margin_to_roi,
                    sep_f_components=sep_f_components, remap_with_segmentation=remap_with_segmentation,
                    use_handle_forces=use_handle_forces, static_mapping_type=static_mapping_type,
                    dynamic_detuning=dynamic_detuning, use_deflection_scaling=use_deflection_scaling,
                    deflection_debug=deflection_debug, use_dynamic_intensity_mapping=use_dynamic_intensity_mapping,
                    separate_ilm=separate_ilm, refine_with_sam=refine_with_sam, ranges=ranges,
                    # save_video must stay True here: audio recording is only started via the
                    # save_video-gated buffer_video_frame() callback in the main loop below, so
                    # disabling video would silently disable recording too. Its (identical, since
                    # tracking doesn't depend on SonoBox excitation) video is discarded afterwards.
                    dynamic_segs=dynamic_segs, simulator_path=simulator_path, save_video=True,
                    use_confidence_weights=use_confidence_weights,
                    include_retina_in_ilm_rpe_drivers=include_retina_in_ilm_rpe_drivers,
                    thickness_statistic=thickness_statistic, target_resolution=target_resolution,
                    sonification_rate=sonification_rate, ilm_rpe_rate=ilm_rpe_rate,
                    use_huber_regressor=use_huber_regressor, max_needle_position_jump=max_needle_position_jump,
                    cue_type=None, _cue6_pass=True,
                )
                cue6_recording = os.path.join(cue6_run_folder, "recording.wav")
                if os.path.exists(cue6_recording):
                    cue6_audio_path = os.path.join(run_folder_path, "cue6_audio.wav")
                    shutil.copy2(cue6_recording, cue6_audio_path)
                    audio_tracks["cue6"] = cue6_audio_path
                    print(f"🎵 Cue 6 audio (distance-driven SonoBox) → {cue6_audio_path}")
                else:
                    print(f"⚠️  Cue 6 sub-pass produced no recording at {cue6_recording}")
                shutil.rmtree(cue6_run_folder, ignore_errors=True)
            except Exception as e:
                print(f"Error producing Cue 6: {e}")

        if save_video:
            silent_video = os.path.join(run_folder_path, "simulation_video.mp4")
            for label, audio_path in audio_tracks.items():
                if os.path.exists(silent_video) and os.path.exists(audio_path):
                    out = os.path.join(run_folder_path, f"video_{label}.mp4")
                    try:
                        _mux_video_audio(silent_video, audio_path, out)
                        print(f"🎬 Saved {label} video → {out}")
                    except Exception as e:
                        print(f"⚠️ Could not mux {label} video: {e}")

    return run_folder_path  # Return the path for potential further use


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Video Visualization Tool")
    parser.add_argument("--folder_mode", default="single", help="Mode: 'single' for single folder, 'batch' for batch processing")
    parser.add_argument("root_folder", help="Path to the root folder containing video frame subfolders")
    parser.add_argument("--refine_with_sam", nargs='+', help="Masks to refine")
    parser.add_argument("--use_dynamic_intensity_mapping", action="store_true", default=False,  # Changed to False for performance
                       help="Enable dynamic intensity-based mass mapping for deformation capture")
    parser.add_argument("--ranges", default="SETUP_SPLINES", help="Parameter ranges configuration")
    parser.add_argument("--dynamic_segs", action="store_true", default=True,
                       help="Use segmentation-based needle tracking instead of template matching")
    parser.add_argument("--simulator_path", default=str(Path(__file__).parent / "scripts" / "simulator_script.sh"))
    parser.add_argument("--save_video", action="store_true", default=True,
                       help="Save the visualization as an MP4 video file")
    parser.add_argument("--sonification_rate", type=float, default=25.0,
                       help="A-scan sonification frequency in Hz — Cue 3's fixed excitation rate, and the "
                            "ceiling for Cue 4/5/6's proximity-driven rate (default: 25.0)")
    parser.add_argument("--ilm_rpe_rate", type=float, default=12.0,
                       help="ILM/RPE boundary sonification frequency in Hz (default: 10.0)")
    parser.add_argument("--max_needle_jump", type=float, default=100.0,
                       help="Maximum allowed needle position jump in pixels to prevent artifacts from noise (default: 100.0)")
    parser.add_argument("--cue_type", default=None,
                       help="Comma-separated cue types to generate: cue1, cue2, cue3, cue4, cue5, "
                            "cue6, or 'all' for all six. cue1/cue2: one-shot transition earcons. "
                            "cue3: the base SonoBox recording (fixed-rate excitation, see "
                            "--sonification_rate). cue4/cue5: continuous proximity beep "
                            "(rate 4-50Hz + loudness driven by distance to ILM/RPE; cue5 also "
                            "varies carrier pitch by tissue class, same method as cue2). "
                            "cue6: SonoBox's own excitation rate driven by that same distance, "
                            "4-50Hz (a second live pass).")
    args = parser.parse_args()
    
    if args.folder_mode == "single":
        parameterize_and_sonify_oct(
            args.root_folder,
            refine_with_sam=args.refine_with_sam or [],
            use_dynamic_intensity_mapping=args.use_dynamic_intensity_mapping,
            ranges=args.ranges,
            dynamic_segs=args.dynamic_segs,
            simulator_path=args.simulator_path,
            save_video=args.save_video,
            sonification_rate=args.sonification_rate,
            ilm_rpe_rate=args.ilm_rpe_rate,
            max_needle_position_jump=args.max_needle_jump,
            cue_type=args.cue_type,
        )
    else:
        for folder_name in os.listdir(args.root_folder):
            folder_path = os.path.join(args.root_folder, folder_name)
            if "Sample01" in folder_path:
                continue
            if "segmentation" in folder_path.lower():
                continue
            if os.path.isdir(folder_path):
                parameterize_and_sonify_oct(
                    folder_path,
                    refine_with_sam=args.refine_with_sam or [],
                    use_dynamic_intensity_mapping=args.use_dynamic_intensity_mapping,
                    ranges=args.ranges,
                    dynamic_segs=args.dynamic_segs,
                    simulator_path=args.simulator_path,
                    save_video=args.save_video,
                    sonification_rate=args.sonification_rate,
                    ilm_rpe_rate=args.ilm_rpe_rate,
                    max_needle_position_jump=args.max_needle_jump,
                    cue_type=args.cue_type,
                )
                sleep(5)
