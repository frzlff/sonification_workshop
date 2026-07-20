"""
Physics-based iOCT sonification entry point.

Drives SonoBox (the Processing physical-model sound engine) frame-by-frame
through an OCT B-scan sequence, and can additionally render up to six
sonification cues from that single pass — see sonify_core/README.md for what
each cue does. This script is intentionally just orchestration: session
setup, the frame loop, and cue synthesis all live in pipeline/, utils/, and
psychoacoustics/ — see those modules for the actual mechanics.
"""
import argparse
import os
import shutil
import time
from pathlib import Path
from time import sleep

from pipeline.base import VariableRateIOCTSonifier
from pipeline.loop import run_frame_loop
from osc_communication.sonification_main import set_sonification_params, send_debug_message
from segmentation.inference import preprocess_and_segment_bscan
from tracking.needle_tracker import NeedleTracker
from utils.util import get_needle_tip_pos_from_seg
from utils.sim_viz import (
    SonificationConfig,
    create_run_folder_and_save_data,
    move_recording_and_generate_spectrogram,
    write_synced_video,
)
from utils.processing_utils import finalize_simulator_and_recording, wait_for_process_group_exit
from psychoacoustics.transition_cues import parse_cue_types
from psychoacoustics.cue_pipeline import synthesize_and_mux_cues

DEFAULT_SIMULATOR_PATH = str(Path(__file__).parent / "scripts" / "simulator_script.sh")
RECORDING_STAGING_PATH = os.path.join("inference", "recording.wav")
JITTER_MAX_HZ = 4.0


def run_sonification(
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
        simulator_path=DEFAULT_SIMULATOR_PATH,
        save_video=True,
        use_confidence_weights=True,
        include_retina_in_ilm_rpe_drivers=True,
        thickness_statistic="median",
        target_resolution=(512, 512),  # (width, height) - normalize to injection resolution
        sonification_rate=60.0,  # Hz - A-scan sonification frequency (Cue 3's fixed excitation rate; also the ceiling for Cue 4/5/6's proximity-driven rate)
        ilm_rpe_rate=10.0,  # Hz - ILM/RPE boundary sonification frequency
        use_huber_regressor=True,  # Use Huber regressor instead of polyfit for robust fitting
        max_needle_position_jump=100.0,  # Maximum allowed needle position jump in pixels to prevent artifacts
        cue_type=None,  # None | comma-separated cue names (cue1,cue2,cue3,cue4,cue5,cue6) | "all"
        headless=False,  # Skip all GUI windows; SonoBox is started/stopped automatically either way
        _cue6_pass=False,  # internal: True when this call IS the Cue 6 distance-driven sub-pass
    ):
    # Snapshot of every argument as passed, used verbatim to launch Cue 6's
    # recursive sub-pass later (only cue_type/headless/_cue6_pass differ).
    call_kwargs = dict(locals())
    call_kwargs.pop("folder")

    print(f"Visualizing folder: {folder}")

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
    print(f"Found {len(initial_data.frame_files)} frames")

    geometry = session.prepare_initial_geometry(
        initial_data.frame_0,
        initial_data.seg_img_0,
        rpe_thickness_pixels=5 if "injection" in folder.lower() else 3,
        injection_mode="injection" in folder.lower(),
        use_huber_regressor=use_huber_regressor,
        margin=initial_data.add_margin_to_roi,
        extend_tip=extend_roi_to_needle_tip,
    )
    roi_bounds = geometry.roi if geometry.roi is not None else (0, 0, 1, 1)

    model_setup = session.initialize_sound_model_setup(
        geometry, classification_mode="median", enforce_consistency=False, debug=False,
    )

    session.tracker = NeedleTracker(
        init_frame=initial_data.frame_0,
        tip_pos=get_needle_tip_pos_from_seg(geometry.seg_img_0 == 1),
        alpha=0.6,  # Same smoothing as tissue_reorient
        init_segmentation=geometry.seg_img_0 if "injection" not in folder.lower() else None,
    )
    print(f"Using {'segmentation' if dynamic_segs else 'template'}-based needle tracking")

    session.start_spline_worker(debug=False)
    print("🚀 Started background spline fitting thread")

    os.makedirs("inference", exist_ok=True)  # SonoBox saves its recording to ./inference/recording.wav
    simulator_process = session.start_simulator(new_process_group=True, log_path="sonobox.log")
    print("Starting Sonification." if headless else "Starting Sonification. Close the visualization window to end.")
    session.show_startup_preview(model_setup.frame_roi, wait_ms=5000, headless=headless)

    set_sonification_params(
        model_setup.sound_model_config, model_setup.masses, model_setup.stiffnesses, model_setup.damping,
        model_setup.patch_centers_class.reshape((num_nodes_y, num_nodes_x)),
    )
    send_debug_message("Sonification parameters set.")

    print("Beginning Sonification Loop")
    sonification_start_time = time.time()
    session.start_sonification_timer(
        ascan_rate_provider=session.cue6_ascan_rate_provider(max_freq=sonification_rate) if _cue6_pass else None,
    )
    print("🎵 Sonification timer started - audio synthesis separated from video processing")

    outcome = run_frame_loop(
        session,
        folder,
        initial_data.frame_files,
        initial_data.seg_files_path,
        initial_data.seg_files,
        remap_with_segmentation=remap_with_segmentation,
        dynamic_segs=dynamic_segs,
        separate_ilm=separate_ilm,
        save_video=save_video,
        sonification_start_time=sonification_start_time,
        roi_bounds=roi_bounds,
        use_confidence_weights=use_confidence_weights,
        jitter_max_hz=JITTER_MAX_HZ,
        requested_cues=requested_cues,
        headless=headless,
    )

    session.stop_sonification_timer()

    config = SonificationConfig(
        script_type=os.path.basename(folder),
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
        has_needle=True,  # Manual tracking assumes needle presence
        is_synthetic=False,  # Manual tracking uses real data
        ROI=geometry.roi,
        angle=0,
        needle_tip_pos=geometry.needle_tip_pos,
        RANGE_PARAMS=model_setup.range_params,
        masses=model_setup.masses,
        stiffnesses=model_setup.stiffnesses,
        damping=model_setup.damping,
        seg_img_0=geometry.seg_img_0,
        patch_centers_class=model_setup.patch_centers_class,
        parameter_evolution=None,
    )
    run_folder_path = create_run_folder_and_save_data(
        folder="inference",
        sonification_start_time=sonification_start_time,
        class_changes_log=outcome.class_changes_log,
        sound_model_config=model_setup.sound_model_config,
        config=config,
        sample_name=folder.split(os.sep)[-1],
    )

    video_path, video_duration = (None, 0.0)
    if save_video:
        video_path, video_duration = write_synced_video(run_folder_path, outcome.video_frames_buffer)

    print("🛑 Stopping background spline fitting thread...")
    try:
        session.stop_spline_worker(timeout=2.0)
    except Exception as e:
        print(f"⚠️  Warning during thread cleanup: {e}")

    finalize_simulator_and_recording(
        simulator_process, staging_recording_path=RECORDING_STAGING_PATH, run_folder_path=run_folder_path,
    )
    try:
        move_recording_and_generate_spectrogram(
            run_folder_path=run_folder_path,
            class_changes_log=outcome.class_changes_log,
            sonification_start_time=sonification_start_time,
        )
    except Exception as e:
        print(f"Error during recording move/spectrogram generation: {e}")

    if _cue6_pass:
        # This call IS the Cue 6 sub-pass; the outer call pulls recording.wav
        # out of run_folder_path itself, no cue synthesis happens from here.
        return run_folder_path

    if requested_cues:
        total_duration = video_duration if video_path else (time.time() - sonification_start_time)

        def run_cue6_subpass():
            # Belt-and-suspenders: make sure this pass's SonoBox process is
            # fully gone before starting a second instance on the same
            # staging path (inference/recording.wav) — see
            # wait_for_process_group_exit's docstring for why.
            wait_for_process_group_exit(simulator_process)
            cue6_run_folder = run_sonification(
                folder, **{**call_kwargs, "cue_type": None, "_cue6_pass": True},
            )
            cue6_recording = os.path.join(cue6_run_folder, "recording.wav")
            cue6_audio_path = None
            if os.path.exists(cue6_recording):
                cue6_audio_path = os.path.join(run_folder_path, "cue6_audio.wav")
                shutil.copy2(cue6_recording, cue6_audio_path)
            else:
                print(f"⚠️  Cue 6 sub-pass produced no recording at {cue6_recording}")
            shutil.rmtree(cue6_run_folder, ignore_errors=True)
            return cue6_audio_path

        synthesize_and_mux_cues(
            requested_cues,
            run_folder_path=run_folder_path,
            class_changes_log=outcome.class_changes_log,
            distance_trace=outcome.distance_trace,
            total_duration=total_duration,
            sonification_rate=sonification_rate,
            save_video=save_video,
            run_cue6_subpass=run_cue6_subpass,
        )

    return run_folder_path


def _run_batch(root_folder, **kwargs):
    for folder_name in os.listdir(root_folder):
        folder_path = os.path.join(root_folder, folder_name)
        if "Sample01" in folder_path or "segmentation" in folder_path.lower():
            continue
        if os.path.isdir(folder_path):
            run_sonification(folder_path, **kwargs)
            sleep(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Physics-based iOCT sonification")
    parser.add_argument("--folder_mode", default="single", help="Mode: 'single' for single folder, 'batch' for batch processing")
    parser.add_argument("root_folder", help="Path to the root folder containing video frame subfolders")
    parser.add_argument("--refine_with_sam", nargs="+", help="Masks to refine")
    parser.add_argument("--use_dynamic_intensity_mapping", action="store_true", default=False,
                       help="Enable dynamic intensity-based mass mapping for deformation capture")
    parser.add_argument("--ranges", default="SETUP_SPLINES", help="Parameter ranges configuration")
    parser.add_argument("--dynamic_segs", action="store_true", default=True,
                       help="Use segmentation-based needle tracking instead of template matching")
    parser.add_argument("--simulator_path", default=DEFAULT_SIMULATOR_PATH)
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
    parser.add_argument("--headless", action="store_true", default=False,
                       help="Run without any GUI windows (no manual interaction required); "
                            "SonoBox is still started/stopped automatically either way. Use this "
                            "to sonify a batch of scans unattended.")
    args = parser.parse_args()

    run_kwargs = dict(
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
        headless=args.headless,
    )

    if args.folder_mode == "single":
        run_sonification(args.root_folder, **run_kwargs)
    else:
        _run_batch(args.root_folder, **run_kwargs)
