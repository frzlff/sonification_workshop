"""
Physics-based iOCT sonification entry point.

Drives SonoBox (the Processing physical-model sound engine) frame-by-frame
through an OCT B-scan sequence, and renders every sonification mode in
event_sonification.transition_cues.ALL_SONIFICATION_MODES from that run — see
the top-level README.md for what each mode does. Runs headlessly by default use
(``--headless``) with no manual interaction, so this doubles as an unattended
ground-truth generator: point it at a folder of sequences (``--folder_mode
batch``) to produce (audio, video, class-transition log, sound-model config)
tuples for every one of them.

This script is intentionally just orchestration — session setup, the frame
loop, and mode synthesis all live in src/pipeline/, src/utils/, and
src/event_sonification/; see those modules for the actual mechanics:

    pipeline.base       — BaseIOCTSonification / VariableRateIOCTSonifier:
                          tracking, segmentation, sound-model setup, the
                          SonoBox subprocess, dual-rate excitation timers.
    pipeline.loop       — the per-frame loop (run_frame_loop).
    event_sonification.* — every sonification mode's synthesis.
    transport.*         — the sound-engine (OSC) and segmentation-model
                          adapters this entry point constructs and injects
                          into the session below (run_sonification's
                          `transport`/`segmentation_backend` params); swap in
                          a different transport.ports.SoundEngineTransport /
                          SegmentationBackend implementation there to point
                          the pipeline at a different engine or model without
                          touching pipeline/ at all.
    utils.sim_viz       — run-folder/config persistence, video muxing.
    utils.processing_utils — SonoBox subprocess lifecycle helpers.
"""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path
from time import sleep

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).parent / "src"))

from pipeline.base import VariableRateIOCTSonifier
from pipeline.loop import run_frame_loop
from transport.osc_transport import OSCTransport
from transport.onnx_segmentation import OnnxSegmentationBackend
from tracking.needle_tracker import NeedleTracker
from utils.util import get_needle_tip_pos_from_seg
from utils.sim_viz import (
    SonificationConfig,
    create_run_folder_and_save_data,
    move_recording_and_generate_spectrogram,
    write_synced_video,
)
from utils.processing_utils import finalize_simulator_and_recording, wait_for_process_group_exit
from event_sonification.cue_pipeline import synthesize_all_sonification_modes

DEFAULT_SIMULATOR_PATH = str(Path(__file__).parent / "scripts" / "simulator_script.sh")
RUNS_BASE_PATH = str(REPO_ROOT / "runs")
# SonoBox needs somewhere to write its live recording/log before the run
# folder's final name is known (it's derived from timing info collected
# during the run) — staged here, inside runs/, then moved into the run
# folder once it exists. Absolute paths, so they don't depend on cwd.
STAGING_DIR = os.path.join(RUNS_BASE_PATH, "_staging")
RECORDING_STAGING_PATH = os.path.join(STAGING_DIR, "recording.wav")
SONOBOX_LOG_STAGING_PATH = os.path.join(STAGING_DIR, "sonobox.log")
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
        sonification_rate=60.0,  # Hz - A-scan sonification frequency (sonobox_fixed_rate's excitation rate; also the ceiling for every proximity-driven mode)
        ilm_rpe_rate=10.0,  # Hz - ILM/RPE boundary sonification frequency
        use_huber_regressor=True,  # Use Huber regressor instead of polyfit for robust fitting
        max_needle_position_jump=100.0,  # Maximum allowed needle position jump in pixels to prevent artifacts
        headless=False,  # Skip all GUI windows; SonoBox is started/stopped automatically either way
        transport=None,  # transport.ports.SoundEngineTransport; defaults to transport.osc_transport.OSCTransport
        segmentation_backend=None,  # transport.ports.SegmentationBackend; defaults to transport.onnx_segmentation.OnnxSegmentationBackend
        _proximity_rate_pass=False,  # internal: True when this call IS the sonobox_proximity_rate distance-driven sub-pass
    ):
    """
    Sonify one OCT sequence folder end to end: track the needle, drive
    SonoBox, then render every sonification mode from that run.

    Two live SonoBox passes happen per call (unless this call already *is*
    the second one — see `_proximity_rate_pass`): one at the fixed
    `sonification_rate`, and one whose excitation rate instead tracks live
    distance to the ILM/RPE (the "sonobox_proximity_rate" mode) — see
    event_sonification.cue_pipeline.synthesize_all_sonification_modes.

    Args:
        folder: path to a directory of B-scan frame images (optionally with
            a sibling `<folder>_segmentation` directory of precomputed
            masks; falls back to live segmentation inference otherwise).
        num_nodes_x, num_nodes_y: mass-spring grid resolution.
        extend_roi_to_needle_tip, add_margin_to_roi: ROI sizing around the
            needle/tissue; auto-adjusted for non-injection sequences.
        sep_f_components: whether A-scan forces are sonified as separate components.
        remap_with_segmentation: remap node classes from live segmentation each frame.
        static_mapping_type: one of "intensity", "dRPE", "dClass" — how static
            mass/stiffness/damping are assigned per node class.
        separate_ilm: distinguish the ILM boundary as its own node class.
        refine_with_sam: mask indices to refine with SAM (see SonificationConfig).
        ranges: key into settings_sonify.RANGE_PARAMS_ALL selecting the
            mass/stiffness/damping parameter ranges per tissue class.
        dynamic_segs: use per-frame segmentation-based needle tracking (vs. template matching).
        simulator_path: path to the SonoBox launch script (see scripts/simulator_script.sh).
        save_video: buffer frames into a synced MP4 alongside the audio.
        use_confidence_weights: drive OSC jitter from segmentation confidence.
        include_retina_in_ilm_rpe_drivers: include retina nodes as ILM/RPE OSC drivers.
        thickness_statistic: aggregation ("median", ...) for retina thickness estimates.
        target_resolution: (width, height) frames are rescaled to before processing.
        sonification_rate: Hz, the A-scan excitation rate for the fixed-rate
            pass; also the rate ceiling for every proximity-driven mode.
        ilm_rpe_rate: Hz, the ILM/RPE boundary excitation rate (both passes).
        use_huber_regressor: robust (vs. plain polyfit) initial boundary fitting.
        max_needle_position_jump: pixels; caps per-frame needle-tracking jumps
            to suppress tracking-noise artifacts.
        headless: skip every OpenCV GUI window and pace frames with a plain
            sleep instead of cv2.waitKey — use for unattended/batch runs.
        transport: transport.ports.SoundEngineTransport to send SonoBox
            excitation/config to. Defaults to a fresh OSCTransport talking to
            127.0.0.1:12001 — inject a different implementation (e.g. one
            wrapping the differentiable engine in the diff_spring_mass repo)
            to sonify through a different sound engine without touching
            pipeline/.
        segmentation_backend: transport.ports.SegmentationBackend used as the
            fallback wherever a frame has no precomputed segmentation mask.
            Defaults to a fresh OnnxSegmentationBackend (weights/BScanSeg/).
        _proximity_rate_pass: internal only; do not set directly. True marks
            this call as the second, distance-driven sub-pass, which skips
            mode synthesis (the outer call handles that).

    Returns:
        Path to the run folder containing this call's persisted artifacts
        (recording.wav, simulation_video.mp4, class_changes_log.json, sound
        model config, and — for the outer, non-sub-pass call — every
        rendered sonification mode's own audio/video), or None if `folder`
        contained no usable frames.
    """
    transport = transport or OSCTransport(ip="127.0.0.1", port=12001)
    segmentation_backend = segmentation_backend or OnnxSegmentationBackend()

    # Snapshot of every argument as passed (transport/segmentation_backend
    # already resolved above), used verbatim to launch the
    # sonobox_proximity_rate sub-pass later — reusing the same transport and
    # segmentation_backend instances rather than constructing fresh ones
    # (only headless/_proximity_rate_pass differ between the two passes).
    call_kwargs = dict(locals())
    call_kwargs.pop("folder")

    print(f"Visualizing folder: {folder}")

    if "injection" not in folder.lower():
        extend_roi_to_needle_tip = True
        add_margin_to_roi = 120

    assert static_mapping_type in ["intensity", "dRPE", "dClass"], "static_mapping_type must be 'intensity', 'dRPE' or 'dClass'"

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
        transport=transport,
    )
    print(f"🎵 Sonification rate set to {sonification_rate}Hz, ILM/RPE rate set to {ilm_rpe_rate}Hz")

    initial_data = session.prepare_offline_initial_data(
        folder,
        add_margin_to_roi,
        fallback_loader=lambda frame_path, _: segmentation_backend.segment(frame_path),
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

    os.makedirs(STAGING_DIR, exist_ok=True)  # SonoBox writes its live recording here, see STAGING_DIR above
    simulator_process = session.start_simulator(new_process_group=True, log_path=SONOBOX_LOG_STAGING_PATH)
    print("Starting Sonification." if headless else "Starting Sonification. Close the visualization window to end.")
    session.show_startup_preview(model_setup.frame_roi, wait_ms=5000, headless=headless)

    transport.set_sonification_params(
        model_setup.sound_model_config, model_setup.masses, model_setup.stiffnesses, model_setup.damping,
        model_setup.patch_centers_class.reshape((num_nodes_y, num_nodes_x)),
    )
    transport.send_debug_message("Sonification parameters set.")

    print("Beginning Sonification Loop")
    sonification_start_time = time.time()
    session.start_sonification_timer(
        ascan_rate_provider=(
            session.sonobox_proximity_rate_ascan_provider(max_freq=sonification_rate)
            if _proximity_rate_pass else None
        ),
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
        headless=headless,
        recording_path=RECORDING_STAGING_PATH,
        segmentation_backend=segmentation_backend,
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
        runs_base_path=RUNS_BASE_PATH,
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
        staging_log_path=SONOBOX_LOG_STAGING_PATH,
    )
    try:
        move_recording_and_generate_spectrogram(
            run_folder_path=run_folder_path,
            class_changes_log=outcome.class_changes_log,
            sonification_start_time=sonification_start_time,
            recording_staging_path=RECORDING_STAGING_PATH,
        )
    except Exception as e:
        print(f"Error during recording move/spectrogram generation: {e}")

    if _proximity_rate_pass:
        # This call IS the sonobox_proximity_rate sub-pass; the outer call
        # pulls recording.wav out of run_folder_path itself, no further mode
        # synthesis happens from here.
        return run_folder_path

    total_duration = video_duration if video_path else (time.time() - sonification_start_time)

    def run_sonobox_proximity_rate_subpass():
        # Belt-and-suspenders: make sure this pass's SonoBox process is fully
        # gone before starting a second instance on the same staging path
        # (inference/recording.wav) — see wait_for_process_group_exit's
        # docstring for why.
        wait_for_process_group_exit(simulator_process)
        proximity_rate_run_folder = run_sonification(
            folder, **{**call_kwargs, "_proximity_rate_pass": True},
        )
        proximity_rate_recording = os.path.join(proximity_rate_run_folder, "recording.wav")
        proximity_rate_audio_path = None
        if os.path.exists(proximity_rate_recording):
            proximity_rate_audio_path = os.path.join(run_folder_path, "sonobox_proximity_rate_audio.wav")
            shutil.copy2(proximity_rate_recording, proximity_rate_audio_path)
        else:
            print(f"⚠️  sonobox_proximity_rate sub-pass produced no recording at {proximity_rate_recording}")
        shutil.rmtree(proximity_rate_run_folder, ignore_errors=True)
        return proximity_rate_audio_path

    synthesize_all_sonification_modes(
        run_folder_path=run_folder_path,
        class_changes_log=outcome.class_changes_log,
        distance_trace=outcome.distance_trace,
        total_duration=total_duration,
        sonification_rate=sonification_rate,
        save_video=save_video,
        run_sonobox_proximity_rate_subpass=run_sonobox_proximity_rate_subpass,
    )

    return run_folder_path


def _run_batch(root_folder, **kwargs):
    """Call run_sonification() for every subdirectory of root_folder (skipping segmentation-mask siblings)."""
    for folder_name in os.listdir(root_folder):
        # Match against the leaf name only — matching the full path would also
        # trip on an ancestor directory that happens to contain "segmentation"
        # or "Sample01" (e.g. a root_folder living under .../segmentation_study/).
        if "Sample01" in folder_name or "segmentation" in folder_name.lower():
            continue
        folder_path = os.path.join(root_folder, folder_name)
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
                       help="A-scan sonification frequency in Hz — sonobox_fixed_rate's excitation rate, and the "
                            "ceiling for every proximity-driven mode (default: 25.0)")
    parser.add_argument("--ilm_rpe_rate", type=float, default=12.0,
                       help="ILM/RPE boundary sonification frequency in Hz (default: 10.0)")
    parser.add_argument("--max_needle_jump", type=float, default=100.0,
                       help="Maximum allowed needle position jump in pixels to prevent artifacts from noise (default: 100.0)")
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
        headless=args.headless,
    )

    if args.folder_mode == "single":
        run_sonification(args.root_folder, **run_kwargs)
    else:
        _run_batch(args.root_folder, **run_kwargs)
