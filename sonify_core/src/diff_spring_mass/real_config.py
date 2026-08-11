"""
real_config.py
===============
Reconstruct the real per-node mass / per-spring stiffness+damping / real
excitation a live SonoBox session actually used for a given OCT sequence
folder -- by calling the SAME deterministic sonify_core functions a real
session calls, not by reimplementing tracking/segmentation/classification.
Nothing about a session's real config or excitation gets persisted
anywhere (see processing_model.py's module docstring for the boot-only
static-JSON story) -- this is how to get it back.

Two mechanisms, both confirmed from source (transport/, pipeline/):

**Per-node mass, per-spring stiffness/damping** -- `OSCTransport.set_sonification_params`
(transport/osc_transport.py) pushes these to SonoBox
over OSC once at session start, entirely bypassing the JSON's uniform
`parameters.M/K/C[0]`:
  * mass[i,j] = (masses[i,j]*4 + 0.01) if boundary node else (masses[i,j] + 0.01)
  * for each spring (i,j)-(ni,nj) along OFFSETS=[(1,0),(0,1),(1,1)]:
      stiffness = sqrt(stiffnesses[i,j] * stiffnesses[ni,nj])
      damping   = 0.5 * (damping[i,j] + damping[ni,nj])
      if crossing tissue classes: damping = max(...); if weaken_links (default):
          stiffness *= 0.5, damping *= 1.2
      if diagonal (1,1) and this node's class not in target_classes=[2,3]:
          stiffness = damping = 0   (spring still exists in the topology,
          just contributes zero force -- not the same as removing it)
  where `masses`/`stiffnesses`/`damping` (per-node, dClass mode) come from
  `tracking.mapping.map_physical_params`.

**Excitation**: `pipeline.base`'s per-frame processing computes ONE force
vector per B-scan frame (`compute_node_magnitudes`, Gaussian-weighted
around the needle tip's nearest driver row, forward-only, doubled on a
tissue-class change) and stores it in shared live state; a SEPARATE
`sonification_rate`-Hz (25Hz default) timer thread reads whatever is
currently there and sends it as one `/multipleToggle` OSC message --
i.e. a zero-order hold: the same per-frame force gets resent unchanged at
every tick until the next frame updates it (frames arrive at ~11fps,
much slower than the 25Hz timer). That's what `extract_excitation`
reconstructs: one force vector per frame, held across every 44100Hz sample
until the next frame's tick.

**What's NOT replicated** (documented, not silently dropped): the ILM/RPE
12Hz excitation path's ramp/smoothing state machine
(`update_ramp_state`/`calculate_ramp_intensity`, base.py:1344-1358) and the
background-thread spline-fit deformation term (`f_ilm`, base.py:1251-1291)
-- both feed the separate 2-driver ILM/RPE excitation, not the primary
60-driver A-scan excitation this module reconstructs. The primary
`sonobox_fixed_rate` recording (what real_config.py targets) is driven
almost entirely by the A-scan path.

Requires: numpy, plus sonify_core's segmentation/tracking stack (this
module imports pipeline.base, unlike processing_model.py which is
numpy-only).
"""
import os

import numpy as np

from pipeline.base import VariableRateIOCTSonifier
from transport.onnx_segmentation import OnnxSegmentationBackend

from .processing_model import System, build_system, _valid, parse_mass_name

# transport.osc_transport.OSCTransport.set_sonification_params's OFFSETS /
# defaults, mirrored here since we compute the same arrays without sending
# OSC at all.
_SPRING_OFFSETS = [(1, 0), (0, 1), (1, 1)]
_TARGET_CLASSES = (2, 3)
_segmentation_backend = None


def _default_segmentation_backend():
    """Lazily construct (and cache) the ONNX segmentation backend, so importing this module doesn't load the model."""
    global _segmentation_backend
    if _segmentation_backend is None:
        _segmentation_backend = OnnxSegmentationBackend()
    return _segmentation_backend


def _setup_session(sequence_folder, num_nodes_x=5, num_nodes_y=60, ranges="SETUP_SPLINES",
                    sonification_rate=25.0, ilm_rpe_rate=12.0):
    """Reuses VariableRateIOCTSonifier's own setup sequence (the same one
    ioct_sonification.run_sonification calls, ioct_sonification.py:97-231)
    to get real geometry/tracking state for `sequence_folder`, without
    launching SonoBox or any OSC."""
    from tracking.needle_tracker import NeedleTracker
    from utils.util import get_needle_tip_pos_from_seg

    session = VariableRateIOCTSonifier(
        sonification_rate=sonification_rate, ilm_rpe_rate=ilm_rpe_rate,
        num_nodes_x=num_nodes_x, num_nodes_y=num_nodes_y, ranges=ranges,
        extend_roi_to_needle_tip=False, add_margin_to_roi=80, sep_f_components=False,
        static_mapping_type="dClass", separate_ilm=True, simulator_path="",
        include_retina_in_ilm_rpe_drivers=True, thickness_statistic="median",
    )
    initial_data = session.prepare_offline_initial_data(
        sequence_folder, add_margin_to_roi=80,
        fallback_loader=lambda frame_path, _: _default_segmentation_backend().segment(frame_path),
    )
    if initial_data is None:
        raise ValueError(f"No frames found in {sequence_folder!r}")
    geometry = session.prepare_initial_geometry(
        initial_data.frame_0, initial_data.seg_img_0,
        rpe_thickness_pixels=5 if "injection" in sequence_folder.lower() else 3,
        injection_mode="injection" in sequence_folder.lower(),
        margin=initial_data.add_margin_to_roi,
    )
    model_setup = session.initialize_sound_model_setup(
        geometry, classification_mode="median", enforce_consistency=False, debug=False,
    )
    # Matches ioct_sonification.py:203-208 exactly, including the
    # injection-sequence special case (segmentation-mode tracking, no LK).
    session.tracker = NeedleTracker(
        init_frame=initial_data.frame_0,
        tip_pos=get_needle_tip_pos_from_seg(geometry.seg_img_0 == 1),
        alpha=0.6,
        init_segmentation=geometry.seg_img_0 if "injection" not in sequence_folder.lower() else None,
    )
    session.start_spline_worker(debug=False)
    return session, initial_data, geometry, model_setup


def _spring_params(masses, stiffnesses, damping, classes, dimX, dimY,
                    remove_diags=True, weaken_links=True,
                    target_classes=_TARGET_CLASSES):
    """Mirrors set_sonification_params's per-spring loop exactly (same
    OFFSETS, same combination rule), just collecting arrays instead of
    sending OSC. masses/stiffnesses/damping/classes are (H=num_nodes_y,
    W=num_nodes_x) -- H indexes the grid's j (row/y), W indexes i (col/x),
    matching sonification_main.py's (i,j) convention there vs. this
    module's (i=x, j=y) convention: node (i,j,0) here <-> array[j,i] there.
    """
    H, W = masses.shape  # H=num_nodes_y, W=num_nodes_x
    assert (W, H) == (dimX, dimY), f"grid mismatch: array is {H}x{W}, System is {dimX}x{dimY}"

    node_mass = np.empty(dimX * dimY)
    for j in range(H):      # j = y row
        for i in range(W):  # i = x col
            boundary = (j == 0 or j == H - 1 or i == 0 or i == W - 1)
            m = masses[j, i] * 4 + 1e-2 if boundary else masses[j, i] + 1e-2
            node_mass[i * dimY + j] = m  # matches build_system's flat index i*dimY*dimZ + j*dimZ + k (dimZ=1)

    pairs, K_list, C_list = [], [], []
    for j in range(H):
        for i in range(W):
            cid = classes[j, i]
            for dj, di in _SPRING_OFFSETS:  # (di_row, di_col) in sonification_main's (i,j)=(row,col)
                nj, ni = j + dj, i + di
                if nj >= H or ni >= W:
                    continue
                cid2 = classes[nj, ni]
                stf = float(np.sqrt(stiffnesses[j, i] * stiffnesses[nj, ni]))
                dmp = float(0.5 * (damping[j, i] + damping[nj, ni]))
                if cid != cid2:
                    dmp = float(max(damping[j, i], damping[nj, ni]))
                    if weaken_links:
                        stf *= 0.5
                        dmp *= 1.2
                if remove_diags and dj == 1 and di == 1 and cid not in target_classes:
                    stf = 0.0
                    dmp = 0.0
                pairs.append((i * dimY + j, ni * dimY + nj))
                K_list.append(stf)
                C_list.append(dmp)

    return node_mass, pairs, np.array(K_list), np.array(C_list)


def extract_real_system(sequence_folder, num_nodes_x=5, num_nodes_y=60, ranges="SETUP_SPLINES"):
    """Build a System with real per-node mass and real per-spring
    stiffness/damping for `sequence_folder`, plus the per-node/per-spring
    tissue-class arrays (for a future trainable region field). Grid/springs
    topology itself still comes from build_system (same generation as a
    uniform-parameter System) -- only the per-node/per-spring VALUES differ.
    """
    session, initial_data, geometry, model_setup = _setup_session(
        sequence_folder, num_nodes_x, num_nodes_y, ranges)

    base_sys = build_system(model_setup.sound_model_config)
    dimX, dimY, dimZ = base_sys.dims
    assert dimZ == 1

    classes = model_setup.patch_centers_class.reshape((num_nodes_y, num_nodes_x))
    node_mass, spring_pairs, springs_K, springs_C = _spring_params(
        model_setup.masses, model_setup.stiffnesses, model_setup.damping, classes, dimX, dimY,
    )

    # Real per-spring K/C, indexed to match build_system's own spring
    # ordering (springs_i/springs_j) rather than the order _spring_params
    # happened to produce them in.
    pair_to_kc = {p: (k, c) for p, k, c in zip(spring_pairs, springs_K, springs_C)}
    real_K = np.empty(len(base_sys.springs_i))
    real_C = np.empty(len(base_sys.springs_i))
    for idx, (a, b) in enumerate(zip(base_sys.springs_i, base_sys.springs_j)):
        k, c = pair_to_kc[(int(a), int(b))]
        real_K[idx] = k
        real_C[idx] = c

    node_class = np.empty(dimX * dimY, dtype=int)
    for j in range(num_nodes_y):
        for i in range(num_nodes_x):
            node_class[i * dimY + j] = classes[j, i]
    spring_class = node_class[base_sys.springs_i]  # class of the "from" endpoint, matching cid in _spring_params

    real_sys = System(
        dims=base_sys.dims, spacing=base_sys.spacing, pos0=base_sys.pos0,
        inv_mass=1.0 / node_mass, ground=base_sys.ground,
        springs_i=base_sys.springs_i, springs_j=base_sys.springs_j, springs_L0=base_sys.springs_L0,
        springs_K=real_K, springs_C=real_C, friction=base_sys.friction,
        drivers=base_sys.drivers, listeners=base_sys.listeners, node_index=base_sys.node_index,
    )
    return real_sys, node_class, spring_class, session, initial_data, model_setup


def extract_excitation(sequence_folder, session, initial_data, sample_rate=44100,
                        headless_frame_period_s=0.09, separate_ilm=True):
    """Reconstruct the real per-frame excitation as a sample-indexed event
    list: [(sample_index, force_per_driver_row), ...], one entry per B-scan
    frame that had a detected needle, force held via zero-order-hold at the
    real sonification_rate between frames (see module docstring).

    Reuses session.process_frame_once (pipeline/base.py:1203-1310) directly
    -- the exact per-frame computation (needle tracking, class detection,
    compute_node_magnitudes, the class-change 2x multiplier) a real session
    runs, rather than reimplementing it. What's approximated is tick
    *timing* (nominal frame i at i * headless_frame_period_s, then held for
    n_ticks_per_frame == round(headless_frame_period_s / tick_period) OSC
    ticks -- real per-frame processing time varies slightly; see an actual
    run's video_timing.json for the true distribution) -- not the force
    *values*, which come straight from process_frame_once.
    """
    events = []
    prev_class = None
    tick_period = 1.0 / session.sonification_rate
    n_ticks_per_frame = max(1, round(headless_frame_period_s / tick_period))

    for frame_idx, frame_file in enumerate(initial_data.frame_files):
        _, frame = session.load_frame_at_index(sequence_folder, initial_data.frame_files, frame_idx)
        if frame is None:
            continue
        seg_file = (os.path.join(initial_data.seg_files_path, initial_data.seg_files[frame_idx])
                    if frame_idx < len(initial_data.seg_files) else None)
        seg_img, _confidence = session.load_runtime_segmentation(
            seg_file,
            fallback_loader=lambda: _default_segmentation_backend().segment(os.path.join(sequence_folder, frame_file)),
            cls_to_use=(4 if separate_ilm else 2),
        )
        result = session.process_frame_once(
            frame, seg_img, prev_class=prev_class, frame_index=frame_idx, spline_every_n=3,
            f_ilm_scale=1.0 if "injection" in sequence_folder.lower() else 0.05,
        )
        prev_class = result.current_class

        if result.node_magnitudes is None:
            continue  # needle not detected this frame -- real a_scan_callback sends nothing either
        force_per_row = np.asarray(result.node_magnitudes).reshape(session.num_nodes_y, -1)[:, 0]

        for tick in range(n_ticks_per_frame):
            t = frame_idx * headless_frame_period_s + tick * tick_period
            sample_index = int(round(t * sample_rate))
            events.append((sample_index, force_per_row))

    return events, tick_period
