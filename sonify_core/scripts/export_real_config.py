"""
export_real_config.py
======================
Export the real per-node mass / per-spring stiffness+damping / real
excitation a live SonoBox session actually used for a given OCT sequence
folder -- by calling the SAME deterministic sonify_core functions a real
session calls, not by reimplementing tracking/segmentation/classification.
Nothing about a session's real config or excitation gets persisted anywhere
by SonoBox itself; this is how to get it back.

    python sonify_core/scripts/export_real_config.py \\
        /path/to/injection_000 --out /path/to/injection_000_real_config

The consumer is the separate `diff_spring_mass` repo, whose
`real_config.load_real_config()` reads the artifact this writes and
assembles it into a differentiable `System`. The split is deliberate: the
reconstruction below mirrors `transport/osc_transport.py`'s
`set_sonification_params` line for line, so the two have to live in the same
repo or they drift apart unnoticed -- while everything downstream of it is
pure numeric work with no use for opencv/onnxruntime/python-osc. What
crosses the boundary is data, not code.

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
(`update_ramp_state`/`calculate_ramp_intensity`) and the background-thread
spline-fit deformation term (`f_ilm`) -- both feed the separate 2-driver
ILM/RPE excitation, not the primary 60-driver A-scan excitation this
reconstructs. The primary `sonobox_fixed_rate` recording (what this
targets) is driven almost entirely by the A-scan path.

**Artifact layout** -- an output directory holding `son_config.json` (the
sound model config the session booted SonoBox with -- the topology source of
truth) and `real_config.npz`:

  node_mass                (dimX*dimY,)      per-node mass, flat index i*dimY + j
  spring_pairs             (N, 2)            flat-index endpoint pairs
  springs_K, springs_C     (N,)              per-spring, aligned with spring_pairs
  node_class               (dimX*dimY,)      per-node tissue class
  spring_class             (N,)              class of each spring's "from" endpoint
  excitation_sample_index  (T,)              sample index of each excitation event
  excitation_forces        (T, num_drivers)  force per driver row at that event
  tick_period, sonification_rate, num_nodes_x, num_nodes_y   scalars

Springs are keyed by endpoint pair rather than by position because the
consumer enumerates springs in its own order and reindexes on load.

Requires: numpy, plus sonify_core's segmentation/tracking stack (this
imports pipeline.base, and therefore opencv/onnxruntime/scikit-learn).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

SONIFY_CORE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SONIFY_CORE / "src"))

from pipeline.base import VariableRateIOCTSonifier  # noqa: E402
from transport.onnx_segmentation import OnnxSegmentationBackend  # noqa: E402

# transport.osc_transport.OSCTransport.set_sonification_params's OFFSETS /
# defaults, mirrored here since we compute the same arrays without sending
# OSC at all.
_SPRING_OFFSETS = [(1, 0), (0, 1), (1, 1)]
_TARGET_CLASSES = (2, 3)

# The interaction types whose in-plane (dimZ==1) spring set is exactly what
# _SPRING_OFFSETS enumerates. FIRST's valid offsets are (1,0,0)/(0,1,0)
# (a subset -- extra exported pairs are simply unused downstream); SECOND
# adds (1,1,0), matching _SPRING_OFFSETS exactly. CHECKERED/DILATED2/
# CLIQUE_2x2 generate springs at offsets set_sonification_params never
# addresses, so exporting one of those would silently omit per-spring values.
_SUPPORTED_INTERACTIONS = ("FIRST", "SECOND")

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
    ioct_sonification.run_sonification calls) to get real geometry/tracking
    state for `sequence_folder`, without launching SonoBox or any OSC."""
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
    # Matches ioct_sonification.run_sonification exactly, including the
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
    matching osc_transport's (i,j) convention there vs. the flat-index
    (i=x, j=y) convention here: node (i,j,0) here <-> array[j,i] there.
    """
    H, W = masses.shape  # H=num_nodes_y, W=num_nodes_x
    assert (W, H) == (dimX, dimY), f"grid mismatch: array is {H}x{W}, config declares {dimX}x{dimY}"

    node_mass = np.empty(dimX * dimY)
    for j in range(H):      # j = y row
        for i in range(W):  # i = x col
            boundary = (j == 0 or j == H - 1 or i == 0 or i == W - 1)
            m = masses[j, i] * 4 + 1e-2 if boundary else masses[j, i] + 1e-2
            node_mass[i * dimY + j] = m  # flat index i*dimY*dimZ + j*dimZ + k, dimZ=1

    pairs, K_list, C_list = [], [], []
    for j in range(H):
        for i in range(W):
            cid = classes[j, i]
            for dj, di in _SPRING_OFFSETS:  # (di_row, di_col) in osc_transport's (i,j)=(row,col)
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


def grid_dims(config):
    """(dimX, dimY) as SonoBox itself derives them: dimY comes from
    sum(numNodesPerLayer) (ModelUtils.pde:183,202), NOT from geometry.dy."""
    geo = config["geometry"]
    return int(geo["dx"]), int(np.sum(geo["numNodesPerLayer"]))


def extract_real_system(sequence_folder, num_nodes_x=5, num_nodes_y=60, ranges="SETUP_SPLINES"):
    """Compute real per-node mass and real per-spring stiffness/damping for
    `sequence_folder`, plus the per-node/per-spring tissue-class arrays. The
    grid/spring topology itself is NOT computed here -- it's fully determined
    by the config, which is exported alongside; only the per-node/per-spring
    VALUES need a live session to recover.
    """
    session, initial_data, geometry, model_setup = _setup_session(
        sequence_folder, num_nodes_x, num_nodes_y, ranges)

    config = model_setup.sound_model_config
    dimX, dimY = grid_dims(config)
    interaction = str(config["geometry"]["interactionType"]).upper()
    if interaction not in _SUPPORTED_INTERACTIONS:
        raise ValueError(
            f"interactionType {interaction!r} generates springs at offsets "
            f"set_sonification_params never addresses, so a per-spring export would be "
            f"incomplete. Supported: {_SUPPORTED_INTERACTIONS}."
        )

    classes = model_setup.patch_centers_class.reshape((num_nodes_y, num_nodes_x))
    node_mass, spring_pairs, springs_K, springs_C = _spring_params(
        model_setup.masses, model_setup.stiffnesses, model_setup.damping, classes, dimX, dimY,
    )

    node_class = np.empty(dimX * dimY, dtype=int)
    for j in range(num_nodes_y):
        for i in range(num_nodes_x):
            node_class[i * dimY + j] = classes[j, i]
    # Class of the "from" endpoint, matching cid in _spring_params.
    spring_class = np.array([node_class[a] for a, _ in spring_pairs], dtype=int)

    return {
        "config": config,
        "node_mass": node_mass,
        "spring_pairs": np.array(spring_pairs, dtype=int),
        "springs_K": springs_K,
        "springs_C": springs_C,
        "node_class": node_class,
        "spring_class": spring_class,
    }, session, initial_data


def extract_excitation(sequence_folder, session, initial_data, sample_rate=44100,
                        headless_frame_period_s=0.09, separate_ilm=True):
    """Reconstruct the real per-frame excitation as a sample-indexed event
    list: [(sample_index, force_per_driver_row), ...], one entry per B-scan
    frame that had a detected needle, force held via zero-order-hold at the
    real sonification_rate between frames (see module docstring).

    Reuses session.process_frame_once (pipeline/base.py) directly -- the
    exact per-frame computation (needle tracking, class detection,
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


def export(sequence_folder, out_dir, num_nodes_x=5, num_nodes_y=60, ranges="SETUP_SPLINES",
           sample_rate=44100):
    """Run both reconstructions and write the artifact. Returns `out_dir`."""
    system, session, initial_data = extract_real_system(
        sequence_folder, num_nodes_x=num_nodes_x, num_nodes_y=num_nodes_y, ranges=ranges)
    events, tick_period = extract_excitation(
        sequence_folder, session, initial_data, sample_rate=sample_rate)

    if not events:
        raise ValueError(
            f"No excitation events reconstructed from {sequence_folder!r} — the needle was "
            f"never detected in any frame, so there is nothing to fit against."
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "son_config.json").write_text(json.dumps(system["config"], indent=4))
    np.savez(
        out_dir / "real_config.npz",
        node_mass=system["node_mass"],
        spring_pairs=system["spring_pairs"],
        springs_K=system["springs_K"],
        springs_C=system["springs_C"],
        node_class=system["node_class"],
        spring_class=system["spring_class"],
        excitation_sample_index=np.array([idx for idx, _ in events], dtype=np.int64),
        excitation_forces=np.stack([f for _, f in events]),
        tick_period=tick_period,
        sonification_rate=session.sonification_rate,
        num_nodes_x=num_nodes_x,
        num_nodes_y=num_nodes_y,
    )
    return out_dir


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sequence_folder", help="OCT B-scan sequence folder to reconstruct")
    p.add_argument("--out", required=True, help="output directory for son_config.json + real_config.npz")
    p.add_argument("--num_nodes_x", type=int, default=5)
    p.add_argument("--num_nodes_y", type=int, default=60)
    p.add_argument("--ranges", default="SETUP_SPLINES")
    p.add_argument("--sample_rate", type=int, default=44100)
    args = p.parse_args()

    out_dir = export(
        args.sequence_folder, args.out,
        num_nodes_x=args.num_nodes_x, num_nodes_y=args.num_nodes_y,
        ranges=args.ranges, sample_rate=args.sample_rate,
    )
    data = np.load(out_dir / "real_config.npz")
    print(f"wrote {out_dir}")
    print(f"  {len(data['node_mass'])} nodes, {len(data['springs_K'])} springs, "
          f"{len(data['excitation_sample_index'])} excitation events "
          f"({data['excitation_sample_index'][-1] / args.sample_rate:.1f}s)")
    print(f"  load it with diff_spring_mass's real_config.load_real_config({str(out_dir)!r})")


if __name__ == "__main__":
    main()
