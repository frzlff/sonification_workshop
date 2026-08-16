"""
run_uniform_grid_sonobox.py
===========================
Drive SonoBox with a plain uniform cube instead of a real OCT session: a
dimX x dimY x dimZ grid (16^3 by default) where every mass, spring stiffness
and damping is the same value, excited by a single fixed force that walks
down the model's centre column from top (y=0) to bottom (y=dimY-1) at a
fixed tick rate. Run directly:

    python scripts/run_uniform_grid_sonobox.py            # from sonify_core/
    python scripts/run_uniform_grid_sonobox.py --n 8 --force 1.0 --dwell 0.5

Two things make this short. First, "uniform" means the config JSON alone is
enough: SonoBox's createModelFromConfig() calls
phy3DModel.setParams(M[0], K[0], C[0]) once for the whole grid, so there is
nothing to push over OSC -- we deliberately do NOT call
OSCTransport.set_sonification_params (that is the per-node/per-spring path a
real session needs, and it only addresses z=0 nodes anyway, so it cannot
describe a 3D cube). Second, SonoBox reads that config from
$BIOSONIX_CONF at boot (ModelUtils.pde:getConfig, default
/tmp/son_config.json), so this script writes the JSON, exports the env var,
and lets models.sonobox_model.SonoboxModel do the launch/replay/record/
teardown.

Excitation is the same wire format a live session sends: one
/multipleToggle per tick carrying one force per driver, drivers[k] being
the k-th name in the config's driver list (ocs.pde:140). Here that list is
the centre column bottom-up, so row j of the excitation matrix has the
force at index j and zeros elsewhere -- a single point of excitation
travelling through the grid (the SonoBox-side counterpart of
diff_spring_mass.processing_model.traversal).

SonoBox's Processing window opens as usual, so the grid is visible
vibrating while the excitation walks down it -- nothing here runs it
headless. Note that scripts/simulator_script.sh mutes SonoBox's *system
audio output* (see its own comment); the WAV recording is a separate tap
and is unaffected. Launch the exported app by hand if you want to hear the
pass live as well as see it.

Requires: numpy, soundfile, python-osc, and an exported SonoBox app (see
scripts/simulator_script.sh).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SONIFY_CORE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SONIFY_CORE / "src"))

from models.sonobox_model import SonoboxModel  # noqa: E402
from transport.osc_transport import OSCTransport  # noqa: E402

REPO_ROOT = SONIFY_CORE.parent
RUNS_BASE_PATH = REPO_ROOT / "runs"
DEFAULT_SIMULATOR_PATH = str(SONIFY_CORE / "scripts" / "simulator_script.sh")


def uniform_cube_config(n=16, mass=96.15, stiffness=1.4, damping=0.01,
                        distance=3.2, friction=0.08, interaction="FIRST"):
    """
    A self-consistent SonoBox config for an n x n x n grid with uniform
    parameters. Same shape pipeline.init.sound_model_config_init produces at
    runtime (geometry.dy == sum(numNodesPerLayer), drivers = full centre
    column), only cubic and with dz > 1.

    Node names are "m_{x}_{y}_{z}" (phy3DModel.generate), and in "3D" mode
    MassIDAdapter passes them through untouched -- so the mid-plane centre
    column is m_{n//2}_{j}_{n//2} for j in 0..n-1.
    """
    mid = n // 2
    return {
        "data_dir": "none",
        "use_norm_data": False,
        "model": "3D",
        "global_friction": friction,
        "bounds": ["FIXED_CORNERS"],
        "geometry": {
            "numLayers": 1,
            "numNodesPerLayer": [n],
            "distance": distance,
            "massesRadius": 1.5,
            "dx": n, "dy": n, "dz": n,
            "interactionType": interaction,
        },
        # Uniform: SonoBox only ever reads index [0] of each of these.
        "parameters": {"K": [stiffness], "M": [mass], "C": [damping]},
        "sonification_set_up": {
            "acoustic_scaling_factor": 3,
            "contributing_pixels": [],
            "stiffnessArray": [],
            "drivers": [f"m_{mid}_{j}_{mid}" for j in range(n)],
            # Two listeners -> the two output channels (AudioHandler.pde
            # opens 2 channels; miTappedPhyAudioClient indexes observers by
            # channel). Off the driver column, on the far face.
            "listeners": [f"m_1_{n - 1}_{mid}", f"m_{n - 2}_{n - 1}_{mid}"],
        },
    }


def sweep_excitation(num_drivers, force, tick_rate_hz, dwell_s, tail_s=0.0):
    """
    (n_ticks, num_drivers) excitation: a fixed `force` held on one driver at
    a time, dwelling `dwell_s` on each before moving to the next -- i.e. the
    excitation point passing through the model from top to bottom, one
    /multipleToggle per tick at `tick_rate_hz`. `tail_s` appends silent
    ticks so the grid's ring-out after the last node still gets recorded
    (and stays on screen) instead of being cut off at teardown.
    """
    ticks_per_node = max(1, round(dwell_s * tick_rate_hz))
    tail_ticks = max(0, round(tail_s * tick_rate_hz))
    excitation = np.zeros((num_drivers * ticks_per_node + tail_ticks, num_drivers))
    for j in range(num_drivers):
        excitation[j * ticks_per_node:(j + 1) * ticks_per_node, j] = force
    return excitation


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=16, help="grid size per axis (n x n x n)")
    p.add_argument("--force", type=float, default=1.0, help="fixed excitation force per tick")
    p.add_argument("--rate", type=float, default=25.0, help="excitation tick rate in Hz")
    p.add_argument("--dwell", type=float, default=0.5, help="seconds spent on each node of the sweep")
    p.add_argument("--tail", type=float, default=1.0, help="seconds of silence after the sweep, to capture the ring-out")
    p.add_argument("--mass", type=float, default=96.15)
    p.add_argument("--stiffness", type=float, default=1.4)
    p.add_argument("--damping", type=float, default=0.01)
    p.add_argument("--friction", type=float, default=0.08)
    p.add_argument("--interaction", default="FIRST", choices=["FIRST", "SECOND", "CHECKERED", "DILATED2", "CLIQUE_2x2"])
    p.add_argument("--simulator_path", default=DEFAULT_SIMULATOR_PATH)
    p.add_argument("--startup_wait", type=float, default=12.0,
                   help="seconds to let SonoBox boot (build the grid, open its window) before exciting")
    args = p.parse_args()

    config = uniform_cube_config(
        n=args.n, mass=args.mass, stiffness=args.stiffness, damping=args.damping,
        friction=args.friction, interaction=args.interaction,
    )
    excitation = sweep_excitation(args.n, args.force, args.rate, args.dwell, args.tail)

    n_masses = args.n ** 3
    n_springs = n_masses * (3 if args.interaction == "FIRST" else 7)
    print(f"grid {args.n}x{args.n}x{args.n}: ~{n_masses} masses, ~{n_springs} springs "
          f"({args.interaction} order), all uniform (M={args.mass}, K={args.stiffness}, C={args.damping})")
    print(f"excitation: {len(excitation)} ticks at {args.rate} Hz "
          f"= {len(excitation) / args.rate:.1f}s, force {args.force} sweeping y=0 -> y={args.n - 1}")
    if n_springs > 5000:
        print("WARNING: SonoBox integrates every spring at 44.1 kHz on one JVM thread, while also "
              "rendering every mass and spring at 60 fps. A real session runs ~300 masses / ~1.3k "
              "springs; this is far past that, so expect the audio thread to underrun (dropouts, "
              "a recording that lags the excitation) and the window to redraw slowly. "
              "Drop to --n 8 or 10 if that happens.")

    run_folder = RUNS_BASE_PATH / f"uniform_grid_{args.n}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_folder.mkdir(parents=True, exist_ok=True)
    config_path = run_folder / "son_config.json"
    config_path.write_text(json.dumps(config, indent=4))

    # SonoBox reads this at boot (ModelUtils.pde:getConfig); the subprocess
    # inherits our environment through scripts/simulator_script.sh.
    os.environ["BIOSONIX_CONF"] = str(config_path)

    recording_path = str(run_folder / "recording.wav")
    model = SonoboxModel(
        OSCTransport(),
        simulator_path=args.simulator_path,
        tick_rate_hz=args.rate,
        startup_wait_s=args.startup_wait,
    )
    audio = model.forward(excitation, recording_path=recording_path,
                          log_path=str(run_folder / "sonobox.log"))

    print(f"recorded {len(audio.samples) / audio.sample_rate:.2f}s at {audio.sample_rate} Hz -> {recording_path}")
    print(f"config + log: {run_folder}")


if __name__ == "__main__":
    main()
