# IOCT Sonification — research codebase

A research codebase for driving SonoBox (a physical mass-spring sound model,
implemented as a Processing/Java application) frame-by-frame through OCT
B-scan sequences. Runs fully unattended (`--headless`), making it usable as
an offline ground-truth generator — e.g. for training physics-informed
neural network approaches (PINODE and similar) against SonoBox's behavior —
as well as for sonification-design research itself.

The entry point and every supporting module are in [sonify_core](./sonify_core/)
(see the module map below). The sound engine itself (Processing/Java source)
is in [processing_sonobox](./processing_sonobox/).

## Paper

This has the means to build the sonification in this paper. This is the baseline, from which we start.

- Preprint: https://arxiv.org/abs/2605.14500

## Environment Setup

```bash
conda create -n ioct_sonification
conda activate ioct_sonification
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` installs plain `jax`, which is **CPU-only** — `pip install jax` alone never pulls in GPU support, regardless of what hardware is present. To run [spring_mass_synthesis/jax_modal_fit.py](./sonify_core/src/spring_mass_synthesis/jax_modal_fit.py)
on an NVIDIA GPU, follow the CUDA install instructions at
https://docs.jax.dev/en/latest/installation.html (e.g. `pip install -U "jax[cuda12]"`)
instead of/after the plain `jax` from requirements.txt. Verify with:

```bash
python -c "import jax; print(jax.devices())"   # should list a CudaDevice, not just Cpu
```

## Data

The data used in this project is available at:

- Google Drive: https://drive.google.com/drive/folders/1gcgOm_PxiAJpKf4fzR0BYAVVSaAofMr5?usp=sharing

Repository-local data folder structure (if you place data locally):

1. Pig eye data in [data/pigeye_samples](./data/pigeye_samples)
2. Syntheseyes data in [data/Syntheseyes_joint](./data/Syntheseyes_joint)

Expected segmentation classes:

- 0: Background
- 1: Needle
- 2: ILM
- 3: RPE

The live-segmentation fallback (used when a sequence has no precomputed masks)
needs its ONNX weights at `weights/BScanSeg/segmentation.onnx` — this directory
is gitignored (weights aren't checked in); place the file there yourself. As
more model weights are added (e.g. for other fallback/inference models), they
get their own subfolder under `weights/` the same way.

## Module map — where to find/add functionality

`sonify_core/`'s own top level only ever holds three folders — `src/` (all
importable/testable modules), `test/` (the pytest suite), `scripts/` (shell
entry points SonoBox needs) — plus the Python entry-point script itself,
`ioct_sonification.py`.

```
sonify_core/
    ioct_sonification.py      Entry point / orchestration only. Read this first for the
                               overall call order; the actual mechanics live in the
                               modules below, each independently importable/testable.
    src/
        pipeline/
            base.py                BaseIOCTSonification / VariableRateIOCTSonifier: tracking,
                                   segmentation, mass-spring sound-model setup, SonoBox's
                                   subprocess + OSC excitation timers. Start here for session
                                   lifecycle questions.
            loop.py                The per-frame loop (run_frame_loop) — reads frames,
                                   feeds SonoBox, collects everything needed for
                                   post-run sonification-mode synthesis.
            state.py                LiveSonificationState: thread-safe handoff between the
                                   frame loop and SonoBox's excitation timers.
            deformation.py          DeformationTracker: adaptive-baseline retinal
                                   deformation force tracking.
            init.py                 Sound-model JSON config bootstrap.
        tracking/                  Needle tracking (needle_tracker.py), ILM/RPE boundary
                                   fitting (extrapolate.py), node force/parameter mapping
                                   (forces.py, mapping.py).
        segmentation/               Live ONNX B-scan segmentation (inference.py, reading
                                   weights/BScanSeg/) and segmentation post-processing
                                   (segment_bscan.py).
        psychoacoustics/
            proximity_cues.py       Shared distance-to-ILM/RPE math (region classification,
                                   pulse-rate/loudness mappings) — the single source of
                                   truth every proximity-driven mode uses.
            generate_cue.py         Low-level tone/envelope synthesis building blocks.
            transition_cues.py      Synthesis for every named sonification mode (see below).
            cue_pipeline.py         Orchestrates a full run: renders every mode, mixes
                                   each into its own audio/video.
        utils/
            sim_viz.py               Run-folder/config persistence, video muxing.
            processing_utils.py      SonoBox subprocess lifecycle (launch/kill, WAV
                                   finalization, header repair).
            util.py, audio_util.py   Geometry/ROI helpers, spectrogram rendering.
        osc_communication/          OSC message layer to SonoBox (sonification_main.py is
                                   the API to use; transmitter.py is the low-level sender).
        settings_sonify.py          Shared constants (range params, node grid, ...).
        sonification_configs/       Sound-model JSON config template.
        spring_mass_parity/         Python + JAX reimplementations of SonoBox's mass-interaction
                                   physics engine, built directly from processing_sonobox/ +
                                   the miPhysics library source, not from the JSON schema
                                   alone — see processing_model.py's docstring for the
                                   source-verified behaviors. processing_model.py (numpy) is
                                   the verified ground-truth reference; processing_model_jax.py
                                   is a differentiable JAX port (checkpointed jax.lax.scan,
                                   verified to match the numpy engine to ~1e-11) that a
                                   training loop can backprop through. real_config.py
                                   reconstructs a REAL session's actual per-node/per-spring
                                   material values and excitation (not the uniform boot-time
                                   default) from an OCT sequence folder, by replaying the same
                                   sonify_core calls a live session makes. parity_and_timing.py
                                   is a numpy benchmark/demo runner.
        spring_mass_synthesis/      Differentiable spring-mass fitting: given a target
                                   recording and a KNOWN/trusted material-region layout
                                   (explicit_system.py), recover per-region mass/stiffness
                                   by backpropagating through modal synthesis
                                   (jax_modal_fit.py, preferred; modal_synthesis_fit.py,
                                   PyTorch) or a SIREN-PINN (siren_pinn_fit.py) for cases
                                   the modal assumption breaks. real_grid_region.py +
                                   fit_real_topology.py do the same for the REAL grid topology
                                   (spring_mass_parity/processing_model_jax.py) instead of a
                                   1D chain — the actual end use case: given a real recording
                                   plus its driving trajectory, recover a spring-mass model
                                   that reproduces it. stability_analysis.py checks
                                   a fitted system's pole margins / resonant loudness /
                                   Floquet stability; render_and_analyze.py exports wav +
                                   mel-spectrogram comparisons. Separate from
                                   spring_mass_parity/ — this track fits a differentiable
                                   model to audio, it doesn't reimplement SonoBox's engine.
    test/                       pytest suite for the modules above — see "Tests" below.
    scripts/
        simulator_script.sh         Launches/mutes the exported SonoBox binary — see
                                   "Running the sonification" below.
processing_sonobox/            SonoBox itself (Processing/Java source + exported binary).
bench/                         ForwardPassBenchmark.java — standalone forward-pass throughput
                               benchmark for the real Java engine (SonoBox.jar/miPhysics.jar,
                               no Processing/OSC/audio layer), for comparison against
                               spring_mass_parity's numpy/JAX engines. Deliberately NOT inside
                               processing_sonobox/ (Processing auto-scans .java files in a
                               sketch folder as sketch tabs). Run via bench/run_bench.sh.
weights/                       Gitignored model weights, one subfolder per model
                               (e.g. weights/BScanSeg/segmentation.onnx).
```

## Running the sonification

```bash
python sonify_core/ioct_sonification.py /path/to/sequence --ranges RANGES_ID
```

This parses the OCT B-scan images. If no segmentation masks exist alongside
the sequence (as a sibling `<folder>_segmentation` directory), a segmentation
network is used to infer them.

To produce audio, the [SonoBox Processing project](./processing_sonobox/) must
be compiled and exported (Processing → File → Export Application), with its
binary path configured in [sonify_core/scripts/simulator_script.sh](./sonify_core/scripts/simulator_script.sh).
The script starts and stops this process automatically, and mutes its
real-time audio output (SonoBox always plays back live as it synthesizes; the
recorded WAV is a separate internal tap, unaffected by muting) — no manual
interaction is required.

Pass `--headless` to also skip every GUI window on the Python side, enabling
unattended batch runs:

```bash
python sonify_core/ioct_sonification.py /path/to/root_folder --folder_mode batch --headless
```

processes every subfolder of `root_folder` in turn (skipping any sibling
`_segmentation` mask directories). SonoBox's own window still appears on your
display regardless of `--headless` — hiding that too requires a virtual
framebuffer (e.g. Xvfb), which isn't set up in this repo.

## Sonification modes

Every run renders all six modes (no selection flag — see `--sonification_rate`
below for the one shared rate parameter across them):

- **sonobox_fixed_rate** — the base SonoBox recording: fixed-rate excitation
  (`--sonification_rate`, default 25Hz).
- **sonobox_proximity_rate** — a second, independent live SonoBox pass whose
  excitation rate instead tracks distance to the ILM/RPE boundaries (4Hz right
  after the ILM, ramping to `--sonification_rate` at the RPE, relative to
  local retina thickness).
- **transition_transient** / **transition_earcon** — one-shot earcons played
  on tissue-entry events. `transition_transient` matches SonoBox's timbre at
  the moment of transition; `transition_earcon` uses a per-class median
  timbral profile, so the same tissue always sounds the same.
- **proximity_beep** / **proximity_beep_tissue_pitch** — a continuous beep
  train, independent of SonoBox, using the same rate/loudness mapping as
  sonobox_proximity_rate (loudness: a smooth sigmoid rise approaching the ILM,
  a plateau between ILM and RPE, then a sharp falloff past the RPE).
  `proximity_beep_tissue_pitch` additionally varies its carrier pitch by
  tissue class, using the same per-class method as transition_earcon.

Each mode gets its own `{mode}_audio.wav` and (if `--save_video`) `video_{mode}.mp4`
in the run folder, which always lands under the repo's top-level `runs/`
directory, regardless of which directory you invoke the script from. SonoBox
needs somewhere to write its live recording before that run folder's name is
even known (it's derived from timing collected during the run itself) — that
staging happens in `runs/_staging/`, and gets moved into the run folder once
it exists, so every run artifact, staged or final, lives under `runs/`.

## Tests

```bash
cd sonify_core
pip install -r ../requirements.txt   # includes pytest
pytest
```

Covers the deterministic, I/O-light logic: proximity/loudness/rate math
(psychoacoustics.proximity_cues — the module every proximity-driven mode
shares), cue synthesis, the SonoBox subprocess lifecycle helpers, live-state
thread safety, boundary-line extraction, and the entry point's argument
handling / batch dispatch / early-exit paths. It does not exercise a live
SonoBox process or real OCT data — see "Running the sonification" above for that.

## Main Contributors

We acknowledge the main contributors:

- [@luisdavid64](https://github.com/luisdavid64)
- [@SasanMatinfar](https://github.com/SasanMatinfar)
- [@frzlff](https://github.com/frzlff)
