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

`requirements.txt` installs plain `jax`, which is **CPU-only** — `pip install jax` alone never pulls in GPU support, regardless of what hardware is present. To run [diff_spring_mass/jax_modal_fit.py](./sonify_core/src/diff_spring_mass/jax_modal_fit.py)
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
        event_sonification/          Event-driven sonification: discrete sound events synthesized
                                   from hooks the pipeline fires (a tissue-transition, a proximity
                                   sample) — as opposed to pipeline/transport's continuous
                                   physical-model sonification via SonoBox. (Formerly named
                                   "psychoacoustics" — renamed because that described the
                                   perceptual-science methods a couple of these modules borrow,
                                   not what the package does.)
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
        transport/                   Adapters + ports (dependency injection) for everything the
                                   pipeline talks to over a wire or a model — see "Adapters &
                                   dependency injection" below.
            ports.py                 SoundEngineTransport / SegmentationBackend Protocols —
                                   what pipeline/ code actually depends on.
            osc_transport.py         OSCTransport — the SoundEngineTransport that talks to
                                   SonoBox over OSC (formerly osc_communication/sonification_main.py).
            osc_raw_client.py        OSC_Transmitt_Process — raw per-message OSC sender
                                   OSCTransport wraps (formerly osc_communication/transmitter.py).
            null_transport.py        NullTransport — no-op default; constructing a session
                                   never has an OSC/SonoBox side effect unless a real
                                   transport is explicitly injected.
            onnx_segmentation.py     OnnxSegmentationBackend — the ONNX B-scan model,
                                   loaded once at construction (not at import time).
        settings_sonify.py          Shared constants (range params, node grid, ...).
        sonification_configs/       Sound-model JSON config template.
        models/                      Sonification models behind a shared forward/train interface
                                   — see "Models & training" below.
            ports.py                 SonificationModel / TrainableSonificationModel Protocols, AudioSignal.
            sonobox_model.py          SonoboxModel — forward-only, replays a precomputed
                                   excitation schedule through a live SonoBox subprocess over OSC.
            diff_spring_mass_model.py DiffSpringMassModel — trainable, wraps diff_spring_mass/'s
                                   real-topology simulator + fitting loop.
        data/                         Training data behind a shared DataSource interface — see
                                   "Models & training" below.
            ports.py                 TrainingExample, DataSource Protocol.
            filesystem_source.py      FilesystemDataSource — precomputed (excitation, target)
                                   pairs already lying around on disk.
            live_model_source.py      LiveModelDataSource — generates its target by running any
                                   SonificationModel forward right now (e.g. SonoboxModel as
                                   ground truth for DiffSpringMassModel training).
        diff_spring_mass/            Differentiable spring-mass modeling: SonoBox's mass-spring
                                   physics, reimplemented so it can be simulated forward AND fit
                                   backward (unlike SonoBox itself, forward-only). Forward half —
                                   the verified simulator:
                                     processing_model.py       numpy CORDIS-ANIMA reimplementation,
                                                               built directly from processing_sonobox/
                                                               + the miPhysics library source, not
                                                               from the JSON schema alone — the
                                                               ground-truth reference other engines
                                                               are checked against.
                                     processing_model_jax.py   differentiable JAX port (checkpointed
                                                               jax.lax.scan), verified to match
                                                               processing_model.py to ~1e-11 — what a
                                                               training loop backprops through.
                                     real_config.py            reconstructs a REAL session's actual
                                                               per-node/per-spring material values and
                                                               excitation (not the uniform boot-time
                                                               default) from an OCT sequence folder, by
                                                               calling the same sonify_core functions a
                                                               live session calls.
                                     parity_and_timing.py      numpy benchmark/demo runner.
                                   Inverse half — fitting a model to a target recording:
                                     explicit_system.py, jax_modal_fit.py (preferred),
                                                          modal_synthesis_fit.py (PyTorch),
                                                          siren_pinn_fit.py (SIREN-PINN, for cases
                                                          the modal/linear assumption breaks) — all
                                                          for a 1D toy chain with a KNOWN/trusted
                                                          material-region layout.
                                     real_grid_region.py + fit_real_topology.py do the same for the
                                                          REAL grid topology (via
                                                          processing_model_jax.py, so this half is
                                                          built directly on the forward half) instead
                                                          of the 1D chain — the actual end use case:
                                                          given a real recording plus its driving
                                                          trajectory, recover a spring-mass model that
                                                          reproduces it. See
                                                          models/diff_spring_mass_model.py for the
                                                          TrainableSonificationModel wrapper around
                                                          this pair.
                                     stability_analysis.py, render_and_analyze.py — checks a fitted
                                                          system's pole margins/resonant loudness/
                                                          Floquet stability, and exports wav +
                                                          mel-spectrogram comparisons.
    test/                       pytest suite for the modules above — see "Tests" below.
    scripts/
        simulator_script.sh         Launches/mutes the exported SonoBox binary — see
                                   "Running the sonification" below.
processing_sonobox/            SonoBox itself (Processing/Java source + exported binary).
bench/                         ForwardPassBenchmark.java — standalone forward-pass throughput
                               benchmark for the real Java engine (SonoBox.jar/miPhysics.jar,
                               no Processing/OSC/audio layer), for comparison against
                               diff_spring_mass's numpy/JAX engines. Deliberately NOT inside
                               processing_sonobox/ (Processing auto-scans .java files in a
                               sketch folder as sketch tabs). Run via bench/run_bench.sh.
weights/                       Gitignored model weights, one subfolder per model
                               (e.g. weights/BScanSeg/segmentation.onnx).
```

## Adapters & dependency injection

`pipeline/` code (BaseIOCTSonification's excitation callbacks, the per-frame
loop) never imports OSC or onnxruntime directly. It depends only on two
Protocols in [sonify_core/src/transport/ports.py](./sonify_core/src/transport/ports.py):

- **`SoundEngineTransport`** — everything the pipeline sends to a sound
  engine (`set_sonification_params`, `sonify_ascan`, `sonify_ilm_rpe`,
  `start_recording`/`stop_recording`, ...). `transport.osc_transport.OSCTransport`
  is the only implementation today (talks to SonoBox over OSC), and
  `transport.null_transport.NullTransport` is a no-op default — constructing
  a `BaseIOCTSonification` session never has an OSC/SonoBox side effect
  unless a real transport is explicitly injected.
- **`SegmentationBackend`** — turns a B-scan image into a segmentation mask.
  `transport.onnx_segmentation.OnnxSegmentationBackend` is the only
  implementation today; it loads its ONNX model once, at construction (not
  as an import-time side effect the way the old `segmentation.inference`
  module used to).

[ioct_sonification.py](./sonify_core/ioct_sonification.py)'s `run_sonification` constructs the default
`OSCTransport`/`OnnxSegmentationBackend` and injects them into the session —
that's the one place a concrete adapter gets chosen:

```python
run_sonification(folder, transport=OSCTransport(ip, port), segmentation_backend=OnnxSegmentationBackend())
```

To swap in a different segmentation model, write a class implementing
`SegmentationBackend` and pass an instance of it in — nothing in `pipeline/`
needs to change. See `test/fakes.py`'s `RecordingTransport`/
`FakeSegmentationBackend` for the pattern (also used to keep tests
adapter-agnostic — see "Tests" below).

This is the mechanism `transport.osc_transport.OSCTransport` itself is built
on — but it's specifically about *how excitation reaches SonoBox*
(OSC messages), not about trying a different sound-generation approach
altogether (SonoBox's physics vs. a differentiable model vs. some future
model). That's a different, broader kind of swap — see "Models & training"
below.

## Models & training

The data (OCT sequences, and whatever a SonoBox/diff_spring_mass run
produces from them) stays the same; what should be easy to swap is *which
model* turns excitation into sound, and *where its training target comes
from*. Two Protocols in `sonify_core/src/models/` and `sonify_core/src/data/`
cover that:

- **`models.ports.SonificationModel`** — forward-only: `forward(excitation) -> AudioSignal`.
  Every approach in this repo implements it:
  - `models.sonobox_model.SonoboxModel` replays a precomputed excitation
    schedule through a live SonoBox subprocess over OSC (via a
    `SoundEngineTransport`) and returns what it recorded. Forward-only,
    like SonoBox itself — no gradient to give back.
  - `models.diff_spring_mass_model.DiffSpringMassModel` wraps
    `diff_spring_mass/`'s real-topology differentiable simulator.
- **`models.ports.TrainableSonificationModel`** — extends `SonificationModel`
  with `loss(excitation, target)`, `fit_step(excitation, target)`, and
  `parameters()`. Only differentiable models satisfy it —
  `DiffSpringMassModel` does; `SonoboxModel` deliberately doesn't, matching
  the fact that SonoBox itself only ever implements the forward path.
- **`data.ports.DataSource`** — `list_ids()` / `get(example_id) -> TrainingExample`
  (an excitation + target `AudioSignal` pair), agnostic to where an
  example's target comes from:
  - `data.filesystem_source.FilesystemDataSource` — precomputed
    `(excitation, target)` pairs already lying around on disk.
  - `data.live_model_source.LiveModelDataSource` — generates the target by
    calling *any* `SonificationModel.forward()` right now (e.g. a
    `SonoboxModel`, as the ground-truth target `DiffSpringMassModel` trains
    against — the "given a real recording plus its driving trajectory,
    recover a spring-mass model that reproduces it" use case
    `diff_spring_mass/real_config.py` describes).
  - A remote/object-store `DataSource` (for training on a GPU cluster
    separate from wherever SonoBox itself runs — SonoBox is a Processing/Java
    GUI app, unlikely to run well headless on a training cluster) is a
    natural third implementation; nothing else needs to change to add one,
    since a training loop only ever depends on `DataSource`, never on how a
    given implementation gets its bytes.

Composing them — fitting a `DiffSpringMassModel` against a live SonoBox pass:

```python
sonobox = SonoboxModel(OSCTransport(ip, port), simulator_path=DEFAULT_SIMULATOR_PATH)
source = LiveModelDataSource(sonobox, excitation_by_id={"injection_000": excitation})

model = DiffSpringMassModel(real_sys, node_class, spring_class)
example = source.get("injection_000")
loss = model.fit_step(example.excitation, example.target)
```

### Naming conventions

New models and data sources are expected to follow the pattern the two
existing ones already set, so both are easy to find and nothing needs
special-casing to plug in:

| Thing | Lives at | Named | Implements |
|---|---|---|---|
| A model's own algorithm (if it needs one — SonoBox doesn't, it's just an OSC replay) | `src/<snake_case_name>/` (e.g. `diff_spring_mass/`) | package docstring states forward-only vs. forward+inverse | — |
| A model's `SonificationModel` wrapper | `src/models/<snake_case_name>_model.py` | class `<PascalCaseName>Model` (e.g. `DiffSpringMassModel`, `SonoboxModel`) | `models.ports.SonificationModel`, plus `TrainableSonificationModel` only if it's differentiable |
| A data source | `src/data/<snake_case_name>_source.py` | class `<PascalCaseName>DataSource` (e.g. `FilesystemDataSource`, `LiveModelDataSource`) | `data.ports.DataSource` |
| Either one's tests | `test/test_<snake_case_name>_model.py` / `test/test_<snake_case_name>_source.py` | — | a Protocol-conformance test (`isinstance(x, SonificationModel)`/`DataSource`) plus behavior tests, following `test_diff_spring_mass_model.py`/`test_sonobox_model.py`/`test_data_sources.py` |

Use the `sonification-scaffold` skill (`.claude/skills/sonification-scaffold/`)
to generate this scaffolding — placeholder implementation, wrapper class,
and test file — for a new model or data source.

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
(event_sonification.proximity_cues — the module every proximity-driven mode
shares), cue synthesis, live-state thread safety, boundary-line extraction,
and the entry point's argument handling / batch dispatch / early-exit paths.
It does not exercise a live SonoBox process or real OCT data — see "Running
the sonification" above for that.

Most of pipeline/'s own tests (`test_pipeline_transport.py`) are
adapter-agnostic: they exercise `BaseIOCTSonification`'s excitation
callbacks against `test/fakes.py`'s `RecordingTransport` — a
`SoundEngineTransport` that records calls instead of sending OSC — and
assert on *what* the pipeline told the transport to do, not on how a
specific adapter sends it. Only `test_osc_transport.py` and
`test_osc_raw_client.py` are OSC-specific (they check `OSCTransport`/
`OSC_Transmitt_Process` produce the right OSC address and args) — that's the
one place OSC as a wire format is actually under test, matching the
adapter/port split described in "Adapters & dependency injection" above.

## Main Contributors

We acknowledge the main contributors:

- [@luisdavid64](https://github.com/luisdavid64)
- [@SasanMatinfar](https://github.com/SasanMatinfar)
- [@frzlff](https://github.com/frzlff)
