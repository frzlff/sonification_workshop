# IOCT Sonification — research codebase

A research codebase for driving SonoBox (a physical mass-spring sound model,
implemented as a Processing/Java application) frame-by-frame through OCT
B-scan sequences. Runs fully unattended (`--headless`), making it usable as
an offline ground-truth generator as well as for sonification-design
research itself.

The entry point and every supporting module are in [sonify_core](./sonify_core/)
(see the module map below). The sound engine itself (Processing/Java source)
is in [processing_sonobox](./processing_sonobox/).

## Paper

This has the means to build the sonification in this paper. This is the baseline, from which we start.

- Preprint: https://arxiv.org/abs/2605.14500

## Related repositories

This repo used to carry three unrelated purposes; they were split apart in
August 2026. What lives where now:

| Repo | Purpose |
|---|---|
| **`ioct_sonification`** | **This repo.** Sonify OCT B-scan sequences with SonoBox: tracking, segmentation, the live per-frame excitation pipeline, and the event-driven sonification modes. |
| `diff_spring_mass` | SonoBox's mass-spring physics reimplemented in numpy/JAX so it can be simulated forward *and fit backward*. Pure numeric — never launches SonoBox. Trains against artifacts this repo exports (see [Exporting a session's real config](#exporting-a-sessions-real-config)). |
| `sonobox_playground` | Running SonoBox itself with arbitrary configurations — synthetic grids, engine benchmarks — with none of the OCT machinery. |

`processing_sonobox/` exists in both this repo and `sonobox_playground`,
deliberately, so each is runnable standalone. So do
`transport/osc_transport.py`, `transport/osc_raw_client.py` and
`utils/processing_utils.py`. **This repo is the canonical copy of all four** —
the full pipeline is what exercises them. Port changes over.

## Environment Setup

```bash
conda create -n ioct_sonification
conda activate ioct_sonification
pip install --upgrade pip
pip install -r requirements.txt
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
importable/testable modules), `test/` (the pytest suite), `scripts/`
(runnable entry points) — plus the Python entry-point script itself,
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
                                   physical-model sonification via SonoBox.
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
                                   SonoBox over OSC.
            osc_raw_client.py        OSC_Transmitt_Process — raw per-message OSC sender
                                   OSCTransport wraps.
            null_transport.py        NullTransport — no-op default; constructing a session
                                   never has an OSC/SonoBox side effect unless a real
                                   transport is explicitly injected.
            onnx_segmentation.py     OnnxSegmentationBackend — the ONNX B-scan model,
                                   loaded once at construction (not at import time).
        settings_sonify.py          Shared constants (range params, node grid, ...).
        sonification_configs/       Sound-model JSON config template.
    test/                       pytest suite for the modules above — see "Tests" below.
    scripts/
        simulator_script.sh         Launches/mutes the exported SonoBox binary — see
                                   "Running the sonification" below.
        export_real_config.py       Exports a session's real per-node/per-spring values and
                                   real excitation for the diff_spring_mass repo — see
                                   "Exporting a session's real config" below.
processing_sonobox/            SonoBox itself (Processing/Java source + exported binary).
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

## Exporting a session's real config

SonoBox never persists what a session actually ran: the JSON it boots from
carries only uniform defaults, and the real per-node mass / per-spring
stiffness+damping are pushed over OSC at session start by
`OSCTransport.set_sonification_params`. The real excitation is likewise
computed per frame and sent, never stored.

`scripts/export_real_config.py` recovers both — by calling the same
deterministic functions a live session calls, not by reimplementing
tracking/segmentation/classification — and writes them as an artifact:

```bash
python sonify_core/scripts/export_real_config.py \
    /path/to/injection_000 --out /path/to/injection_000_real_config
```

That artifact (`son_config.json` + `real_config.npz`) is what the
`diff_spring_mass` repo's `real_config.load_real_config()` reads to fit a
differentiable model against a real recording. The reconstruction lives here
rather than there because its `_spring_params` mirrors
`transport/osc_transport.py`'s `set_sonification_params` combination rule
line for line — keeping the two in one repo is what stops them drifting
apart. See the script's module docstring for the full artifact contract and
for what is deliberately *not* replicated.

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
the export's per-spring combination rule, and the entry point's argument
handling / batch dispatch / early-exit paths. It does not exercise a live
SonoBox process or real OCT data — see "Running the sonification" above for
that.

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
