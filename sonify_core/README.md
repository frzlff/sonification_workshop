# iOCT sonification — physics-based sound modelling

A research codebase for driving SonoBox (a physical mass-spring sound model,
implemented as a Processing/Java application) frame-by-frame through OCT
B-scan sequences. Runs fully unattended (`--headless`), making it usable as
an offline ground-truth generator — e.g. for training physics-informed
neural network approaches (PINODE and similar) against SonoBox's behavior.

## Data Format

Expected classes:

0: Background
1: Needle
2: ILM
3: RPE

## Module map — where to find/add functionality

```
ioct_sonification.py      Entry point / orchestration only. Read this first for the
                           overall call order; the actual mechanics live in the
                           modules below, each independently importable/testable.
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
segmentation/               Live ONNX B-scan segmentation (inference.py) and
                           segmentation post-processing (segment_bscan.py).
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
tests/                      pytest suite for the modules above — see "Tests" below.
```

## Running it

```
    python ioct_sonification.py /path/to/sequence --ranges RANGES_ID
```

This parses the OCT B-scan images. If no segmentation masks exist alongside
the sequence (as a sibling `<folder>_segmentation` directory), a segmentation
network is used to infer them.

To produce audio, the [SonoBox Processing project](../processing_sonobox) must
be compiled and exported (Processing → File → Export Application), with its
binary path configured in [scripts/simulator_script.sh](./scripts/simulator_script.sh).
The script starts and stops this process automatically, and mutes its
real-time audio output (SonoBox always plays back live as it synthesizes; the
recorded WAV is a separate internal tap, unaffected by muting) — no manual
interaction is required.

Pass `--headless` to also skip every GUI window on the Python side, enabling
unattended batch runs:

```
    python ioct_sonification.py /path/to/root_folder --folder_mode batch --headless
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
directory, regardless of which directory you invoke the script from.

## Tests

```
    pip install -r ../requirements.txt   # includes pytest
    pytest
```

Covers the deterministic, I/O-light logic: proximity/loudness/rate math
(psychoacoustics.proximity_cues — the module every proximity-driven mode
shares), cue synthesis, the SonoBox subprocess lifecycle helpers, live-state
thread safety, boundary-line extraction, and the entry point's argument
handling / batch dispatch / early-exit paths. It does not exercise a live
SonoBox process or real OCT data — see "Running it" above for that.
