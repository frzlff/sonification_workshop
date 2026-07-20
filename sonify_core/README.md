# iOCT sonification using physics-based sound modelling

## Data Format

Expected classes:

0: Background
1: Needle
2: ILM
3: RPE

## Running it

```
    python ioct_sonification.py /path/to/sequence --ranges RANGES_ID
```

This script parses the iOCT images. If no segmentation masks exist alongside the
sequence, a segmentation network is used to obtain masks from the B-scans.

To produce audio, the [SonoBox Processing project](../processing_sonobox) must be
compiled and exported (Processing → File → Export Application), and its binary path
configured in [scripts/simulator_script.sh](./scripts/simulator_script.sh). The
script starts and stops this process automatically — no manual interaction is
required, so a batch of scans can be run unattended (`--folder_mode batch`).
That script also mutes SonoBox's real-time audio output (it always plays back
live as it synthesizes); the recorded WAV is unaffected, since it's tapped from
the same computed samples independent of what's actually audible.

Pass `--headless` to additionally skip every GUI window on the Python side
(only relevant if you're watching a run live and don't want the OpenCV preview
windows). SonoBox's own window still appears on your display regardless —
hiding that too requires running it under a virtual framebuffer (e.g. Xvfb),
which isn't set up in this repo.

## Cues

`--cue_type` selects which sonification cue(s) to generate alongside the base
recording, as a comma-separated list or `all`:

- `cue1` / `cue2`: one-shot transition earcons played on tissue-entry events.
  `cue1` matches SonoBox's timbre at the moment of transition; `cue2` uses a
  per-class median timbral profile, so the same tissue always sounds the same.
- `cue3`: the base SonoBox recording itself (fixed-rate excitation, see
  `--sonification_rate`).
- `cue4` / `cue5`: a continuous proximity beep, independent of SonoBox. Beep
  rate and loudness are driven by distance to the ILM/RPE boundaries (rate:
  4Hz right after the ILM, ramping to `--sonification_rate` at the RPE,
  relative to local retina thickness; loudness: a smooth sigmoid rise
  approaching the ILM, a plateau between ILM and RPE, then a sharp falloff
  past the RPE). `cue5` additionally varies its carrier pitch by tissue class,
  using the same per-class method as `cue2`.
- `cue6`: SonoBox's own excitation rate driven by that same ILM/RPE distance
  measure, instead of a fixed rate — a second, independent live pass through
  the sequence.
