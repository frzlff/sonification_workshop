# IOCT Sonification — research codebase

This branch is a compact research codebase built around the physics-based
sonification pipeline: driving SonoBox (a physical mass-spring sound model)
through OCT B-scan sequences, headlessly and unattended, so it can serve as a
ground-truth generator for physics-informed approaches (e.g. PINODE) as well
as for sonification-design research itself.

The entry point and every supporting module are in [sonify_core](./sonify_core/)
— see [sonify_core/README.md](./sonify_core/README.md) for the module map,
the sonification modes it produces, and the test suite. The sound engine
itself (Processing/Java source) is in [processing_sonobox](./processing_sonobox/).

## Paper

This work builds on our paper, early accepted at MICCAI 2026.

- Preprint: https://arxiv.org/abs/2605.14500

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

## Running the sonification

```bash
python sonify_core/ioct_sonification.py /path/to/sequence --ranges RANGES_ID
```

If segmentation masks are unavailable, the segmentation model is used to infer them.

To synthesize audio, the Processing project at [processing_sonobox](./processing_sonobox/) must be compiled and exported (see [sonify_core/scripts/simulator_script.sh](./sonify_core/scripts/simulator_script.sh)). See [sonify_core/README.md](./sonify_core/README.md) for the full set of sonification modes this script generates, the `--headless`/batch-mode flags, and how to run its test suite.

## Main Contributors

We acknowledge the main contributors:

- [@luisdavid64](https://github.com/luisdavid64)
- [@SasanMatinfar](https://github.com/SasanMatinfar)
