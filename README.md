# IOCT Sonification

This is the public, code-ready branch of our iOCT sonification project. The goal is to make our methods accessible and reproducible for the research community.

The main Python entrypoints are in [sonify_core](./sonify_core/), the physics-based sound engine is in [processing_sonobox](./processing_sonobox/), and scripts for supplementary visual outputs are in [visualization](./visualization/).

## Paper

Our paper was early accepted at MICCAI 2026.

- Preprint: https://arxiv.org/abs/2605.14500

## Environment Setup

Create a Python environment and install dependencies:

```bash
conda create -n ioct_sonification
conda activate ioct_sonification
pip install --upgrade pip
pip install -r requirements.txt
```

Optional: set up ROS if you plan to use the ROS-based sonification pipeline.

- ROS docs: https://docs.ros.org/en/jazzy/index.html

## Data

The data used in this project is available at:

- Google Drive: https://drive.google.com/drive/folders/1gcgOm_PxiAJpKf4fzR0BYAVVSaAofMr5?usp=sharing

Repository-local data folder structure (if you place data locally):

1. Pig eye data in [data/pigeye_samples](./data/pigeye_samples)
2. Syntheseyes data in [data/Syntheseyes_joint](./data/Syntheseyes_joint)

An example script to remap Syntheseyes data to this repository format is available at [sonify_core/utils/remapping_syntheseyes.py](./sonify_core/utils/remapping_syntheseyes.py).

## Sonification Variants

Expected segmentation classes:

- `0`: Background
- `1`: Needle
- `2`: ILM
- `3`: RPE

### Physics-Based iOCT Sonification

```bash
python sonify_core/ioct_sonification.py /path/to/sequence --ranges RANGES_ID
```

If segmentation masks are unavailable, the segmentation model is used to infer them.

To synthesize audio, the Processing project at [processing_sonobox](./processing_sonobox/) must be compiled and configured (see [sonify_core/scripts/simulator_script.sh](./sonify_core/scripts/simulator_script.sh)).

### ROS Physics-Based iOCT Sonification

```bash
python sonify_core/ros_ioct_sonification.py
```

You may mock image streaming through ROS using [sonify_core/scripts/ros_pub.sh](./sonify_core/scripts/ros_pub.sh).

### Distance-Based Sonification

```bash
python sonify_core/distance_ioct_sonification.py /path/to/sequence
```

This mode uses SuperCollider. Start the SuperCollider server with [sonify_core/dist_sonification_main.scd](./sonify_core/dist_sonification_main.scd). A Python/Supriya variant is available at [sonify_core/dist_sonification_main.py](./sonify_core/dist_sonification_main.py).

## Main Contributors

We acknowledge the main contributors:

- [@luisdavid64](https://github.com/luisdavid64)
- [@SasanMatinfar](https://github.com/SasanMatinfar)