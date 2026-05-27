# IOCT Sonification


The entrypoint for iOCT sonification can be found in the [sonify_core](./sonify_core/) folder, which includes its own README.

The sound engine can be found at [processing_sonobox](./processing_sonobox/) and is a modified version of the sound model used in Biosonix.

The [visualization](./visualization/) folder contains scripts for producing videos for the supplementary material.

# Environment

Create an environment as follows

## Environment Setup

Create a Python virtual environment called `ioct_sonification` and install the required dependencies.

```bash
conda create -n ioct_sonification 

conda activate ioct_sonification

pip install --upgrade pip

pip install -r requirements.txt
```

You may also set up [ros](https://docs.ros.org/en/jazzy/index.html)


# Data Organization

We have two datasets in this repo:

1. The [pig eye dataset](data/pigeye_samples)
2. The [syntheseyes dataset](/home/luis/Projects/ioct_sonification/data/Syntheseyes_joint)

An example on how to remap syntheseyes data to the format used in this repo for local experiments can be found in [here](sonify_core/utils/remapping_syntheseyes.py)