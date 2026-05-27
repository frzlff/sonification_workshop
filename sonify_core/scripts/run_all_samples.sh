#!/bin/bash

# Get all subfolders that don't end in segmentation
# conda activate ros_env

DATA_PATH="/Users/luisreyes/Sonify/SonifyOCT/data/processed/Needle_in_sight_split/Syntheseyes_joint_simplified"
FOLDERS=$(find "$DATA_PATH" -type d ! -name "*segmentation*")
for FOLDER in $FOLDERS; do
    echo "Processing folder: $FOLDER"
    python variable_rate_lite_spline_based_simulation.py "$FOLDER" --ranges SETUP_SPLINES
done