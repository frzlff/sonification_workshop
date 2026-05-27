#!/bin/bash
# python ros_ext/image_pub.py \
#   --ros-args \
#   -p image_dir:=/Users/luisreyes/Sonify/SonifyOCT/data/processed/SynthesEyes/Injection04 \
#   -p seg_dir:=/Users/luisreyes/Sonify/SonifyOCT/data/processed/SynthesEyes/Injection04_segmentation
python ros_ext/image_pub.py \
  --ros-args \
  -p image_dir:=/Users/luisreyes/Sonify/SonifyOCT/data/processed/SynthesEyes/Injection02 \
  -p seg_dir:=/Users/luisreyes/Sonify/SonifyOCT/data/processed/SynthesEyes/Injection02_segmentation