import glob
import os
import cv2
import numpy as np


"""
Intended Mapping:
    0: background
    1: needle
    2: retina
    3: vitreous
"""

mapping_dict = {
    0: 0,
    4: 0,
    1: 2,
    6: 2,
    3: 3,
    2: 1
}

PATH = "/Users/luisreyes/Sonify/SonifyOCT/data/processed/Needle_in_sight/Syntheseyes_31_01_2026_02/Injection01_seg"
PATH_OUT = "/Users/luisreyes/Sonify/SonifyOCT/data/processed/Needle_in_sight/Syntheseyes_31_01_2026_02/Injection01_segmentation"

globs = glob.glob(f"{PATH}/*.png")
if not os.path.exists(PATH_OUT):
    os.makedirs(PATH_OUT)
for g in globs:
    print(g)
    img = cv2.imread(g, cv2.IMREAD_UNCHANGED)
    out = np.zeros_like(img)
    for k, v in mapping_dict.items():
        out[img == k] = v
    filename = os.path.basename(g)
    cv2.imwrite(os.path.join(PATH_OUT, filename), out)