"""
Pure B-scan segmentation logic (preprocessing, ONNX inference, remapping).
Stateless — takes an onnxruntime InferenceSession + its input name as
arguments rather than owning one, so importing this module never loads a
model. See transport.onnx_segmentation.OnnxSegmentationBackend for the
SegmentationBackend adapter that owns the session (loaded once, at
construction) and is what pipeline code should actually depend on.
"""
from pathlib import Path

import numpy as np
import cv2
import time

ONNX_PATH = Path(__file__).parents[3] / "weights/BScanSeg/segmentation.onnx"

color_map = np.array([
    [0, 0, 0],        
    [255, 99, 71],    
    [60, 179, 113],   
    [30, 144, 255],    
    [255, 215, 0],
], dtype=np.uint8)


def read_bscan_image_as_tensor(path):
    """Load a B-scan image and preprocess it to the model's (1, 1, 256, 256) grayscale float32 input tensor. Returns (tensor, original_shape)."""
    img = cv2.imread(path)
    orig_shape = img.shape
    img = cv2.resize(img, (256, 256))
    img = img.astype(np.float32) / 255.0
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    input_tensor = img[np.newaxis, np.newaxis, :, :]

    return input_tensor, orig_shape

def get_probabilities(bscan_tensor, onnx_session, input_name):
    """Run the ONNX model on one preprocessed tensor; returns per-class probability maps (squeezed to drop the batch dim)."""
    inputs = {input_name: bscan_tensor}
    outputs = onnx_session.run(None, inputs)
    probs = outputs[0].squeeze()

    return probs


def segment_bscan(img, onnx_session, input_name, threshold=0.5):
    """
    Segment a preprocessed B-scan tensor: threshold per-pixel class
    probabilities, then take the argmax class per pixel. Returns
    (segmentation, global_confidence), where global_confidence is the mean
    of each pixel's max class probability.
    """
    probs = get_probabilities(img, onnx_session, input_name)
    global_confidence = np.mean(np.max(probs, axis=0))
    thresh_mask = np.zeros_like(probs)
    thresh_mask[probs > threshold] = 1
    probs = probs * thresh_mask
    segmentation = np.argmax(probs, 0)
    return segmentation, global_confidence

def preprocess_and_segment_bscan(path, onnx_session, input_name, threshold=0.9):
    """Load, segment, and resize a B-scan back to its original resolution, remapping to this pipeline's class ids. Returns (segmentation, global_confidence)."""
    input_tensor, orig_shape = read_bscan_image_as_tensor(path)
    segmentation, global_confidence = segment_bscan(input_tensor, onnx_session, input_name, threshold)
    segmentation = cv2.resize(segmentation.astype(np.uint8), (orig_shape[1], orig_shape[0]), interpolation=cv2.INTER_NEAREST)
    segmentation = remap_segments(segmentation)
    return segmentation, global_confidence

def remap_segments(segmentation):
    """Remap this ONNX model's raw class ids (0=bg, 1=ILM, 2=RPE, 3=needle) to this pipeline's convention (0=bg, 1=needle, 2=ILM, 3=RPE)."""
    remapped = segmentation.copy()
    remapped[segmentation == 0] = 0
    remapped[segmentation == 3] = 1
    remapped[segmentation == 1] = 2
    remapped[segmentation == 2] = 3
    return remapped
