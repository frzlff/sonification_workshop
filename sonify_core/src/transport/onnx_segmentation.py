"""OnnxSegmentationBackend: SegmentationBackend implementation backed by the ONNX B-scan model in weights/BScanSeg/."""
from __future__ import annotations

import onnxruntime as ort

from segmentation.inference import ONNX_PATH, preprocess_and_segment_bscan


class OnnxSegmentationBackend:
    """
    Loads the ONNX B-scan segmentation model once, at construction time (not
    at import time — the old segmentation.inference module created its
    ort.InferenceSession as a module-level global, so merely importing it
    loaded the model as a side effect, even for code that never segments
    anything). Used as a fallback wherever a sequence has no precomputed
    segmentation masks — see segment_bscan.py's docstring for the format.
    """

    def __init__(self, onnx_path=ONNX_PATH, providers=("CoreMLExecutionProvider", "CPUExecutionProvider")):
        self._session = ort.InferenceSession(onnx_path, providers=list(providers))
        self._input_name = self._session.get_inputs()[0].name

    def segment(self, image_path: str, *, threshold: float = 0.9):
        """Returns (segmentation mask remapped to this pipeline's class ids, global_confidence)."""
        return preprocess_and_segment_bscan(image_path, self._session, self._input_name, threshold=threshold)
