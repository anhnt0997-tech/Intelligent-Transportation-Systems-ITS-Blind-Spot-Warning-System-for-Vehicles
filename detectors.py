"""Adapt YOLO COCO detections to the shared [xyxy, score, class] checkpoint format."""

import numpy as np

from counting import CLASSES
from sample_data import WEIGHTS, YOLO_HASH, prepare_yolo


CONFIDENCE = 0.10


def class_mapping(categories):
    """Map model metadata to the stable class IDs already used by YOLO checkpoints."""
    ids_by_name = {name: model_id for model_id, name in categories}
    return {ids_by_name[name]: class_id for class_id, name in CLASSES.items()}


class YoloDetector:
    weights = WEIGHTS
    weights_sha256 = YOLO_HASH
    model_name = "YOLO11n COCO"
    input_size = 640

    def __init__(self):
        from ultralytics import YOLO

        prepare_yolo()
        self.model = YOLO(str(self.weights))
        self.class_ids = class_mapping(self.model.names.items())

    def __call__(self, frame):
        result = self.model.predict(frame, classes=list(self.class_ids), conf=CONFIDENCE,
                                    imgsz=self.input_size, rect=True, device="cpu", verbose=False)[0]
        detections = result.boxes.data.cpu().numpy().astype(np.float32, copy=True)
        detections[:, 5] = [self.class_ids[int(label)] for label in detections[:, 5]]
        return detections
