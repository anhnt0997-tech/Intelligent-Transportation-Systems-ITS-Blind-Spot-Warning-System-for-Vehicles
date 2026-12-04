"""Adapt COCO detectors to the shared [xyxy, score, class] checkpoint format."""

from pathlib import Path

import cv2
import numpy as np
import torch

from counting import CLASSES
from sample_data import ASSETS, WEIGHTS, YOLO_HASH, download, prepare_yolo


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

    def __init__(self, input_size=640):
        from ultralytics import YOLO

        self.input_size = input_size
        prepare_yolo()
        self.model = YOLO(str(self.weights))
        self.class_ids = class_mapping(self.model.names.items())

    def __call__(self, frame):
        result = self.model.predict(frame, classes=list(self.class_ids), conf=CONFIDENCE,
                                    imgsz=self.input_size, rect=self.input_size != 320, device="cpu", verbose=False)[0]
        detections = result.boxes.data.cpu().numpy().astype(np.float32, copy=True)
        detections[:, 5] = [self.class_ids[int(label)] for label in detections[:, 5]]
        return detections


class SsdLiteDetector:
    weights_sha256 = "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"
    model_name = "SSDLite320 MobileNetV3 Large COCO_V1"
    input_size = 320

    def __init__(self):
        from torchvision.models.detection import (
            SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large,
        )

        weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
        self.weights = ASSETS / Path(weights.url).name
        download(weights.url, self.weights, self.weights_sha256)
        categories = weights.meta["categories"]
        self.class_ids = class_mapping(enumerate(categories))
        self.transform = weights.transforms()
        self.model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None,
                                                  num_classes=len(categories), score_thresh=CONFIDENCE)
        self.model.load_state_dict(torch.load(self.weights, map_location="cpu", weights_only=True))
        self.model.to("cpu").eval()

    @torch.inference_mode()
    def __call__(self, frame):
        rgb = torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
        result = self.model([self.transform(rgb)])[0]
        labels = result["labels"].numpy()
        keep = np.isin(labels, list(self.class_ids))
        return np.column_stack((result["boxes"].numpy()[keep], result["scores"].numpy()[keep],
                                [self.class_ids[int(label)] for label in labels[keep]])).astype(np.float32)
