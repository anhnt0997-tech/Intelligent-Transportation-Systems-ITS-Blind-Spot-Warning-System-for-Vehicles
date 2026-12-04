"""Shared VnTraffic crop, in the 960×540 analysis plane."""

import hashlib

import cv2
import numpy as np
import torch

PLANE = (960, 540)
ORIGIN = (420, 220)
SIZE = 320
REGION = (*ORIGIN, ORIGIN[0] + SIZE, ORIGIN[1] + SIZE)


def pixels(frame):
    if frame.shape != (PLANE[1], PLANE[0], 3):
        raise ValueError("The shared crop requires a 960×540 BGR frame")
    x, y, right, bottom = REGION
    return np.ascontiguousarray(frame[y:bottom, x:right])


def restore(boxes):
    boxes[:, :4] += (*ORIGIN, *ORIGIN)
    return boxes


def verify_tensor(detector, model, frame):
    """Check actual network input against the RGB pixels of the shared crop."""
    if detector == "yolo":
        model(frame)  # Initializes AutoBackend before the hook is attached.
        module = model.model.predictor.model
        mean, std = 0, 1
    else:
        module = model.model.backbone
        mean, std = 0.5, 0.5
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    expected = (torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255 - mean) / std
    observed = []

    def check(_, args):
        tensor = args[0]
        torch.testing.assert_close(tensor, expected, atol=1e-6, rtol=0)
        observed.append(list(tensor.shape))

    handle = module.register_forward_pre_hook(check)
    try:
        model(frame)
    finally:
        handle.remove()
    if observed != [[1, 3, SIZE, SIZE]]:
        raise RuntimeError(f"Unexpected network input: {observed}")
    return {"nchw": observed[0], "rgb_sha256": hashlib.sha256(rgb).hexdigest(),
            "max_allowed_pixel_error_after_normalization": 1e-6, "device": "cpu"}
