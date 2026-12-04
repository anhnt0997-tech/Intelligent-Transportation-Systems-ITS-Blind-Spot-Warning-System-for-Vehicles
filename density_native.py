"""Measure presence in a region after full-source-resolution YOLO11n inference."""

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import torch

from sample_data import ASSETS, VIDEO, VIDEO_HASH, WEIGHTS, YOLO_HASH, prepare

ROOT = Path(__file__).resolve().parent
MEDIA = ROOT / "comparison" / "yolo-media"
REFERENCE = ROOT / "comparison" / "reference" / "density-ground-truth.csv"
FIRST_FRAME, FRAME_COUNT = 0, 120
NATIVE_WIDTH, NATIVE_HEIGHT = 1920, 1080
FPS = Fraction(30)
ROI = (896, 830, 1424, 1020)
CONFIDENCE = 0.10
WARMUP = 6
VEHICLE_CLASSES = ("car", "motorcycle", "truck")
FRAME_COLUMNS = ("frame", "source_frame", "yolo", "reference", "absolute_error")


def inside(x, y):
    return ROI[0] <= x <= ROI[2] and ROI[1] <= y <= ROI[3]


def reference_labels():
    reviewed = {f: set() for f in range(FIRST_FRAME, FIRST_FRAME+FRAME_COUNT)}
    with REFERENCE.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            frame, ident = int(row["frame"]), int(row["id"])
            x1, x2, y2 = (float(row[key]) * 2 for key in ("x1", "x2", "y2"))
            if not inside((x1+x2)/2, y2) or ident in reviewed[frame]:
                raise ValueError(f"Invalid reviewed reference ID {ident} at frame {frame}")
            reviewed[frame].add(ident)
    assert sum(map(len, reviewed.values())) == 134
    return reviewed, hashlib.sha256(REFERENCE.read_bytes()).hexdigest()


def load_frames():
    cap = cv2.VideoCapture(str(VIDEO))
    try:
        width, height, fps = (cap.get(key) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
        if (width, height) != (NATIVE_WIDTH, NATIVE_HEIGHT) or abs(fps - float(FPS)) > 1e-4:
            raise ValueError(f"Unexpected native decode {width}×{height} at {fps} FPS")
        if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != 510:
            raise ValueError("Expected the original 510-frame VnTraffic file")
        for f in range(FIRST_FRAME + FRAME_COUNT):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Could not read native source frame {f}")
            if f >= FIRST_FRAME:
                yield f, frame
    finally:
        cap.release()


def encode_args(output):
    return ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "bgr24",
            "-video_size", f"{NATIVE_WIDTH}x{NATIVE_HEIGHT}", "-framerate", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
            "-crf", "19", "-g", "12", "-preset", "fast", "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]


def draw(frame, detections):
    cv2.rectangle(frame, ROI[:2], ROI[2:], (71, 232, 255), 4, cv2.LINE_AA)
    for x1, y1, x2, y2, _, _ in detections:
        x, y = round((x1+x2)/2), round(y2)
        color = (110, 230, 144) if inside((x1+x2)/2,y2) else (186, 172, 147)
        cv2.rectangle(frame, (round(x1), round(y1)), (round(x2), round(y2)), color, 2, cv2.LINE_AA)
        cv2.circle(frame, (x,y), 5, color, -1, cv2.LINE_AA)


def write_csv(name, header, rows):
    with (MEDIA / name).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def write_counts(counts, in_region):
    classes = Counter(in_region)
    rows = []
    if not set(frame for frame, _ in classes).issubset(row[1] for row in counts):
        raise ValueError("ROI detection is outside the measured frames")
    for row in counts:
        frame, source, total, reference, error = row
        by_class = tuple(classes[source, name] for name in VEHICLE_CLASSES)
        if sum(by_class) != total:
            raise ValueError(f"Class counts do not sum to {total} at frame {frame}")
        rows.append((frame, source, total, reference, error, *by_class))
    write_csv("density-frames.csv", (*FRAME_COLUMNS, *VEHICLE_CLASSES), rows)


def classes_from_cache():
    with (MEDIA / "density-frames.csv").open(encoding="utf-8-sig", newline="") as stream:
        counts = [tuple(int(row[k]) for k in FRAME_COLUMNS) for row in csv.DictReader(stream)]
    if [row[:2] for row in counts] != [(i, FIRST_FRAME+i) for i in range(FRAME_COUNT)]:
        raise ValueError("Cached count CSV is missing frames or out of order")
    with (MEDIA / "density-boxes.csv").open(encoding="utf-8-sig", newline="") as stream:
        detections = [(int(row["source_frame"]), row["class"]) for row in csv.DictReader(stream) if row["in_roi"] == "True"]
    write_counts(counts, detections)


def run():
    from ultralytics import YOLO

    reviewed, reference_hash = reference_labels()
    prepare()
    model = YOLO(str(WEIGHTS))
    vehicles = {i: name for i, name in model.names.items() if name in VEHICLE_CLASSES}
    assert set(vehicles.values()) == set(VEHICLE_CLASSES)
    padded_height = math.ceil(NATIVE_HEIGHT/32) * 32
    params = {"imgsz": (padded_height, NATIVE_WIDTH), "rect": True, "conf": CONFIDENCE, "classes": list(vehicles),
              "device": "cpu", "verbose": False}
    frames = load_frames()
    first_idx, first = next(frames)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    for _ in range(WARMUP):
        model.predict(first, **params)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    # Allocate the pixel check once outside the latency measure. All measured frames are hook-checked for shape.
    torch_rgb = torch.from_numpy(cv2.cvtColor(first, cv2.COLOR_BGR2RGB)).permute(2,0,1).float()/255
    backend = model.predictor.model
    stride = int(backend.stride)
    assert NATIVE_WIDTH % stride == 0, "This source width must prevent letterbox upscale"
    assert padded_height == math.ceil(NATIVE_HEIGHT/stride) * stride
    pad = (padded_height-NATIVE_HEIGHT)//2
    tensor_sizes, proof = [], {}

    def check_shape(_, args):
        tensor = args[0]
        shape = list(tensor.shape)
        if shape != [1,3,padded_height,NATIVE_WIDTH]:
            raise ValueError(f"Unexpected tensor shape: {shape}")
        tensor_sizes.append(shape)

    def check_pixels(_, args):
        tensor = args[0].detach().cpu()
        content = tensor[0,:,pad:pad+NATIVE_HEIGHT,:]
        torch.testing.assert_close(content, torch_rgb, atol=1e-6, rtol=0)
        torch.testing.assert_close(tensor[:,:,:pad,:], torch.full_like(tensor[:,:,:pad,:],114/255), atol=1e-6, rtol=0)
        bottom = tensor[:,:,pad+NATIVE_HEIGHT:,:]
        torch.testing.assert_close(bottom, torch.full_like(bottom,114/255), atol=1e-6, rtol=0)
        proof.update({"source_frame":first_idx, "content_exact_within_1e-6":True,
                      "rgb_sha256": hashlib.sha256(cv2.cvtColor(first,cv2.COLOR_BGR2RGB)).hexdigest()})

    check = backend.register_forward_pre_hook(check_pixels)
    try:
        model.predict(first, **params)
    finally:
        check.remove()
    handle = backend.register_forward_pre_hook(check_shape)
    counts, boxes, times = [], [], []
    temporary = MEDIA / "density-writing.mp4"
    try:
        from itertools import chain

        with subprocess.Popen(encode_args(temporary), stdin=subprocess.PIPE) as encoder:
            with encoder.stdin as sink:
                for f, frame in chain([(first_idx, first)], frames):
                    assert frame.shape == (NATIVE_HEIGHT,NATIVE_WIDTH,3)
                    start = time.perf_counter_ns()
                    found = model.predict(frame, **params)[0].boxes.data.cpu().numpy()
                    elapsed = (time.perf_counter_ns()-start) / 1e6
                    picked = [row for row in found if inside(float(row[0]+row[2])/2,float(row[3]))]
                    gt = len(reviewed[f])
                    counts.append((f-FIRST_FRAME,f,len(picked),gt,abs(gt-len(picked))))
                    times.append((f,elapsed))
                    boxes.extend((f,vehicles[int(c)], float(s), *map(float,(x1,y1,x2,y2)), inside(float(x1+x2)/2,float(y2)))
                                 for x1,y1,x2,y2,s,c in found)
                    draw(frame,found)
                    sink.write(frame.tobytes())
                    if len(counts) % 45 == 0:
                        print(f"{len(counts)}/{FRAME_COUNT} native frames", flush=True)
            if encoder.wait():
                raise RuntimeError("FFmpeg could not create the native preview")
    finally:
        handle.remove()
    assert len(tensor_sizes) == len(counts) == FRAME_COUNT
    temporary.replace(MEDIA / "density.mp4")
    write_counts(counts, ((row[0], row[1]) for row in boxes if row[-1]))
    write_csv("density-boxes.csv", ("source_frame","class","score","x1","y1","x2","y2","in_roi"), boxes)
    write_csv("density-timing.csv", ("source_frame","detector_ms"), times)
    errors = [row[-1] for row in counts]
    result = {"frames":FRAME_COUNT,"first_source_frame":FIRST_FRAME,"fps":float(FPS),"fps_fraction":str(FPS),
              "source_size":[NATIVE_WIDTH,NATIVE_HEIGHT],"tensor_nchw":tensor_sizes[0],"tensor_shape_checks":len(tensor_sizes),
              "network_content_xyxy":[0,pad,NATIVE_WIDTH,pad+NATIVE_HEIGHT],"input_proof":proof,
              "pad_tblr":[pad,padded_height-NATIVE_HEIGHT-pad,0,0],"source_sha256":VIDEO_HASH,"weights_sha256":YOLO_HASH,
              "reference_sha256":reference_hash,"roi":ROI,"score_floor":CONFIDENCE,"reviewed_frames":len(errors),
              "reference_observations":sum(map(len, reviewed.values())),"exact":sum(e==0 for e in errors),"mae":statistics.mean(errors),
              "median_ms":statistics.median(v for _,v in times),"torch_threads":torch.get_num_threads(),
              "warmup_calls":WARMUP+1,"metrics_timing":"CPU detector call; excludes image decode, drawing and encoding"}
    (MEDIA / "density-summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes-from-cache", action="store_true", help="Update class counts from saved detections without inference")
    args = parser.parse_args()
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ASSETS / "settings"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("YOLO_OFFLINE", "true")
    (classes_from_cache if args.classes_from_cache else run)()
