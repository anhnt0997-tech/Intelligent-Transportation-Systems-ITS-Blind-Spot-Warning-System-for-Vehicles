import argparse
import csv
import hashlib
import json
import os
import platform
import sqlite3
import tempfile
import time
from collections import Counter, defaultdict, deque
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from counting import (
    CATEGORIES, CLASSES, DIRECTION_LABELS, REFERENCE_FILE, REVIEW_LAST_FRAME, VEHICLE_LABELS,
    CountingLine, load_reference_events,
)
from sample_data import ASSETS, VIDEO, VIDEO_HASH, prepare_video

config_dir = ASSETS / "settings"
config_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_OFFLINE", "true")

import cv2
import numpy as np
import torch
from filelock import FileLock
from PIL import Image, ImageDraw, ImageFont
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml

from detectors import CONFIDENCE, SsdLiteDetector, YoloDetector
import crop320

COLORS = {"car": (75, 220, 110), "motorcycle": (65, 190, 255), "truck": (231, 141, 250)}
ROOT = Path(__file__).resolve().parent
WINDOW = "VnTraffic | Q / Esc"
SUMMARY_SECONDS = 5
PANEL_WIDTH = 408
CHART_MAX = 16
DIRECTION_COLORS = {"L-R": "#67c9ff", "R-L": "#ffbc6a"}
DETECTORS = {"yolo": YoloDetector, "ssd": SsdLiteDetector}
LEGACY_YOLO_SIGNATURE = "4e98dd2231749aabb450011dcbae0ad21d6db4eb7f51446c569579fad5a746a4"


def font(size, bold=False):
    fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    filename = "segoeuib.ttf" if bold else "segoeui.ttf"
    return ImageFont.truetype(str(fonts / filename), size)


def counting_line_label():
    text = "Vạch đếm"
    label_font = font(13, True)
    left, top, right, bottom = label_font.getbbox(text)
    label = Image.new("RGB", (right - left + 12, bottom - top + 2), "#141e2e")
    ImageDraw.Draw(label).text((6 - left, 1 - top), text, font=label_font, fill="white")
    return cv2.cvtColor(np.asarray(label), cv2.COLOR_RGB2BGR)


def draw_count_chart(draw, counts):
    legend_font = font(15)
    for x, (direction, label) in zip((22, 206), DIRECTION_LABELS.items()):
        draw.rounded_rectangle((x, 66, x + 15, 78), radius=3, fill=DIRECTION_COLORS[direction])
        draw.text((x + 24, 72), label, font=legend_font, anchor="lm", fill="#e1eaf6")

    draw.rounded_rectangle((20, 90, 388, 252), radius=10, fill="#1d2a3d", outline="#3d4d65")
    plot_left, plot_right = 55, 372
    plot_top, baseline = 112, 220
    pixels_per_count = (baseline - plot_top) / CHART_MAX
    tick_font = font(13)
    for tick in range(0, CHART_MAX + 1, 4):
        y = round(baseline - tick * pixels_per_count)
        draw.line((plot_left, y, plot_right, y), fill="#495b72" if tick == 0 else "#35455b")
        draw.text((46, y), str(tick), font=tick_font, anchor="rm", fill="#bdcadc")
    draw.line((plot_left, plot_top, plot_left, baseline), fill="#495b72")

    value_font = font(15, True)
    vehicle_font = font(16, True)
    group_width = (plot_right - plot_left) / len(VEHICLE_LABELS)
    for i, (vehicle, label) in enumerate(VEHICLE_LABELS.items()):
        center = round(plot_left + group_width * (i + 0.5))
        draw.text((center, 236), label, font=vehicle_font, anchor="mm", fill="#eef4ff")
        for x, direction in zip((center - 20, center + 20), DIRECTION_LABELS):
            value = counts.get((vehicle, direction), 0)
            y = round(baseline - min(value, CHART_MAX) * pixels_per_count)
            color = DIRECTION_COLORS[direction]
            draw.rectangle((x - 14, y, x + 14, max(y, baseline - 1)), fill=color)
            draw.text((x, y - 3), str(value), font=value_font, anchor="mb", fill="white")
            if value > CHART_MAX:
                draw.polygon((x - 4, y + 8, x, y + 3, x + 4, y + 8), fill="#1d2a3d")


def draw_reviewed_comparison(draw, reference, scoped):
    draw.text((20, 274), f"Đối chiếu Ground Truth · khung 0–{REVIEW_LAST_FRAME}",
              font=font(20, True), anchor="lm", fill="white")
    top = 296
    draw.rounded_rectangle((20, top, 388, top + 166), radius=10, fill="#1d2a3d", outline="#3d4d65")
    columns = (34, 126, 234, 329)
    anchors = ("lm", "lm", "mm", "mm")
    header_font = font(14, True)
    for x, anchor, label in zip(columns, anchors, ("Loại xe", "Chiều đi", "Tham chiếu", "Demo lần chạy")):
        draw.text((x, top + 17), label, font=header_font, anchor=anchor, fill="#c3cfe1")
    rows = [(VEHICLE_LABELS[vehicle], DIRECTION_LABELS[direction],
             reference[vehicle, direction], scoped[vehicle, direction])
            for vehicle, direction in CATEGORIES]
    rows.append(("Tổng", "Cả hai chiều", sum(reference.values()), sum(scoped.values())))
    for index, row in enumerate(rows):
        y = top + 31 + 19 * index
        draw.line((32, y, 376, y), fill="#39495f")
        row_font = font(15, index == len(rows) - 1)
        for x, anchor, value in zip(columns, anchors, row):
            draw.text((x, y + 10), str(value), font=row_font, anchor=anchor, fill="white")
    draw.multiline_text((20, 470),
                        "Tham chiếu dùng quỹ đạo Ground Truth và loại\n"
                        "xe đã xác nhận. Biểu đồ và CSV đếm toàn clip.",
                        font=font(15), spacing=3, fill="#c3cfe1")


def counter_panel(height, counts, review=None):
    panel = Image.new("RGB", (PANEL_WIDTH, height), "#141e2e")
    draw = ImageDraw.Draw(panel)
    draw.line((0, 0, 0, height), fill="#55657c", width=2)
    draw.text((20, 36), "Lượt qua vạch", font=font(30, True), anchor="lm", fill="white")
    draw_count_chart(draw, counts)

    if review is not None:
        draw_reviewed_comparison(draw, *review)

    return cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)


def open_window(width, height):
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    if os.name == "nt":
        from ctypes import byref, windll
        from ctypes.wintypes import RECT

        work_area = RECT()
        if windll.user32.SystemParametersInfoW(0x0030, 0, byref(work_area), 0):  # SPI_GETWORKAREA
            available_width = work_area.right - work_area.left
            available_height = work_area.bottom - work_area.top
            scale = min(1, 0.94 * available_width / width, 0.88 * available_height / height)
            width, height = round(width * scale), round(height * scale)
            cv2.moveWindow(WINDOW, work_area.left + (available_width - width) // 2,
                           work_area.top + (available_height - height) // 2)
    cv2.resizeWindow(WINDOW, width, height)


def window_closed():
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def process(headless, folder, cache, total_cached, reference, detector, square):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = YoloDetector(320) if square and detector == "yolo" else DETECTORS[detector]()
    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        cap.release()
        raise RuntimeError(f"Cannot open video: {VIDEO}")
    expected = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    config = IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml")))
    tracker = BYTETracker(args=config, frame_rate=round(fps))
    width = 960
    height = 2 * round(width * cap.get(cv2.CAP_PROP_FRAME_HEIGHT) / cap.get(cv2.CAP_PROP_FRAME_WIDTH) / 2)
    input_proof = None
    if square:
        ok, original = cap.read()
        if not ok or not cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
            raise RuntimeError("Cannot read and rewind frame 0 for the crop check")
        probe = cv2.resize(original, (width, height), interpolation=cv2.INTER_AREA)
        input_proof = crop320.verify_tensor(detector, model, crop320.pixels(probe))
        torch.set_num_threads(4)
        cv2.setNumThreads(1)
    output_size = (width + PANEL_WIDTH, height)
    writer = cv2.VideoWriter(str(folder / "writing.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, output_size)
    line = CountingLine(width, height)
    line_label = counting_line_label()
    label_height, label_width = line_label.shape[:2]
    label_x = line.x - label_width // 2
    label_y = min(line.bottom + 2, height - label_height)
    counts = Counter()
    scoped_counts = Counter()
    canvas = np.empty((height, output_size[0], 3), dtype=np.uint8)
    canvas[:, width:] = counter_panel(height, counts)
    trails = defaultdict(lambda: deque(maxlen=18))
    frames = 0
    run_config = {
        "detector": detector, "model": model.model_name,
        "weights": model.weights.name, "weights_sha256": model.weights_sha256,
        "video": VIDEO.name, "video_sha256": VIDEO_HASH, "fps": fps,
        "source_size": [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))],
        "frame_size": [width, height], "model_input_size": model.input_size,
        "crop_xyxy": crop320.REGION if square else None, "network_input_check_frame_0": input_proof,
        "box_coordinates": "960x540 plane", "network_warmup": (2 if detector == "yolo" else 1) if square else 0,
        "confidence": CONFIDENCE, "source_class_ids": {CLASSES[i]: label for label, i in model.class_ids.items()},
        "device": "cpu", "processor": platform.processor(), "platform": platform.platform(),
        "python": platform.python_version(), "torch_threads": torch.get_num_threads(),
        "opencv_threads": cv2.getNumThreads(), "headless": headless, "cached_frames": total_cached,
        "packages": {name: version(name) for name in ("torch", "torchvision", "ultralytics", "opencv-python", "lap")},
        "bytetrack": vars(config),
        "counting_line": {key: getattr(line, key) for key in ("x", "top", "bottom", "margin")},
    }
    started = time.perf_counter()
    try:
        if not writer.isOpened():
            raise RuntimeError("Cannot create output video.")
        if not headless:
            open_window(*output_size)
        with (folder / "writing.csv").open("w", newline="", encoding="utf-8-sig") as event_file:
            events = csv.writer(event_file)
            events.writerow(["frame_zero_based", "time_sec", "track_id", "vehicle", "direction"])
            processing_started = time.perf_counter()
            while True:
                frame_started = time.perf_counter()
                ok, original = cap.read()
                if not ok:
                    if frames != expected:
                        raise RuntimeError(f"Video ended early at frame {frames} of {expected}.")
                    break
                frame = cv2.resize(original, (width, height), interpolation=cv2.INTER_AREA)
                if frames < total_cached:
                    row = cache.execute("SELECT boxes FROM detections WHERE frame=?", (frames,)).fetchone()
                    detections = np.frombuffer(row[0], dtype=np.float32).reshape(-1, 6).copy()
                else:
                    detections = crop320.restore(model(crop320.pixels(frame))) if square else model(frame)
                    with cache:
                        cache.execute("INSERT INTO detections VALUES (?, ?)", (frames, detections.tobytes()))
                tracks = tracker.update(Boxes(detections, (height, width)), frame)
                changed = False
                for track in tracks:
                    left, top, right, bottom, tid = map(int, track[:5])
                    cls = int(track[6])
                    name = CLASSES[cls]
                    color = COLORS[name]
                    point = ((left + right) // 2, bottom)
                    direction = line.update(tid, point)
                    if direction:
                        counts[name, direction] += 1
                        if frames <= REVIEW_LAST_FRAME:
                            scoped_counts[name, direction] += 1
                        events.writerow([frames, round(frames / fps, 3), tid, name, direction])
                        changed = True
                    trail = trails[tid]
                    if trail:
                        for a, b in zip(trail, list(trail)[1:] + [point]):
                            cv2.line(frame, a, b, color, 1)
                    trail.append(point)
                    cv2.rectangle(frame, (left, top), (right, bottom), color, 1)
                    cv2.circle(frame, point, 2, color, cv2.FILLED, cv2.LINE_AA)
                    label = f"{name} #{tid}"
                    position = (max(0, min(left, width - 125)), max(15, top - 3))
                    cv2.putText(frame, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                                0.42, (20, 20, 20), 3, cv2.LINE_AA)
                    cv2.putText(frame, label, position, cv2.FONT_HERSHEY_SIMPLEX,
                                0.42, color, 1, cv2.LINE_AA)
                for color, thickness in (((25, 25, 25), 5), ((240, 245, 255), 2)):
                    cv2.line(frame, (line.x, line.top), (line.x, line.bottom),
                             color, thickness, cv2.LINE_AA)
                frame[label_y:label_y + label_height, label_x:label_x + label_width] = line_label
                if changed:
                    canvas[:, width:] = counter_panel(height, counts)
                canvas[:, :width] = frame
                writer.write(canvas)
                frames += 1
                if frames % 60 == 0 or frames == expected:
                    print(f"Processed {frames}/{expected} video frames.", flush=True)
                if not headless and frames > total_cached:
                    cv2.imshow(WINDOW, canvas)
                    delay = max(1, round(1000 * (1 / fps - (time.perf_counter() - frame_started))))
                    key = cv2.waitKey(delay) & 0xff
                    if key in (27, ord("q"), ord("Q")) or window_closed():
                        headless = True
                        break
            processing_seconds = time.perf_counter() - processing_started
        if frames == 0:
            raise RuntimeError("Video contains no readable frames.")
        complete = frames == expected
        if complete:
            canvas[:, width:] = counter_panel(height, counts, (reference, scoped_counts))
            for _ in range(round(fps * SUMMARY_SECONDS)):
                writer.write(canvas)
        writer.release()
        (folder / "writing.mp4").replace(folder / ("tracked.mp4" if complete else "partial.mp4"))
        (folder / "writing.csv").replace(folder / ("events.csv" if complete else "partial.csv"))
        elapsed = time.perf_counter() - started
        run_config.update(complete=complete, frames=frames, processing_seconds=processing_seconds,
                          processing_fps=frames / processing_seconds, export_seconds=elapsed,
                          crossings=sum(counts.values()), crossings_in_review=sum(scoped_counts.values()),
                          review_last_frame=REVIEW_LAST_FRAME)
        (folder / "writing.json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
        (folder / "writing.json").replace(folder / "run.json")
        if complete:
            with cache:
                cache.execute("UPDATE run SET complete=1")
        print(f"{frames} frames in {elapsed:.1f} s, {frames / elapsed:.1f} FPS, {sum(counts.values())} crossings")
        print(f"Frame processing: {processing_seconds:.3f} s, {frames / processing_seconds:.2f} FPS")
        if complete:
            print(f"Ground Truth frames 0-{REVIEW_LAST_FRAME}: {sum(reference.values())} reference, "
                  f"{sum(scoped_counts.values())} demo in this run")
        print(f"Results: {folder}", flush=True)
        if complete and not headless:
            cv2.imshow(WINDOW, canvas)
            while cv2.waitKey(100) < 0 and not window_closed():
                pass
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()


def run(headless, resume=None, detector=None, square=False):
    from contextlib import closing
    if resume is None:
        detector = detector or "yolo"
        outputs = ROOT / "outputs" / detector
        if square:
            outputs = ROOT / "outputs" / "crop320-hai-tab" / detector
        outputs.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=outputs))
    else:
        folder = Path(resume).resolve()
        if not (folder / "checkpoint.sqlite").is_file():
            raise ValueError(f"No resumable checkpoint in {folder}")
    print(f"Run folder: {folder}", flush=True)
    with FileLock(str(folder / "run.lock"), timeout=0), closing(sqlite3.connect(folder / "checkpoint.sqlite")) as cache:
        with cache:
            cache.execute("CREATE TABLE IF NOT EXISTS run (signature TEXT, complete INTEGER, detector TEXT)")
            cache.execute("CREATE TABLE IF NOT EXISTS detections (frame INTEGER PRIMARY KEY, boxes BLOB NOT NULL)")
            columns = {row[1] for row in cache.execute("PRAGMA table_info(run)")}
            if "detector" not in columns:
                # Old checkpoints have the same detection format and always use YOLO.
                cache.execute("ALTER TABLE run ADD COLUMN detector TEXT NOT NULL DEFAULT 'yolo'")
            if "crop320" not in columns:
                cache.execute("ALTER TABLE run ADD COLUMN crop320 INTEGER NOT NULL DEFAULT 0")
            state = cache.execute("SELECT signature, complete, detector, crop320 FROM run").fetchone()
            if state is not None and detector is not None and detector != state[2]:
                raise ValueError(f"Checkpoint uses {state[2]}, not {detector}.")
            detector = detector or (state[2] if state else "yolo")
            if state is not None:
                if square and not state[3]:
                    raise ValueError("This checkpoint uses the full frame. Start a new --crop320 run.")
                square = bool(state[3])
            fingerprint = hashlib.sha256(detector.encode())
            if square:
                fingerprint.update((ROOT / "crop320.py").read_bytes().replace(b"\r\n", b"\n"))
            for source in ("demo.py", "detectors.py", "counting.py", "sample_data.py", "requirements.txt", REFERENCE_FILE):
                fingerprint.update((ROOT / source).read_bytes().replace(b"\r\n", b"\n"))
            if state is None:
                cache.execute("INSERT INTO run (signature, complete, detector, crop320) VALUES (?, 0, ?, ?)",
                              (fingerprint.hexdigest(), detector, square))
            elif state[1] and all((folder / name).is_file() for name in ("tracked.mp4", "events.csv")):
                print(f"Already complete. Results: {folder}")
                return
            elif state[0] not in (fingerprint.hexdigest(), LEGACY_YOLO_SIGNATURE if detector == "yolo" else None):
                raise ValueError("Demo configuration changed. Start a new run without --resume.")
        cached = cache.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
        print(f"Restoring {cached} cached frames." if cached else "Starting from frame 0.", flush=True)
        reference = Counter((row["vehicle"], row["direction"])
                            for row in load_reference_events(ROOT / REFERENCE_FILE))
        prepare_video()
        process(headless, folder, cache, cached, reference, detector, square)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--detector", choices=DETECTORS, help="Detector to use (default: yolo, or as saved in --resume)")
    parser.add_argument("--headless", action="store_true", help="Save results without opening a window")
    parser.add_argument("--resume", type=Path, metavar="RUN_FOLDER", help="Continue a previous run")
    parser.add_argument("--crop320", action="store_true", help="Use the shared VnTraffic crop before inference")
    args = parser.parse_args()
    run(args.headless, args.resume, args.detector, args.crop320)
