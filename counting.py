import csv
from dataclasses import dataclass

CLASSES = {2: "car", 3: "motorcycle", 7: "truck"}
VEHICLE_LABELS = {"car": "Ô tô con", "motorcycle": "Xe máy", "truck": "Xe tải"}
DIRECTION_LABELS = {"L-R": "Trái → phải", "R-L": "Phải → trái"}
CATEGORIES = tuple((vehicle, direction) for vehicle in CLASSES.values() for direction in DIRECTION_LABELS)
REVIEW_LAST_FRAME = 500
REFERENCE_FILE = "tham-chieu-ba-lop.csv"


@dataclass
class TrackPosition:
    point: tuple[int, int]
    side: int
    crossed_segment: bool = False


class CountingLine:
    """Confirm the crossing only after the track leaves the band on the far side."""

    def __init__(self, width, height):
        self.x = round(width * 580 / 960)
        self.top = round(height * 315 / 540)
        self.bottom = round(height * 522 / 540)
        self.margin = max(2, round(width * 4 / 960))
        self.positions = {}

    def update(self, track_id, point):
        x, y = point
        offset = x - self.x
        side = (1 if offset > 0 else -1) if abs(offset) > self.margin else 0
        state = self.positions.get(track_id)
        if state is None or state.side == 0:
            self.positions[track_id] = TrackPosition(point, side)
            return None

        px, py = state.point
        state.point = point
        if offset * state.side > 0:
            state.crossed_segment = False
        elif offset * state.side < 0 <= (px - self.x) * state.side:
            crossing_y = py + (y - py) * (self.x - px) / (x - px)
            state.crossed_segment = self.top <= crossing_y <= self.bottom

        if side and side != state.side:
            crossed_segment = state.crossed_segment
            state.side = side
            state.crossed_segment = False
            if crossed_segment:
                return "L-R" if side == 1 else "R-L"
        return None


def load_reference_events(path):
    """Load one row per independently confirmed Ground Truth crossing."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["frame"] = int(row["frame"])
        row["track_id"] = int(row["track_id"])
        row["crossing_time"] = float(row["crossing_time"])
        row["crossing_y"] = float(row["crossing_y"])
        if not 0 <= row["frame"] <= REVIEW_LAST_FRAME or (row["vehicle"], row["direction"]) not in CATEGORIES:
            raise ValueError(f"Invalid reference event: {row['review_id']}")
    return rows
