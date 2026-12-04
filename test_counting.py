import unittest
from collections import Counter
from pathlib import Path

from counting import CountingLine, REFERENCE_FILE, load_reference_events


class CountingLineTests(unittest.TestCase):
    def assert_crossings(self, offsets, expected):
        line = CountingLine(960, 540)
        results = [line.update(42, (line.x + dx, dy)) for dx, dy in offsets]
        self.assertEqual([result for result in results if result is not None], expected)

    def test_stop_on_line_and_continue_once(self):
        self.assert_crossings(
            [(dx, 400) for dx in (-10, -3, 0, 0, 0, 3, 8, 14)], ["L-R"]
        )

    def test_brush_line_and_return_to_same_side(self):
        self.assert_crossings([(dx, 400) for dx in (12, 3, 0, -2, 0, 5, 13)], [])

    def test_above_end_of_segment_then_turn_inside_band(self):
        self.assert_crossings([(-8, 303), (-2, 303), (2, 303), (2, 326), (8, 328)], [])

    def test_passage_on_segment_then_move_past_endpoint(self):
        self.assert_crossings([(10, 321), (2, 317), (-2, 317), (-3, 307), (-10, 301)], ["R-L"])

    def test_start_in_band(self):
        self.assert_crossings([(dx, 400) for dx in (0, 0, 3, 10)], [])

    def test_distinct_crossings_of_same_track(self):
        self.assert_crossings([(dx, 400) for dx in (-9, 10, 11, 0, -9)], ["L-R", "R-L"])

    def test_tracks_have_independent_state(self):
        line = CountingLine(960, 540)
        self.assertIsNone(line.update(1, (line.x - 9, 400)))
        self.assertIsNone(line.update(2, (line.x + 9, 400)))
        self.assertEqual(line.update(1, (line.x + 9, 400)), "L-R")
        self.assertEqual(line.update(2, (line.x - 9, 400)), "R-L")


class ReferenceEventTests(unittest.TestCase):
    def test_three_class_reference(self):
        path = Path(__file__).resolve().with_name(REFERENCE_FILE)
        events = load_reference_events(path)
        self.assertEqual(len(events), 21)
        self.assertEqual(len({(row["track_id"], row["frame"]) for row in events}), 21)
        counts = Counter((row["vehicle"], row["direction"]) for row in events)
        self.assertEqual(
            tuple(counts[vehicle, direction]
                  for vehicle in ("car", "motorcycle", "truck") for direction in ("L-R", "R-L")),
            (0, 7, 9, 2, 1, 2),
        )
        self.assertEqual([row["review_id"] for row in events if row["vehicle"] == "truck"],
                         ["L06", "L12", "L22"])


if __name__ == "__main__":
    unittest.main()
