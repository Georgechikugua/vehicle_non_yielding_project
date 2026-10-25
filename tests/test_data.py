import io
import json
from pathlib import Path
import pickle
import tempfile
import unittest

from crosswalk_data.annotations import annotation_events
from crosswalk_data.labels import DataOnlyUnpickler, official_index, parse_clip_id, read_benchmark
from crosswalk_data.locations import read_locations


class ClipTests(unittest.TestCase):
    def test_class_zero_is_violation(self):
        clip = parse_clip_id("V019I00021S0D1R0A0")
        self.assertEqual((clip.video_id, clip.track_id, clip.scene), ("video_019", 21, 0))
        self.assertEqual((clip.label, clip.label_name, clip.is_violation), (0, "violation", 1))

    def test_scene_is_part_of_event_identity(self):
        first = parse_clip_id("V019I00021S0D1R0A0")
        second = parse_clip_id("V019I00021S1D1R0A1")
        self.assertEqual(first.track_id, second.track_id)
        self.assertNotEqual(first.clip_id, second.clip_id)
        self.assertEqual(second.is_violation, 0)

    def test_invalid_identifier_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_clip_id("V019I00021S2D1R0A0")

    def test_pickle_object_globals_are_rejected(self):
        payload = pickle.dumps(Path("not_plain_data"))
        with self.assertRaises(pickle.UnpicklingError):
            DataOnlyUnpickler(io.BytesIO(payload)).load()

    def test_label_disagreement_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.pkl"
            path.write_bytes(pickle.dumps((["V019I00021S0D1R0A0"], [1])))
            with self.assertRaises(ValueError):
                read_benchmark(path)

    def test_official_partition_rules_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = "V001I00001S0D0R0A0", "V002I00002S1D1R0A1"
            for protocol in ("cv1", "cs1"):
                folder = root / "label" / protocol
                folder.mkdir(parents=True)
                (folder / "train_labels.pkl").write_bytes(pickle.dumps(([first], [0])))
                (folder / "test_labels.pkl").write_bytes(pickle.dumps(([second], [1])))
            self.assertEqual(len(official_index(root)), 2)
            path = root / "label/cv1/test_labels.pkl"
            path.write_bytes(pickle.dumps(([first], [0])))
            with self.assertRaises(ValueError):
                official_index(root)


class AnnotationTests(unittest.TestCase):
    @staticmethod
    def write_frame(folder, frame, groups):
        shapes = [{"label": str(label), "group_id": group, "points": [[1, 2], [10, 20]]}
                  for group, label in groups]
        payload = {"imagePath": f"{frame:08d}.jpg", "imageWidth": 1200,
                   "imageHeight": 1100, "shapes": shapes}
        (folder / f"{frame:08d}.json").write_text(json.dumps(payload), encoding="utf-8")

    def test_all_shapes_and_group_zero_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); folder = root / "video_001"; folder.mkdir()
            self.write_frame(folder, 20, [(0, 0), (1, 1)])
            self.write_frame(folder, 10, [(0, 0), (1, 1)])
            events, issues = annotation_events(root)
            self.assertEqual(issues, [])
            self.assertEqual(len(events), 2)
            self.assertEqual((events[0]["group_id"], events[0]["start_frame"], events[0]["end_frame"]), (0, 10, 20))

    def test_incomplete_event_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); folder = root / "video_001"; folder.mkdir()
            self.write_frame(folder, 10, [(0, 0)])
            events, issues = annotation_events(root)
            self.assertEqual(events, [])
            self.assertEqual(issues[0]["reason"], "expected two distinct endpoints")

    def test_conflicting_labels_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); folder = root / "video_001"; folder.mkdir()
            self.write_frame(folder, 10, [(0, 0)])
            self.write_frame(folder, 20, [(0, 1)])
            events, issues = annotation_events(root)
            self.assertEqual(events, [])
            self.assertEqual(issues[0]["reason"], "conflicting endpoint labels")


class LocationTests(unittest.TestCase):
    def test_placeholder_class_is_not_returned_as_a_label(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.txt"
            path.write_text("21\n2\n1 10 0 1 2 10 20\n2 42 0 2 3 11 21\n")
            record = read_locations(path)[21]
            self.assertEqual((record["start_frame"], record["end_frame"]), (9, 41))
            self.assertNotIn("label", record)

    def test_duplicate_tracks_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.txt"
            block = "21\n2\n1 10 0 1 2 10 20\n2 42 0 2 3 11 21\n"
            path.write_text(block + block)
            with self.assertRaises(ValueError):
                read_locations(path)


if __name__ == "__main__":
    unittest.main()
