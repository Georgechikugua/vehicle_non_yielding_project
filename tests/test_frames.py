import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from crosswalk_data.frames import frame_metadata, prepare_frames


class ShiftedSeekCapture:
    def __init__(self, path):
        self.position = 0
        self.seek_calls = []

    def isOpened(self):
        return True

    def set(self, key, value):
        self.seek_calls.append(value)
        self.position = int(value)-1
        return True

    def grab(self):
        self.position += 1
        return True

    def read(self):
        frame = np.full((1, 1, 3), self.position % 256, dtype=np.uint8)
        self.position += 1
        return True, frame

    def release(self):
        pass


class SequentialFrameTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"clip_id": "event", "cv1_split": "train", "video_path": "source.avi",
                      "start_frame": "100", "end_frame": "200", "scene": "0", "direction": "0"}]
        self.config = {"frame_count": 2, "image_size": [224, 224], "crop_policy": "official_vr_scene_direction",
                       "decode_policy": "sequential_from_frame_zero"}

    def test_exact_indices_are_preserved_when_random_seek_would_shift_a_frame(self):
        capture = ShiftedSeekCapture("source.avi")
        def crop(frame, scene, direction):
            return np.full((224, 224, 3), frame[0, 0, 0], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/"frames.npy"
            with patch("crosswalk_data.frames.cv2.VideoCapture", return_value=capture), patch("crosswalk_data.frames.crop_frame", side_effect=crop), patch("builtins.print"):
                prepare_frames(self.rows, self.config, output)
            frames = np.load(output)
            self.assertEqual(int(frames[0, 0, 0, 0, 0]), 100)
            self.assertEqual(int(frames[0, 1, 0, 0, 0]), 200)
            self.assertEqual(capture.seek_calls, [])

    def test_legacy_cache_identity_differs_from_sequential_cache(self):
        legacy = {key: value for key, value in self.config.items() if key != "decode_policy"}
        self.assertNotEqual(frame_metadata(self.rows, legacy), frame_metadata(self.rows, self.config))


if __name__ == "__main__":
    unittest.main()
