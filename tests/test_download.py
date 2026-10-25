import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.fetch_sample_data import download_ranged


class RangeResponse(io.BytesIO):
    def __init__(self, data, start, end, size, status=206):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Range": f"bytes {start}-{end}/{size}"}


class RangeDownloadTests(unittest.TestCase):
    def test_existing_prefix_and_interrupted_response_resume_to_verified_file(self):
        data = b"a complete test video payload"
        calls = []
        def respond(request, timeout):
            start, end = map(int, request.get_header("Range")[6:].split("-"))
            calls.append(start)
            body = data[start:end+1]
            if len(calls) == 1:
                body = body[:2]
            return RangeResponse(body, start, end, len(data))
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/"video.avi"
            target.with_name("video.avi.part").write_bytes(data[:5])
            with patch("scripts.fetch_sample_data.urlopen", side_effect=respond), patch("builtins.print"):
                download_ranged("https://example.test/video", target, 100, len(data), hashlib.md5(data).hexdigest(), 8)
            self.assertEqual(target.read_bytes(), data)
            self.assertEqual(calls[:2], [5, 7])
            self.assertFalse(target.with_name("video.avi.part").exists())

    def test_corrupted_body_is_never_promoted_to_verified_video(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/"video.avi"
            with patch("scripts.fetch_sample_data.urlopen", return_value=RangeResponse(b"bad", 0, 2, 3)), patch("builtins.print"):
                with self.assertRaises(ValueError):
                    download_ranged("https://example.test/video", target, 10, 3, hashlib.md5(b"yes").hexdigest(), 8)
            self.assertFalse(target.exists())

    def test_server_ignoring_range_is_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/"video.avi"
            with patch("scripts.fetch_sample_data.urlopen", return_value=RangeResponse(b"body", 0, 3, 4, status=200)):
                with self.assertRaises(ValueError):
                    download_ranged("https://example.test/video", target, 10, 4, hashlib.md5(b"body").hexdigest(), 8)
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
