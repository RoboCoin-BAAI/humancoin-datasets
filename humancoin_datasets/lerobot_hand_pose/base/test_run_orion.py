"""CPU regression tests for stereo hand estimation."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .run_orion import complete, publish, thread_plan, track


class Video:
    def __init__(self, count):
        self.frames = iter(range(count))
        self.closed = False

    def isOpened(self):
        return True

    def read(self):
        index = next(self.frames, None)
        return (False, None) if index is None else (True, np.full((2, 3, 3), index))

    def release(self):
        self.closed = True


class StereoTest(unittest.TestCase):
    def test_thread_plan(self):
        self.assertEqual(thread_plan(45, 4), (4, 2))
        self.assertEqual(thread_plan(24, 8), (1, 1))

    def setUp(self):
        self.manifest = dict(
            videos={s: dict(path=s) for s in ("left", "right")},
            intrinsics={s: dict(fx=f, fy=f, cx=1, cy=1)
                        for s, f in [("left", 10), ("right", 11)]},
            extrinsics=dict(baseline_m=0.15))

    def track_clip(self, left, right, K_left, K_right, baseline, fps):
        self.assertEqual((K_left[0, 0], K_right[0, 0], baseline, fps), (10, 11, 0.15, 30))
        np.testing.assert_array_equal(left, right)
        ids = np.asarray(left)[:, 0, 0, 0]
        xyz = np.broadcast_to(ids[:, None, None, None], (len(ids), 2, 21, 3))
        return SimpleNamespace(joints_3d=xyz, valid=np.stack((ids != 2, ids >= 0), axis=1))

    def test_overlapping_windows_and_export(self):
        with patch("cv2.VideoCapture", side_effect=[Video(9), Video(9)]):
            points = track(self, self.manifest, 9, 30, 4, 2)
        np.testing.assert_array_equal(points[:, 1, 0, 0], np.arange(9))
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            episode = session / "data/chunk-000/episode_000000"
            episode.mkdir(parents=True)
            (session / "meta").mkdir()
            info = session / "meta/info.json"
            info.write_text(json.dumps({"features": {"cam": {"fps": 30}}}))
            old = episode / "observation.hand_left_points.parquet"
            old.write_bytes(b"preserve")
            times = pa.table({"timestamp": np.arange(9) / 30, "episode_index": [0] * 9})
            with self.assertRaises(FileExistsError):
                publish(session, episode, "cam", times, points, overwrite=False)
            self.assertEqual(old.read_bytes(), b"preserve")
            publish(session, episode, "cam", times, points)
            table = pq.read_table(episode / "observation.hand_left_points.parquet")
            self.assertEqual(table.shape, (9, 65))
            self.assertTrue(table["timestamp"].equals(times["timestamp"]))
            self.assertTrue(all(col[2].as_py() is None for col in table.columns[2:]))
            features = json.loads(info.read_text())["features"]
            self.assertTrue(complete(episode, features, "cam", times))
            self.assertFalse(complete(episode, features, "cam", times.slice(1)))
            old.write_bytes(b"truncated")
            self.assertFalse(complete(episode, features, "cam", times))

    def test_video_length_mismatch(self):
        for length in (8, 10):
            caps = [Video(9), Video(length)]
            with patch("cv2.VideoCapture", side_effect=caps), self.assertRaises(ValueError):
                track(self, self.manifest, 9, 30, 4, 2)
            self.assertTrue(all(cap.closed for cap in caps))
