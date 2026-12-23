"""Project converted Shutu hand points onto the published video and save a Rerun file.

The points are already in each frame's undistorted camera. They are projected
with the pinhole in ``calibrations/cameras.json``. Left joints are red and
right joints are blue.
"""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pyarrow.parquet as pq
import rerun as rr

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from format_convert.field_naming import HAND_LANDMARK_NAMES
from format_convert.shutu.convert_shutu import (
    CAMERA,
    HAND_POINTS,
)

CHAINS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12),
          (0, 13, 14, 15, 16), (0, 17, 18, 19, 20))
LEFT_COLOR = np.array([220, 50, 50], dtype=np.uint8)
RIGHT_COLOR = np.array([40, 130, 255], dtype=np.uint8)


def column(table, name):
    return table[name].to_numpy()


def points_from(table):
    values = np.stack([column(table, f"{joint}_{axis}")
                       for joint in HAND_LANDMARK_NAMES for axis in ("x", "y", "z")], axis=1)
    return values.reshape(len(table), 21, 3)


def project(points, matrix):
    depth = points[:, 2]
    pixels = (matrix @ points.T).T
    pixels = pixels[:, :2] / pixels[:, 2:3]
    return pixels, depth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jpeg-quality", type=int, default=70)
    parser.add_argument("--sample-dir", type=Path)
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    episode = dataset / "data/chunk-000/episode_000000"
    video = dataset / "videos/chunk-000" / CAMERA / "episode_000000.mp4"
    camera = json.loads((dataset / "calibrations/cameras.json").read_text(encoding="utf-8"))["cameras"]["left"]
    matrix = np.array([[camera["fx"], 0, camera["cx"]],
                       [0, camera["fy"], camera["cy"]],
                       [0, 0, 1]], dtype=np.float64)
    width, height = int(camera["width"]), int(camera["height"])
    hands = {side: points_from(pq.read_table(episode / f"{HAND_POINTS[side]}.parquet"))
             for side in ("left", "right")}
    timestamps = column(pq.read_table(episode / f"{CAMERA}.parquet"), "timestamp")
    count = len(timestamps)
    if any(len(value) != count for value in hands.values()):
        raise ValueError("Hand and video tables do not have the same length")

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Cannot open {video}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rr.init("shutu_hand_overlay", spawn=False)
    rr.save(args.output)
    rr.log("world", rr.ViewCoordinates.RDF, static=True)
    inside = 0
    total = 0
    sample_indexes = set()
    if args.sample_dir is not None:
        args.sample_dir.mkdir(parents=True, exist_ok=True)
        sample_indexes = {0, count // 3, 2 * count // 3, count - 1}
    for index in range(count):
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Video ended at frame {index}, tables have {count}")
        if frame.shape[1] != width or frame.shape[0] != height:
            raise ValueError(f"Video frame {index} is {frame.shape[1]}x{frame.shape[0]}, calibration is {width}x{height}")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rr.set_time_sequence("frame", index)
        rr.set_time_seconds("time", float(timestamps[index]))
        rr.log("world/camera", rr.Pinhole(
            image_from_camera=matrix, width=width, height=height,
            camera_xyz=rr.ViewCoordinates.RDF), static=index == 0)
        rr.log("world/camera", rr.Image(rgb).compress(jpeg_quality=args.jpeg_quality))
        for side, base in (("left", LEFT_COLOR), ("right", RIGHT_COLOR)):
            pixels, depth = project(hands[side][index], matrix)
            visible = depth > 1e-4
            colors = np.repeat(base.reshape(1, 3), 21, axis=0)
            strips = [pixels[list(chain)] for chain in CHAINS if visible[list(chain)].all()]
            if visible.any():
                rr.log(f"world/camera/{side}", rr.Points2D(
                    pixels[visible], colors=colors[visible], radii=4))
            if strips:
                rr.log(f"world/camera/{side}/bones", rr.LineStrips2D(strips, colors=colors[0], radii=2))
            in_frame = visible & (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
            inside += int(in_frame.sum())
            total += 21
            if index in sample_indexes:
                draw = frame
                color = tuple(int(value) for value in colors[0][::-1])
                for strip in strips:
                    curve = np.round(strip).astype(np.int32)
                    cv2.polylines(draw, [curve], False, color, 2, cv2.LINE_AA)
                for pixel in pixels[visible]:
                    cv2.circle(draw, tuple(np.round(pixel).astype(int)), 4, color, -1, cv2.LINE_AA)
        if index in sample_indexes:
            cv2.imwrite(str(args.sample_dir / f"frame_{index:06d}.jpg"), frame)
    leftover = capture.read()[0]
    capture.release()
    if leftover:
        raise ValueError("Video has more frames than the hand tables")
    print(json.dumps({
        "output": str(args.output),
        "frames": count,
        "joints_inside_image": inside,
        "joints": total,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
