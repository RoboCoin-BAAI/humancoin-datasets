"""Save Maiqing relative head pose as a Rerun recording.

Reads ``observation.relative_head_pose`` from a converted clip. The path is in
``original_left_camera_at_frame_0`` (frame 0 is the origin). Optionally overlays
the left rectified video.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import rerun as rr
import rerun.blueprint as rrb

POSE_NAMES = ["x", "y", "z", "qx", "qy", "qz", "qw"]
HEAD_COLOR = np.array([40, 180, 80], dtype=np.uint8)
CAMERA = "observation.images.head_left_rectified"


def pose_from(path):
    table = pq.read_table(path)
    return np.column_stack([table[name].to_numpy() for name in POSE_NAMES]).astype(np.float64)


def timestamps_from(path):
    table = pq.read_table(path)
    return table["timestamp"].to_numpy().astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--with-video", action="store_true")
    parser.add_argument("--jpeg-quality", type=int, default=70)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("stride must be >= 1")

    clip = args.clip.expanduser().resolve()
    pose_path = clip / "data/chunk-000/episode_000000/observation.relative_head_pose.parquet"
    if not pose_path.is_file():
        raise SystemExit(f"Missing head pose: {pose_path}")
    poses = pose_from(pose_path)
    timestamps = timestamps_from(pose_path)
    count = len(poses)
    if count < 2:
        raise SystemExit("Need at least two head-pose frames")

    indices = list(range(0, count, args.stride))
    if args.max_frames > 0:
        indices = indices[: args.max_frames]
    path = poses[indices, :3]
    valid = np.isfinite(path).all(axis=1)
    path = path[valid]

    video = None
    video_path = clip / f"videos/chunk-000/{CAMERA}/episode_000000.mp4"
    if args.with_video:
        video = cv2.VideoCapture(str(video_path))
        if not video.isOpened():
            raise SystemExit(f"Cannot open video: {video_path}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    rr.init("maiqing_head_preview", spawn=False)
    rr.save(str(args.output))
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log(
        "world/head_path",
        rr.LineStrips3D([path], colors=HEAD_COLOR, radii=0.004),
        static=True,
    )
    rr.log(
        "world/origin",
        rr.Transform3D(translation=[0, 0, 0], rotation=rr.Quaternion(xyzw=[0, 0, 0, 1])),
        static=True,
    )

    views = [rrb.Spatial3DView(name="head_trajectory", origin="world")]
    if args.with_video:
        views.append(rrb.Spatial2DView(name="left", origin="video/left"))
    rr.send_blueprint(rrb.Blueprint(rrb.Horizontal(*views)), make_active=True, make_default=True)

    wanted = set(indices)
    try:
        for index in range(count):
            frame = None
            if video is not None:
                ok, frame = video.read()
                if not ok:
                    raise SystemExit(f"Cannot read video frame {index}")
            if index not in wanted:
                continue
            rr.set_time_sequence("frame", index)
            rr.set_time_seconds("time", float(timestamps[index]))
            pose = poses[index]
            rr.log(
                "world/head",
                rr.Transform3D(
                    translation=pose[:3],
                    rotation=rr.Quaternion(xyzw=pose[3:]),
                ),
            )
            rr.log(
                "world/head/tip",
                rr.Points3D([pose[:3]], colors=HEAD_COLOR, radii=0.012),
            )
            if frame is not None:
                rr.log(
                    "video/left",
                    rr.Image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).compress(
                        jpeg_quality=args.jpeg_quality),
                )
    finally:
        if video is not None:
            video.release()

    print(f"wrote {args.output} frames={len(indices)}/{count} stride={args.stride}")


if __name__ == "__main__":
    main()
