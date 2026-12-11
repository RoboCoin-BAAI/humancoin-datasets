"""Save a converted wuxihuazhi episode's head trajectory and hand points as a Rerun recording.

3D view, supplier world frame: the head path from ``observation.head_pose``
(``T_W_I``), the current head axes, the rectified left camera frustum
(``T_W_I @ T_I_C @ R1^T``) and both hands. Hand points are stored in the
rectified left camera, so in 3D they are placed through that camera pose.

2D views: the rectified left and right videos with the hand skeleton
projected through ``P1`` and ``P2``. Points on the left view checks the hand
transform; the same joints landing on the same rows in the right view checks
the rectification.

Example:
  python scripts/wuxihuazhi/preview_rrd.py \\
    --episode "$HOME/data/wuxihuazhi_humancoin/probe/143424_episode_000001"
  rerun "$HOME/data/wuxihuazhi_humancoin/probe/143424_episode_000001/preview.rrd"
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import rerun as rr
import rerun.blueprint as rrb
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "third_party/Multi-Frequency-LeRobot"))
from format_convert.wuxihuazhi.convert_wuxihuazhi import (  # noqa: E402
    CAMERAS, HAND_POINTS, imu_from_opencv_camera)

DATA = "data/chunk-000/episode_000000"
POSE_NAMES = ["x", "y", "z", "qx", "qy", "qz", "qw"]
HAND_COLORS = {"left": np.array([255, 140, 0], np.uint8), "right": np.array([0, 160, 255], np.uint8)}
HEAD_COLOR = np.array([40, 180, 80], np.uint8)
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
         (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def read_values(path, names=None):
    table = pq.read_table(path)
    names = names or [name for name in table.column_names if name not in ("timestamp", "episode_index")]
    return table["timestamp"].to_numpy(), np.column_stack([table[name].to_numpy() for name in names])


def rigid(rotation, translation):
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation, translation
    return matrix


def project(points, projection, scale):
    homogeneous = np.c_[points, np.ones(len(points))] @ projection.T
    return homogeneous[:, :2] / homogeneous[:, 2:3] * scale


def skeleton(points):
    return [points[[a, b]] for a, b in BONES]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episode", required=True, type=Path, help="converted episode directory")
    parser.add_argument("--output", type=Path, help="default: <episode>/preview.rrd")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--image-scale", type=float, default=0.5)
    parser.add_argument("--jpeg-quality", type=int, default=70)
    args = parser.parse_args()
    if args.stride < 1 or not 0 < args.image_scale <= 1:
        parser.error("stride must be >= 1 and image-scale in (0, 1]")
    episode = args.episode.expanduser().resolve()
    output = (args.output or episode / "preview.rrd").expanduser().resolve()

    rectify = json.loads((episode / "calibrations/rectify_params.yaml").read_text(encoding="utf-8"))
    cameras = json.loads((episode / "calibrations/cameras.json").read_text(encoding="utf-8"))["cameras"]
    r1 = np.asarray(rectify["R1"])
    projections = {"left": np.asarray(rectify["P1"]), "right": np.asarray(rectify["P2"])}
    width, height = rectify["resolution"]
    imu_rotation, imu_translation = imu_from_opencv_camera(cameras["left"])
    imu_from_rectified = rigid(imu_rotation, imu_translation) @ rigid(r1.T, np.zeros(3))

    timestamps, head = read_values(episode / DATA / "observation.head_pose.parquet", POSE_NAMES)
    hands = {side: read_values(episode / DATA / (key + ".parquet"))[1].reshape(len(timestamps), 21, 3)
             for side, key in HAND_POINTS.items()}
    count = len(timestamps)
    frames = list(range(0, count, args.stride))
    world_from_imu = [rigid(Rotation.from_quat(pose[3:]).as_matrix(), pose[:3]) for pose in head]

    output.parent.mkdir(parents=True, exist_ok=True)
    rr.init("wuxihuazhi_preview", spawn=False)
    rr.save(str(output))
    rr.log("world/head_path", rr.LineStrips3D([head[:, :3]], colors=HEAD_COLOR, radii=0.003), static=True)
    focal = float(projections["left"][0, 0]) * args.image_scale
    rr.log("world/head/camera/image", rr.Pinhole(
        focal_length=focal, width=int(width * args.image_scale), height=int(height * args.image_scale),
        camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=0.15), static=True)
    rr.log("world/head/axes", rr.Arrows3D(
        vectors=np.eye(3) * 0.1, colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]]), static=True)
    rr.send_blueprint(rrb.Blueprint(rrb.Horizontal(
        rrb.Spatial3DView(name="world: head path + hands", origin="world"),
        rrb.Vertical(rrb.Spatial2DView(name="left rectified + P1", origin="video/left"),
                     rrb.Spatial2DView(name="right rectified + P2", origin="video/right")),
        column_shares=[3, 2])), make_active=True, make_default=True)

    videos = {eye: cv2.VideoCapture(str(episode / f"videos/chunk-000/{key}/episode_000000.mp4"))
              for eye, key in CAMERAS.items()}
    wanted = set(frames)
    try:
        for index in range(count):
            images = {}
            for eye, video in videos.items():
                ok, image = video.read()
                if not ok:
                    raise SystemExit(f"Cannot read {eye} video frame {index}")
                images[eye] = image
            if index not in wanted:
                continue
            rr.set_time_sequence("frame", index)
            rr.set_time_seconds("time", float(timestamps[index]))
            world_from_head = world_from_imu[index]
            rr.log("world/head", rr.Transform3D(translation=world_from_head[:3, 3], mat3x3=world_from_head[:3, :3]))
            rr.log("world/head/camera", rr.Transform3D(
                translation=imu_from_rectified[:3, 3], mat3x3=imu_from_rectified[:3, :3]))
            for eye, image in images.items():
                small = cv2.resize(image, None, fx=args.image_scale, fy=args.image_scale,
                                   interpolation=cv2.INTER_AREA)
                rr.log(f"video/{eye}", rr.Image(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).compress(
                    jpeg_quality=args.jpeg_quality))
            for side, points in hands.items():
                joints = points[index].astype(np.float64)
                if not np.any(joints):
                    for path in (f"world/head/camera/{side}_hand", f"video/left/{side}_hand", f"video/right/{side}_hand"):
                        rr.log(path, rr.Clear(recursive=True))
                    continue
                color = HAND_COLORS[side]
                rr.log(f"world/head/camera/{side}_hand/joints", rr.Points3D(joints, colors=color, radii=0.006))
                rr.log(f"world/head/camera/{side}_hand/bones",
                       rr.LineStrips3D(skeleton(joints), colors=color, radii=0.002))
                for eye, projection in projections.items():
                    pixels = project(joints, projection, args.image_scale)
                    rr.log(f"video/{eye}/{side}_hand/joints", rr.Points2D(pixels, colors=color, radii=3))
                    rr.log(f"video/{eye}/{side}_hand/bones",
                           rr.LineStrips2D(skeleton(pixels), colors=color, radii=1.5))
    finally:
        for video in videos.values():
            video.release()
    print(f"wrote {output} frames={len(frames)}/{count} stride={args.stride}")


if __name__ == "__main__":
    main()
