"""Save one qiyuxiyin VIO run as a Rerun recording.

Left: the published ``head_left`` video. Right: the OpenVINS head path in the
gravity-aligned world (z up, origin at initialization) with the current
head_left camera frustum and the path walked so far.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from scipy.spatial.transform import Rotation

CAMERA = "observation.images.head_left_rectified"
PATH_COLOR = np.array([150, 150, 150], dtype=np.uint8)
TRAIL_COLOR = np.array([40, 180, 80], dtype=np.uint8)
FRUSTUM = np.array([[480.0, 0, 479.5], [0, 480.0, 299.5], [0, 0, 1]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", required=True, type=Path, help="Converted episode directory")
    parser.add_argument("--vio-dir", type=Path, help="Default: ~/data/qiyuxiyin_vio/<episode name>")
    parser.add_argument("--output", type=Path, help="Default: <vio-dir>/vio_preview.rrd")
    parser.add_argument("--jpeg-quality", type=int, default=70)
    parser.add_argument("--width", type=int, default=960, help="Video width written to the recording")
    args = parser.parse_args()

    episode = args.episode.expanduser().resolve()
    vio_dir = (args.vio_dir or Path.home() / "data/qiyuxiyin_vio" / episode.name).expanduser().resolve()
    output = (args.output or vio_dir / "vio_preview.rrd").expanduser().resolve()
    trajectory = np.load(vio_dir / "run/trajectory/trajectory.npz")
    valid = trajectory["status"] == "valid"
    poses = {int(index): pose for index, pose, ok in
             zip(trajectory["frame_index"], trajectory["T_world_camera"], valid) if ok}
    times = dict(zip(trajectory["frame_index"].tolist(), trajectory["timestamp_camera"].tolist()))
    if not poses:
        raise SystemExit(f"No valid poses in {vio_dir}")
    ordered = sorted(poses)
    path = np.array([poses[index][:3, 3] for index in ordered])

    video = episode / "videos/chunk-000" / CAMERA / "episode_000000.mp4"
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"Cannot open {video}")

    output.parent.mkdir(parents=True, exist_ok=True)
    rr.init("qiyuxiyin_vio_preview", spawn=False)
    rr.save(str(output))
    rr.send_blueprint(rrb.Blueprint(rrb.Horizontal(
        rrb.Spatial2DView(origin="video", name="head_left video"),
        rrb.Spatial3DView(origin="world", name="head trajectory",
                          line_grid=rrb.archetypes.LineGrid3D(spacing=0.1)),
    )), make_active=True, make_default=True)
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log("world/full_path", rr.LineStrips3D([path], colors=PATH_COLOR, radii=0.002), static=True)
    rr.log("world/head", rr.Pinhole(image_from_camera=FRUSTUM, width=960, height=600,
                                    camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=0.08), static=True)

    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            rr.set_time_sequence("frame", index)
            if index in times:
                rr.set_time_seconds("time", float(times[index]))
            if frame.shape[1] != args.width:
                frame = cv2.resize(frame, (args.width, round(frame.shape[0] * args.width / frame.shape[1])))
            rr.log("video", rr.Image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).compress(jpeg_quality=args.jpeg_quality))
            pose = poses.get(index)
            if pose is not None:
                rr.log("world/head", rr.Transform3D(
                    translation=pose[:3, 3],
                    rotation=rr.Quaternion(xyzw=Rotation.from_matrix(pose[:3, :3]).as_quat())))
                walked = path[: np.searchsorted(ordered, index) + 1]
                if len(walked) >= 2:
                    rr.log("world/trail", rr.LineStrips3D([walked], colors=TRAIL_COLOR, radii=0.004))
            index += 1
    finally:
        capture.release()
    print(json.dumps({"output": str(output), "frames": index, "valid_poses": len(poses)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
