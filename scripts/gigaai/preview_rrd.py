"""Save one GigaAI episode as a Rerun recording.

The rectified views show the stored hand points and the supplier-world head
path. Each frame transforms that path by the current left-camera pose and ``R1``,
then draws the part in front of the camera on both videos. The right view uses
the stereo baseline. The same pose and ``R1`` lift both hands into that world.
The 3D panel uses the first left camera, then turns that frame upright: image-right
stays horizontal, and up points back along the camera axis so the head path sits
above the hands. ``--trajectory-only`` uses the same display frame.
"""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pyarrow.parquet as pq
import rerun as rr
import rerun.blueprint as rrb

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "third_party/Multi-Frequency-LeRobot"))
from format_convert.field_naming import HAND_LANDMARK_NAMES
from format_convert.gigaai.convert_gigaai import CAM_LEFT_POSE, POSE_NAMES, matrix_to_pose, pose_to_matrix
from format_convert.field_naming import MOTION_FEATURES

CHAINS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12),
          (0, 13, 14, 15, 16), (0, 17, 18, 19, 20))
LEFT_COLOR = np.array([220, 50, 50], dtype=np.uint8)
RIGHT_COLOR = np.array([40, 130, 255], dtype=np.uint8)
HEAD_COLOR = np.array([40, 180, 80], dtype=np.uint8)


def column(table, name):
    return table[name].to_numpy()


def pose_from(path):
    table = pq.read_table(path)
    return np.column_stack([column(table, name) for name in POSE_NAMES]).astype(np.float64)


def points_from(path):
    table = pq.read_table(path)
    values = np.stack([column(table, f"{joint}_{axis}")
                       for joint in HAND_LANDMARK_NAMES for axis in ("x", "y", "z")], axis=1)
    return values.reshape(len(table), 21, 3).astype(np.float64)


def pinhole(camera):
    return np.array([[camera["fx"], 0, camera["cx"]],
                     [0, camera["fy"], camera["cy"]],
                     [0, 0, 1]], dtype=np.float64)


def project(points, matrix, shift):
    shifted = points.copy()
    shifted[:, 0] -= shift
    depth = shifted[:, 2]
    pixels = (matrix @ shifted.T).T
    pixels = pixels[:, :2] / np.maximum(pixels[:, 2:3], 1e-9)
    return pixels, depth


def present(pose):
    return not np.allclose(pose, 0)


def display_from_camera(camera_pose):
    """Supplier world in an upright frame built from one left-camera pose.

    The camera looks down at the table, so image-up is across the tabletop.
    Room-up is opposite that look direction. X stays image-right, Y becomes
    image-up, and Z points from the hands back toward the head.
    """
    camera = np.linalg.inv(pose_to_matrix(camera_pose))
    upright = np.diag([1.0, -1.0, -1.0, 1.0])
    return upright @ camera


def apply_pose(transform, pose):
    if not present(pose):
        return pose
    return matrix_to_pose(transform @ pose_to_matrix(pose))


def apply_points(transform, points):
    homogeneous = np.concatenate([np.asarray(points, dtype=np.float64), np.ones((len(points), 1))], axis=1)
    return (transform @ homogeneous.T).T[:, :3]


def log_pose(path, pose):
    rr.log(path, rr.Transform3D(
        translation=pose[:3],
        rotation=rr.Quaternion(xyzw=pose[3:]),
    ))


def trajectory_strips(pixels, depth, min_depth=0.05, max_step=400.0):
    """Break the projected path where it passes behind the camera or near the lens."""
    strips = []
    current = []
    usable = (depth > min_depth) & np.isfinite(pixels).all(axis=1)
    for index in range(len(pixels) - 1):
        connected = usable[index] and usable[index + 1] and np.linalg.norm(pixels[index] - pixels[index + 1]) <= max_step
        if not connected:
            if len(current) >= 2:
                strips.append(np.asarray(current))
            current = []
            continue
        if not current:
            current.append(pixels[index])
        current.append(pixels[index + 1])
    if len(current) >= 2:
        strips.append(np.asarray(current))
    return strips


def head_pixels(head, camera_pose, rotation, image_matrix, shift):
    """Project the world head path into one rectified camera."""
    local = (np.linalg.inv(pose_to_matrix(camera_pose)) @ np.concatenate(
        [head[:, :3], np.ones((len(head), 1))], axis=1).T).T[:, :3]
    local = (rotation @ local.T).T
    return project(local, image_matrix, shift)


def points_in_world(points, camera_pose, rotation):
    """Lift rectified-left-camera points into the supplier world.

    Stored hands use ``X_rectified = R1 @ X_cam0``. ``camera_pose`` is
    ``world -> cam0``.
    """
    camera = (np.asarray(rotation, dtype=np.float64).T @ np.asarray(points, dtype=np.float64).T).T
    homogeneous = np.concatenate([camera, np.ones((len(camera), 1))], axis=1)
    return (pose_to_matrix(camera_pose) @ homogeneous.T).T[:, :3]


def draw_trajectory(image, pixels, depth):
    """Paint the projected path into the video so it stays visible with the frame."""
    for strip in trajectory_strips(pixels, depth):
        pts = np.round(strip).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(image, [pts], False, (40, 180, 80), 6, cv2.LINE_AA)
    return image


def log_world_hand(path, camera_points, world_points, color):
    visible = ~np.all(np.isclose(camera_points, 0), axis=1) & (camera_points[:, 2] > 1e-4)
    if not visible.any():
        rr.log(path, rr.Clear(recursive=True))
        return
    rr.log(path, rr.Points3D(world_points[visible], colors=color, radii=0.008))
    strips = [world_points[list(chain)] for chain in CHAINS if visible[list(chain)].all()]
    if strips:
        rr.log(path + "/bones", rr.LineStrips3D(strips, colors=color, radii=0.003))


def log_hand(camera, hand, points, color, image_matrix, shift):
    """Draw joints on the video. Points live under the same entity as the image."""
    visible = ~np.all(np.isclose(points, 0), axis=1) & (points[:, 2] > 1e-4)
    pixels, depth = project(points, image_matrix, shift)
    shown = visible & (depth > 1e-4)
    path = f"{camera}/{hand}"
    if shown.any():
        rr.log(path, rr.Points2D(pixels[shown], colors=color, radii=4))
    strips = [pixels[list(chain)] for chain in CHAINS if shown[list(chain)].all()]
    if strips:
        rr.log(path + "/bones", rr.LineStrips2D(strips, colors=color, radii=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jpeg-quality", type=int, default=60)
    parser.add_argument("--trajectory-only", action="store_true",
                        help="Write the supplier-world head path without video frames")
    args = parser.parse_args()
    dataset = args.dataset.expanduser().resolve()
    episode = dataset / "data/chunk-000/episode_000000"
    manifest = json.loads((dataset / "calibrations/dataset_manifest.json").read_text(encoding="utf-8"))
    rectify = json.loads((dataset / "calibrations/rectify_params.yaml").read_text(encoding="utf-8"))
    rotation = np.asarray(rectify["R1"], dtype=np.float64)
    matrices = {side: pinhole(manifest["intrinsics"][side]) for side in ("left", "right")}
    baseline = float(manifest["extrinsics"]["baseline_m"])
    size = {side: (int(manifest["videos"][side]["width"]), int(manifest["videos"][side]["height"]))
            for side in ("left", "right")}
    hands = None if args.trajectory_only else {
        side: points_from(episode / f"observation.raw_hand_{side}_points.parquet") for side in ("left", "right")}
    head = pose_from(episode / f"{MOTION_FEATURES['head_pose']}.parquet")
    camera_pose = pose_from(episode / f"{CAM_LEFT_POSE}.parquet")
    timestamps = column(pq.read_table(episode / "observation.images.head_left_rectified.parquet"), "timestamp")
    count = len(timestamps)
    compared = (head, camera_pose) if hands is None else (*hands.values(), head, camera_pose)
    if any(len(value) != count for value in compared):
        raise ValueError("Pose, hand, and video tables do not have the same length")
    captures = {}
    if hands is not None:
        for side, key in (("left", "observation.images.head_left_rectified"),
                          ("right", "observation.images.head_right_rectified")):
            video = dataset / "videos/chunk-000" / key / "episode_000000.mp4"
            capture = cv2.VideoCapture(str(video))
            if not capture.isOpened():
                raise ValueError(f"Cannot open {video}")
            captures[side] = capture
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rr.init("gigaai_preview", spawn=False)
    rr.save(args.output)
    reference = next(pose for pose in camera_pose if present(pose))
    to_display = display_from_camera(reference)
    shown_head = np.vstack([apply_pose(to_display, pose) for pose in head])
    shown_camera = np.vstack([apply_pose(to_display, pose) for pose in camera_pose])
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    for side in ("left", "right"):
        width, height = size[side]
        rr.log(f"world/cam_{side}", rr.Pinhole(
            image_from_camera=matrices[side], width=width, height=height,
            camera_xyz=rr.ViewCoordinates.RDF), static=True)
    if hands is None:
        views = [rrb.Spatial3DView(
            origin="world", name="head trajectory",
            line_grid=rrb.archetypes.LineGrid3D(spacing=0.05))]
    else:
        views = [
            rrb.Spatial2DView(origin="world/cam_left", name="left video"),
            rrb.Spatial2DView(origin="world/cam_right", name="right video"),
            rrb.Spatial3DView(
                origin="world", name="head and hands",
                line_grid=rrb.archetypes.LineGrid3D(spacing=0.05)),
        ]
    rr.send_blueprint(rrb.Blueprint(rrb.Horizontal(*views)), make_active=True, make_default=True)
    for path, poses, color, radius in (
            ("world/head_trajectory", shown_head, [40, 180, 80], 0.001),
            ("world/cam_left_trajectory", shown_camera, [240, 180, 40], 0.0008)):
        valid = poses[~np.all(np.isclose(poses, 0), axis=1)]
        if len(valid):
            rr.log(path, rr.LineStrips3D([valid[:, :3]], colors=color, radii=radius), static=True)
    for index in range(count):
        frames = {}
        for side, capture in captures.items():
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"{side} video ended at frame {index}")
            width, height = size[side]
            if frame.shape[1] != width or frame.shape[0] != height:
                raise ValueError(f"{side} frame {index} is {frame.shape[1]}x{frame.shape[0]}")
            frames[side] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rr.set_time_sequence("frame", index)
        rr.set_time_seconds("time", float(timestamps[index]))
        if present(head[index]):
            log_pose("world/head", shown_head[index])
        if present(camera_pose[index]):
            log_pose("world/cam_left", shown_camera[index])
            right = pose_to_matrix(shown_camera[index]) @ pose_to_matrix([baseline, 0, 0, 0, 0, 0, 1])
            log_pose("world/cam_right", matrix_to_pose(right))
        if hands is None:
            continue
        for side, shift in (("left", 0.0), ("right", baseline)):
            entity = f"world/cam_{side}"
            if present(camera_pose[index]):
                pixels, depth = head_pixels(head, camera_pose[index], rotation, matrices[side], shift)
                draw_trajectory(frames[side], pixels, depth)
            rr.log(entity, rr.Image(frames[side]).compress(jpeg_quality=args.jpeg_quality))
            for hand, color in (("left", LEFT_COLOR), ("right", RIGHT_COLOR)):
                log_hand(entity, hand, hands[hand][index], color, matrices[side], shift)
        if present(camera_pose[index]):
            for hand, color in (("left", LEFT_COLOR), ("right", RIGHT_COLOR)):
                camera_points = hands[hand][index]
                world_points = points_in_world(camera_points, camera_pose[index], rotation)
                log_world_hand("world/hands/" + hand, camera_points, apply_points(to_display, world_points), color)
    for capture in captures.values():
        capture.release()
    print(json.dumps({"output": str(args.output), "frames": count}, ensure_ascii=False))


if __name__ == "__main__":
    main()
