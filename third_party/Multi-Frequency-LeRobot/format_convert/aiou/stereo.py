"""Undistort and stereo-rectify the aiouszhineng head pair.

Valid-region crop first, then a fixed 2048x1310 canvas — the smallest
crop observed on this batch — so every published folder shares one size.
"""

import json
from pathlib import Path
import sys

import numpy as np

for _parent in Path(__file__).resolve().parents:
    if (_parent / "humancoin_datasets").is_dir():
        sys.path.insert(0, str(_parent))
        break
else:
    raise RuntimeError("humancoin_datasets is not above this file")

from humancoin_datasets.lerobot_stereo_rectification.L1.compute import crop_output_maps
from humancoin_datasets.stereo_rectification.equidistant import EquidistantCameraModel
from humancoin_datasets.stereo_rectification.rectify_video import crop_remap_maps

# Smallest valid-region crop seen in this batch's VIO logs (2048x1310).
CANONICAL_RECTIFIED_SIZE = (2048, 1310)

LEFT_ID = "EgoCentric_Camera_0"
RIGHT_ID = "EgoCentric_Camera_1"
KNOWN_SENSORS = {
    "EgoCentric_Camera_0",
    "EgoCentric_Camera_1",
    "Left_Gripper_Camera_0",
    "Right_Gripper_Camera_0",
    "Left_Wrist_Camera_0",
    "Right_Wrist_Camera_0",
    "Left_Gripper_IntegratedPose",
    "Right_Gripper_IntegratedPose",
    "Head_IMU",
    "Left_Gripper_Mic_Array",
    "Right_Gripper_Mic_Array",
}


def _sensor_map(source):
    document = json.loads((Path(source) / "device_meta.json").read_text(encoding="utf-8"))
    sensors = document.get("sensors")
    if not isinstance(sensors, list) or not sensors:
        raise ValueError("device_meta.json has no sensors")
    names = [sensor.get("eternalId") for sensor in sensors]
    unknown = sorted({name for name in names if name not in KNOWN_SENSORS})
    if unknown:
        raise ValueError(f"Unexpected sensor names: {unknown}")
    if len(names) != len(set(names)):
        raise ValueError("Duplicate sensor names in device_meta.json")
    return {sensor["eternalId"]: sensor for sensor in sensors}


def _camera(sensors, name):
    sensor = sensors.get(name)
    if sensor is None:
        raise ValueError(f"Missing stereo camera: {name}")
    params = sensor.get("params") or {}
    intrinsic = params.get("Intrinsic") or {}
    width, height, fps = params.get("width"), params.get("height"), params.get("fps")
    if not isinstance(width, int) or not isinstance(height, int) or width < 2 or height < 2:
        raise ValueError(f"Missing image size for {name}")
    if not isinstance(fps, int) or fps <= 0:
        raise ValueError(f"Missing frame rate for {name}")
    matrix = np.asarray(intrinsic.get("K"), dtype=float).reshape(3, 3)
    distortion = np.asarray(intrinsic.get("D"), dtype=float).reshape(-1)
    if matrix.shape != (3, 3) or distortion.shape != (4,) or not np.isfinite(matrix).all() or not np.isfinite(distortion).all():
        raise ValueError(f"Expected a 3x3 K and four distortion coefficients for {name}")
    if min(matrix[0, 0], matrix[1, 1]) <= 0:
        raise ValueError(f"Invalid focal length for {name}")
    return matrix, distortion, (width, height), fps


def calibration(source):
    sensors = _sensor_map(source)
    left_k, left_d, size, fps = _camera(sensors, LEFT_ID)
    right_k, right_d, right_size, right_fps = _camera(sensors, RIGHT_ID)
    if size != right_size or fps != right_fps:
        raise ValueError("Stereo cameras do not share resolution and frame rate")
    extrinsic = (sensors[RIGHT_ID].get("params") or {}).get("Extrinsic") or {}
    pose = extrinsic.get(LEFT_ID)
    if not isinstance(pose, dict):
        raise ValueError(f"{RIGHT_ID} has no extrinsic relative to {LEFT_ID}")
    rotation = np.asarray(pose["R"], dtype=float).reshape(3, 3)
    translation = np.asarray(pose["T"], dtype=float).reshape(3, 1) / 1000.0
    if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        raise ValueError("Non-finite stereo extrinsic")
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5):
        raise ValueError("Invalid stereo rotation")
    models = [
        EquidistantCameraModel(k[0, 0], k[1, 1], k[0, 2], k[1, 2], *d)
        for k, d in ((left_k, left_d), (right_k, right_d))
    ]
    params = EquidistantCameraModel.stereo_rectify(
        *models, size, rotation, translation.reshape(3), balance=0.0)
    for name in ("R1", "R2"):
        rotation_rect = params[name]
        if not np.allclose(rotation_rect @ rotation_rect.T, np.eye(3), atol=1e-5):
            raise ValueError(f"Rectification returned a non-rotation {name}")
    params, replaced = _usable_rectified_pinhole(params, size, left_k, right_k, translation)
    p1, p2 = params["P1"], params["P2"]
    if p1[0, 0] <= 1 or p2[0, 3] >= 0 or abs(p2[1, 3]) > 1e-6:
        raise ValueError("Rectification is not positive-disparity horizontal stereo")
    baseline = float(-p2[0, 3] / p2[0, 0])
    if not 0.02 <= baseline <= 0.20:
        raise ValueError(f"Stereo baseline {baseline:.4f} m is outside the head-camera range")
    input_size = size
    maps = [model.generate_stereo_remap(params[f"R{index}"], params[f"P{index}"], *size)
            for index, model in enumerate(models, 1)]
    for index, pair in enumerate(maps, 1):
        covered = _map_coverage(pair, input_size)
        if covered < 0.5:
            raise ValueError(f"Eye {index} remap covers {covered:.1%} of the source frame")
    maps, params, size, output_roi = crop_output_maps(maps, params, size)
    maps, params, size, output_roi = crop_maps_to_fixed(
        maps, params, size, output_roi, CANONICAL_RECTIFIED_SIZE)
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation.reshape(3)
    return dict(params=params, maps=maps, input_size=input_size, size=size,
                output_roi=output_roi, fps=fps, baseline_m=baseline,
                left_id=LEFT_ID, right_id=RIGHT_ID, balance=0.0,
                pinhole_replaced=replaced, left_to_right=transform,
                source_intrinsics={"left": left_k, "right": right_k},
                source_distortion={"left": left_d, "right": right_d})


def crop_maps_to_fixed(maps, params, size, output_roi, target=CANONICAL_RECTIFIED_SIZE):
    """Center-crop an already valid-region-cropped remap to a fixed even WxH."""
    target_width, target_height = target
    width, height = size
    if target_width % 2 or target_height % 2:
        raise ValueError("Canonical rectified size must be even")
    if width < target_width or height < target_height:
        raise ValueError(
            f"Valid-region crop {width}x{height} is smaller than canonical "
            f"{target_width}x{target_height}")
    dx = (width - target_width) // 2
    dy = (height - target_height) // 2
    inner = (dx, dy, dx + target_width, dy + target_height)
    maps = [crop_remap_maps(*pair, inner) for pair in maps]
    params = {key: value.copy() for key, value in params.items()}
    for key in ("P1", "P2"):
        params[key][0, 2] -= dx
        params[key][1, 2] -= dy
    params["Q"][0, 3] += dx
    params["Q"][1, 3] += dy
    x0, y0, _, _ = output_roi
    output_roi = (x0 + dx, y0 + dy, x0 + dx + target_width, y0 + dy + target_height)
    return maps, params, (target_width, target_height), output_roi


def _projection_usable(projection, size):
    width, height = size
    fx, fy, cx, cy = (float(projection[0, 0]), float(projection[1, 1]),
                      float(projection[0, 2]), float(projection[1, 2]))
    finite = np.isfinite([fx, fy, cx, cy]).all()
    return bool(finite and fx > 1 and fy > 1 and 0 < cx < width and 0 < cy < height)


def _usable_rectified_pinhole(params, size, left_k, right_k, translation):
    """Keep OpenCV's rectifying rotations when its new focal length collapses.

    The equidistant polynomial on these head cameras folds before the image
    corner. fisheye.stereoRectify then returns a focal length near zero while
    the principal point stays inside the frame, and the remap is black.
    """
    if _projection_usable(params["P1"], size) and _projection_usable(params["P2"], size):
        return params, False
    baseline = float(np.linalg.norm(translation))
    if not np.isfinite(baseline) or baseline <= 0:
        raise ValueError("Stereo translation has no positive baseline")
    tx = -baseline
    focal = float(min(left_k[0, 0], left_k[1, 1], right_k[0, 0], right_k[1, 1]))
    cx = float((left_k[0, 2] + right_k[0, 2]) / 2.0)
    cy = float((left_k[1, 2] + right_k[1, 2]) / 2.0)
    params = {key: value.copy() for key, value in params.items()}
    params["P1"] = np.array([[focal, 0, cx, 0], [0, focal, cy, 0], [0, 0, 1, 0]])
    params["P2"] = np.array([[focal, 0, cx, focal * tx], [0, focal, cy, 0], [0, 0, 1, 0]])
    params["Q"] = np.array([
        [1, 0, 0, -cx],
        [0, 1, 0, -cy],
        [0, 0, 0, focal],
        [0, 0, -1.0 / tx, 0],
    ])
    return params, True


def _map_coverage(maps, size):
    width, height = size
    map_x, map_y = maps
    valid = (np.isfinite(map_x) & np.isfinite(map_y) &
             (map_x >= 2) & (map_x < width - 2) & (map_y >= 2) & (map_y < height - 2))
    return float(valid.mean())
