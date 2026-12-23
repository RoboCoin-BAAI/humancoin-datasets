"""Build the rectified Zhiyujishi IMU-to-camera calibration chain."""

import json

import numpy as np


def imucam_chain(source, params):
    source = json.loads(source)
    imu_to_left = [entry["matrix"] for entry in source["extrinsics"]["transforms"]
                   if (entry["from_frame"], entry["to_frame"]) == ("imu0", "cam0")]
    if not imu_to_left:
        return None
    if len(imu_to_left) != 1:
        raise ValueError("Expected one imu0-to-cam0 source extrinsic")
    imu_to_left = np.asarray(imu_to_left[0], dtype=float)
    if (imu_to_left.shape != (4, 4) or not np.isfinite(imu_to_left).all()
            or not np.allclose(imu_to_left[3], [0, 0, 0, 1])):
        raise ValueError("Invalid imu0-to-cam0 transform")
    imu_rotation = imu_to_left[:3, :3]
    if (not np.allclose(imu_rotation.T @ imu_rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(imu_rotation), 1, atol=1e-5)):
        raise ValueError("Invalid imu0-to-cam0 rotation")

    offsets = [entry for entry in source.get("temporal_extrinsics", [])
               if (entry.get("from_clock"), entry.get("to_clock")) == ("cam0", "imu0")]
    time_fields = {}
    if offsets:
        offset = offsets[0].get("offset_seconds")
        if (len(offsets) != 1 or offsets[0].get("convention") != "t_imu = t_camera + offset_seconds"
                or type(offset) not in (float, int) or not np.isfinite(offset)):
            raise ValueError("Invalid cam0-to-imu0 time offset")
        time_fields["timeshift_cam_imu"] = offset

    def rectified_camera_imu(matrix, rotation):
        result = matrix.copy()
        result[:3] = np.asarray(rotation) @ matrix[:3]
        return result

    left_imu = rectified_camera_imu(imu_to_left, params["R1"])
    right_imu = rectified_camera_imu(np.asarray(params["left_to_right"]) @ imu_to_left, params["R2"])
    rectified_left_to_right = right_imu @ np.linalg.inv(left_imu)
    left_projection, right_projection = params["P1"], params["P2"]
    stereo_x = right_projection[0][3] / right_projection[0][0]
    if (not np.allclose(rectified_left_to_right[:3, :3], np.eye(3), atol=1e-5)
            or not np.allclose(rectified_left_to_right[:3, 3], [stereo_x, 0, 0], atol=1e-5)):
        raise ValueError("Rectified IMU-to-camera transforms disagree with stereo geometry")

    def camera(matrix, projection, overlaps, side):
        return dict(T_cam_imu=matrix.tolist(), **time_fields,
                    camera_model="pinhole", distortion_model="radtan", distortion_coeffs=[0., 0., 0., 0.],
                    cam_overlaps=overlaps,
                    intrinsics=[projection[0][0], projection[1][1], projection[0][2], projection[1][2]],
                    resolution=params["resolution"], rostopic=f"/zhiyujishi/head_{side}_rectified",
                    video_feature=f"observation.images.head_{side}_rectified")

    chain = dict(cam0=camera(left_imu, left_projection, [1], "left"),
                 cam1=camera(right_imu, right_projection, [0], "right"))
    chain["cam1"]["T_cn_cnm1"] = rectified_left_to_right.tolist()
    return chain
