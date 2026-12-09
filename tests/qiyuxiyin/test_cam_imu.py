import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


def load():
    path = Path(__file__).resolve().parents[2] / "scripts/qiyuxiyin/cam_imu.py"
    spec = importlib.util.spec_from_file_location("qiyuxiyin_cam_imu", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SUPPLIER = dict(device="ICM42688", scale_source="source-meta.json", R_cam_imu=[[0, 1, 0], [1, 0, 0], [0, 0, -1]],
                timeshift_cam_imu_s=0.804, translation_estimated=False, quality_pass=True)


def episode(tmp_path, name):
    folder = tmp_path / name
    (folder / "calibrations").mkdir(parents=True)
    (folder / "calibrations/cameras.json").write_text(json.dumps(dict(eyes_swapped=False, imu=SUPPLIER)))
    return folder


def test_device_of_episode_names():
    cam_imu = load()
    assert cam_imu.device_of("recording_primary_box-20260916-d6e1_20261007_211321_01__master-000__episode_000003") == "d6e1"
    assert cam_imu.device_of("recording_primary_box-20260925-213d_20261006_164039_02__master-000") == "213d"
    with pytest.raises(ValueError):
        cam_imu.device_of("unrelated")


def test_rotations_are_orthonormal():
    cam_imu = load()
    for device in cam_imu.DEVICES:
        rotation = cam_imu.rotation(device)
        assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9)
        assert np.isclose(np.linalg.det(rotation), 1.0)


def test_patch_keeps_supplier_and_is_idempotent(tmp_path):
    cam_imu = load()
    folder = episode(tmp_path, "recording_primary_box-20260926-c049_20261014_153930_01__master-000__episode_000000")
    assert cam_imu.patch_episode(folder) is True
    cameras = json.loads((folder / "calibrations/cameras.json").read_text())
    imu = cameras["imu"]
    assert imu["timeshift_cam_imu_s"] == cam_imu.DEVICES["c049"]["timeshift_cam_imu_s"]
    assert imu["fit"]["recording_device"] == "c049"
    assert imu["supplier"]["timeshift_cam_imu_s"] == 0.804
    assert imu["supplier"]["R_cam_imu"] == SUPPLIER["R_cam_imu"]
    assert imu["device"] == "ICM42688"
    assert cameras["eyes_swapped"] is False
    assert cam_imu.patch_episode(folder) is False


def test_unknown_device_is_rejected(tmp_path):
    cam_imu = load()
    folder = episode(tmp_path, "recording_primary_box-20260926-ffff_20261014_153930_01__master-000")
    with pytest.raises(ValueError):
        cam_imu.patch_episode(folder)
    assert json.loads((folder / "calibrations/cameras.json").read_text())["imu"] == SUPPLIER
