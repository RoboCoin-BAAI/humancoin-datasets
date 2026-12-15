"""Supplier axis-angle MANO becomes the 157-d hand feature."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party/Multi-Frequency-LeRobot"))
from format_convert.shutu.convert_shutu import MANO_NAMES, mano_parameters


def test_axis_angle_expands_to_named_157_vector():
    transl = np.array([[[0.1, 0.2, 0.3], [-0.4, 0.5, 0.6]]])
    orient = np.zeros((1, 2, 3))
    orient[0, 0] = [0.3, -0.2, 0.1]
    pose = np.zeros((1, 2, 15, 3))
    pose[0, 1, 4] = [0.2, 0.0, -0.1]
    betas = np.arange(20, dtype=np.float64).reshape(1, 2, 10)

    values = mano_parameters(transl, orient, pose, betas)

    assert values.shape == (1, 2, 157)
    assert values.dtype == np.float32
    assert len(MANO_NAMES) == 157
    assert MANO_NAMES[:3] == ["global_transl_x", "global_transl_y", "global_transl_z"]
    assert MANO_NAMES[3:12] == [f"global_orient_{row}{column}" for row in range(3) for column in range(3)]
    assert MANO_NAMES[-10:] == [f"beta_{index:02d}" for index in range(10)]
    left = values[0, 0]
    assert left[:3].tolist() == pytest.approx([0.1, 0.2, 0.3])
    assert left[3:12].tolist() == pytest.approx(Rotation.from_rotvec(orient[0, 0]).as_matrix().reshape(9))
    assert left[12:147].tolist() == pytest.approx(np.eye(3).reshape(9).tolist() * 15)
    assert left[-10:].tolist() == pytest.approx(list(range(10)))
    right_pose = values[0, 1, 12:147].reshape(15, 9)
    assert right_pose[4].tolist() == pytest.approx(Rotation.from_rotvec(pose[0, 1, 4]).as_matrix().reshape(9))


def test_nonfinite_mano_is_rejected():
    transl = np.zeros((2, 2, 3))
    transl[1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        mano_parameters(transl, np.zeros((2, 2, 3)), np.zeros((2, 2, 15, 3)), np.zeros((2, 2, 10)))
