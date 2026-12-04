"""Build the shared KS3 publication group from labels and video metadata."""

import math
import re


def is_group_label(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", value))


def publication_group(sample, info, left_camera, area, common_task_name):
    features = info["features"]
    camera = features[left_camera]
    shape = camera.get("shape")
    fps = camera.get("fps", info.get("fps"))
    if (not isinstance(shape, list) or len(shape) != 3
            or any(type(value) is not int or value <= 0 for value in shape[:2])
            or type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0):
        raise ValueError(f"Invalid rectified left video resolution or FPS: {sample}")
    height, width = shape[:2]
    views = sum(isinstance(spec, dict) and spec.get("dtype") == "video" and "depth" not in key.lower()
                for key, spec in features.items())
    return f"l1_{area}_{common_task_name}_{width}x{height}_{fps:g}fps_{views}views"
