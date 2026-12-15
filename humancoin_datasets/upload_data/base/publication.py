"""Build the shared KS3 publication group from labels and video metadata."""

import json
import math
import re


STEREO_KEYS = ("observation.images.head_left_rectified", "observation.images.head_right_rectified")
ANNOTATION = "annotation/episode_000000_structured.json"


def read_metadata(path):
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or unsafe metadata file: {path}")
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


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


def publication_labels(sample, info, *, default_task=None):
    features = info.get("features")
    if not isinstance(features, dict) or not all(
        isinstance(features.get(key), dict) and features[key].get("dtype") == "video" for key in STEREO_KEYS
    ):
        raise ValueError(f"Expected both rectified head videos: {sample}")
    labels = read_metadata(sample / ANNOTATION)
    scene = labels.get("scene_classification")
    area = scene.get("area") if isinstance(scene, dict) else None
    common_task = labels.get("common_task_name")
    if not is_group_label(area) or not is_group_label(common_task) or not common_task.endswith("_task"):
        raise ValueError(f"Invalid area or common_task_name: {sample / ANNOTATION}")
    task = labels.get("task_name")
    if task is None:
        task = default_task
    if isinstance(task, str):
        task = re.sub(r"[\s-]+", "_", task.strip().lower())
    if not is_group_label(task):
        raise ValueError(f"Invalid task_name: {sample / ANNOTATION}")
    group = publication_group(sample, info, STEREO_KEYS[0], area, common_task)
    return group, f"l1_{area}_{task}"
