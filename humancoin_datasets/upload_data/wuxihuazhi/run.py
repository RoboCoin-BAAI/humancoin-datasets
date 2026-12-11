"""Publication paths and final batch CSV rows for converted wuxihuazhi episodes.

An episode ``{task}_episode_XXXXXX`` is published at
``{destination}/l1_{area}_{common_task_name}_{width}x{height}_{fps}fps_{views}views/l1_{area}_{task_name}_{episode}/``.
Area and task names come from the final annotation, resolution from
``observation.images.head_left_rectified`` and ``fps`` is the integer
top-level value in ``meta/info.json``. wuxihuazhi has two rectified views.
"""

import json
from pathlib import Path
import re

from humancoin_datasets.download_data.wuxihuazhi.inventory import local_directory_name
from humancoin_datasets.upload_data.gigaai.run import (  # noqa: F401  (UPLOAD_EXCLUDE is re-exported)
    CAMERA, LABEL, UPLOAD_EXCLUDE, published_fps)
from humancoin_datasets.upload_data.ks3 import prefix

EPISODE_NAME = re.compile(r"\d+_episode_\d{6}\Z")


def is_episode_name(name):
    return EPISODE_NAME.fullmatch(str(name)) is not None


def plan(dataset, destination):
    """Destination of one converted episode directory."""
    dataset = Path(dataset).expanduser().resolve()
    if dataset.is_symlink() or not is_episode_name(dataset.name) or not (dataset / "meta/info.json").is_file():
        raise ValueError(f"Refusing to publish an unexpected dataset path: {dataset}")
    annotation = dataset / "annotation/episode_000000_structured.json"
    labels = json.loads(annotation.read_text(encoding="utf-8"))
    area = labels["scene_classification"]["area"]
    task = labels["common_task_name"]
    for value in (area, task):
        if not isinstance(value, str) or not LABEL.fullmatch(value):
            raise ValueError(f"Invalid area or common_task_name in {annotation}")
    if not task.endswith("_task"):
        raise ValueError(f"Expected a common_task_name ending in _task: {annotation}")
    info = json.loads((dataset / "meta/info.json").read_text(encoding="utf-8"))
    camera = info["features"][CAMERA]
    shape = camera.get("shape", [])
    if camera.get("dtype") != "video" or len(shape) != 3 or any(
            type(value) is not int or value <= 0 for value in shape[:2]):
        raise ValueError(f"Invalid head video specification: {dataset}")
    height, width = shape[:2]
    views = sum(feature.get("dtype") == "video" for feature in info["features"].values())
    name = labels.get("task_name") or "other_task"
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Invalid task_name in {annotation}")
    name = re.sub(r"[\s-]+", "_", name.strip().lower())
    if not LABEL.fullmatch(name):
        raise ValueError(f"Unsafe task_name for directory in {annotation}")
    group = f"l1_{area}_{task}_{width}x{height}_{published_fps(info)}fps_{views}views"
    return prefix(destination) + group + "/" + f"l1_{area}_{name}_{dataset.name}/"


def from_records(report):
    """Original and published paths for episodes whose upload stage succeeded."""
    rows = []
    for path in sorted(Path(report).glob("*.json")):
        if path.name == "summary.json" or path.name.endswith("_error.json"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if not is_episode_name(data.get("episode", "")):
            continue
        upload = data.get("stages", {}).get("upload", {})
        if upload.get("status") != "done":
            continue
        source = data.get("identity", {}).get("source")
        target = (upload.get("result") or {}).get("destination_uri")
        if not source or not target or local_directory_name(source) != data["episode"]:
            raise ValueError(f"Uploaded episode record is missing or has mismatched paths: {path}")
        rows.append((source, target))
    return rows
