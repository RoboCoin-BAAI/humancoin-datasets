"""Plan wuxihuazhi episodes into 100-episode download CSVs.

An episode is ``cloud-packages/{task}/{artifact}/episode_XXXXXX/``. Each task
holds one artifact directory, its ``{artifact}.delivery.json`` and three
manifest JSON files beside the episodes. The local folder is
``{task}_{episode}``, unique because a task has one artifact; a task with more
than one artifact stops the inventory. An episode must carry every file the
converter reads, all non-empty. A task without episodes is recorded and
skipped.

Only ``cloud-packages`` is scanned. ``__bench``, ``huazhi-packages`` (zip
deliveries) and ``task-132`` (a LeRobot export) are other formats, and
``batch_csv`` and ``wuxihuazhi_humancoin`` appear after inventory and
publication, so those are recorded and skipped. Any other root directory
stops the inventory.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess

from humancoin_datasets.download_data.jianzhi.inventory import write_batches


SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/wuxihuazhi/"
DESTINATION = SOURCE + "wuxihuazhi_humancoin/"
PACKAGES = "cloud-packages"
SKIPPED_DIRECTORIES = {"__bench", "huazhi-packages", "task-132", "batch_csv", "wuxihuazhi_humancoin"}
TASK_NAME = re.compile(r"\d+\Z")
ARTIFACT = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
EPISODE_NAME = re.compile(r"episode_\d{6}\Z")
TASK_FILE = re.compile(rf"(?P<artifact>{ARTIFACT})\.delivery\.json\Z")
ARTIFACT_FILE = re.compile(
    rf"(?P<artifact>{ARTIFACT})/(source_delivery|source_task_manifest|task_manifest)\.json\Z")
EPISODE_OBJECT = re.compile(rf"(?P<artifact>{ARTIFACT})/(?P<episode>episode_\d{{6}})/(?P<file>.+)\Z")
REQUIRED_FILES = (
    "rgb.mp4", "layout.json", "meta.json", "task.json", "camera_params_rgb.json",
    "derived_v1/hand_tracking_21kp_v1.csv", "head_pose.csv", "accel.csv", "gyro.csv",
    "derived/rgb_timestamps.csv",
)


def default_tool():
    server = Path("/opt/ks3/ks3util-2.18")
    return server if server.is_file() else Path.home() / "Documents/ks3_internal/ks3util-2.18"


def default_config():
    server = Path("/opt/ks3/ks3util-config-team")
    return server if server.is_file() else Path.home() / "Documents/ks3_internal/ks3util-config-pwm"


def _prefix(uri):
    return uri.rstrip("/") + "/"


def local_directory_name(uri):
    """``.../cloud-packages/{task}/{artifact}/episode_XXXXXX/`` -> ``{task}_episode_XXXXXX``."""
    parts = uri.rstrip("/").split("/")
    if (len(parts) >= 4 and parts[-4] == PACKAGES and TASK_NAME.fullmatch(parts[-3])
            and re.fullmatch(ARTIFACT, parts[-2]) and EPISODE_NAME.fullmatch(parts[-1])):
        return f"{parts[-3]}_{parts[-1]}"
    return None


def root_directories(source, text):
    """Return the ``cloud-packages`` URI and the skipped root directories."""
    source = _prefix(source)
    packages, skipped, unexpected = None, [], []
    for line in text.splitlines():
        uri = line.strip()
        if not uri.startswith(source) or not uri.endswith("/") or uri == source:
            continue
        name = uri[len(source):-1]
        if name == PACKAGES:
            packages = uri
        elif name in SKIPPED_DIRECTORIES:
            skipped.append(uri)
        else:
            unexpected.append(uri)
    if unexpected:
        raise ValueError("Unexpected directories under wuxihuazhi root: " + ", ".join(sorted(unexpected)[:5]))
    if packages is None:
        raise ValueError(f"No {PACKAGES}/ under {source}")
    return packages, sorted(skipped)


def task_directories(packages, text):
    packages = _prefix(packages)
    tasks, unexpected = [], []
    for line in text.splitlines():
        uri = line.strip()
        if not uri.startswith(packages) or uri == packages:
            continue
        name = uri[len(packages):].rstrip("/")
        if uri.endswith("/") and TASK_NAME.fullmatch(name):
            tasks.append(uri)
        else:
            unexpected.append(uri)
    if unexpected:
        raise ValueError(f"Unexpected entries under {PACKAGES}: " + ", ".join(sorted(unexpected)[:5]))
    if not tasks:
        raise ValueError(f"No task directories under {packages}")
    return sorted(tasks)


def object_rows(prefix, text):
    """Return ``(uri, size)`` for objects whose URI starts at ``prefix``."""
    prefix = _prefix(prefix)
    rows = []
    for line in text.splitlines():
        offset = line.find(prefix)
        if offset < 0:
            continue
        fields = line[:offset].split()
        if len(fields) < 3:
            continue
        rows.append((line[offset:].rstrip(), int(fields[-3])))
    return rows


def episodes_in_task(task, text):
    """Episode directories of one task. Every required file must be present and non-empty."""
    task = _prefix(task)
    task_id = task.rstrip("/").rsplit("/", 1)[-1]
    artifacts, files = set(), defaultdict(dict)
    for uri, size in object_rows(task, text):
        if uri == task:
            continue
        name = uri[len(task):]
        match = TASK_FILE.fullmatch(name) or ARTIFACT_FILE.fullmatch(name)
        if match:
            artifacts.add(match.group("artifact"))
            continue
        match = EPISODE_OBJECT.fullmatch(name)
        if match is None or uri.endswith("/"):
            raise ValueError(f"Unexpected object under task {task_id}: {uri}")
        artifacts.add(match.group("artifact"))
        episode = f"{task}{match.group('artifact')}/{match.group('episode')}/"
        files[episode][match.group("file")] = size
    if len(artifacts) > 1:
        raise ValueError(f"Task {task_id} has {len(artifacts)} artifacts: {sorted(artifacts)}")
    for episode, present in files.items():
        missing = [name for name in REQUIRED_FILES if name not in present]
        if missing:
            raise ValueError(f"Episode {episode} is missing {missing}")
        empty = [name for name, size in present.items() if size <= 0]
        if empty:
            raise ValueError(f"Episode {episode} has empty files {empty}")
    return sorted(files)


def _run(tool, config, arguments):
    result = subprocess.run(
        [str(tool), "-c", str(config), *arguments, "--loglevel=off"],
        capture_output=True, encoding="utf-8", errors="strict", check=True)
    return result.stdout


def discover(source, tool, config, workers=8):
    source = _prefix(source)
    packages, skipped = root_directories(source, _run(tool, config, ["ls", source, "-d", "-L", "EN"]))
    tasks = task_directories(packages, _run(tool, config, ["ls", packages, "-d", "-L", "EN"]))
    episodes, empty = [], []

    def listed(task):
        return task, _run(tool, config, ["ls", task, "-L", "EN"])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (task, text) in enumerate(pool.map(listed, tasks), start=1):
            found = episodes_in_task(task, text)
            if found:
                episodes.extend(found)
            else:
                empty.append(task)
            if index == 1 or index % 20 == 0 or index == len(tasks):
                print(f"Scanned {index}/{len(tasks)} tasks; {len(episodes)} episodes; "
                      f"{len(empty)} without episodes", flush=True)
    if not episodes:
        raise ValueError("No wuxihuazhi episodes found")
    names = [local_directory_name(uri) for uri in episodes]
    if None in names or len(set(names)) != len(names):
        raise ValueError("Local episode folder names are not unique")
    return sorted(episodes), skipped, sorted(empty)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--ks3-tool", type=Path, default=default_tool())
    parser.add_argument("--ks3-config", type=Path, default=default_config())
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 1:
        parser.error("batch-size and workers must be positive")
    if list(args.output_dir.glob("batch_*.csv")) or (args.output_dir / "inventory.json").exists():
        parser.error("Output already contains an inventory; use a new directory")
    episodes, skipped, empty = discover(args.source, args.ks3_tool, args.ks3_config, args.workers)
    batches = write_batches(args.output_dir, episodes, args.batch_size, {
        "source": _prefix(args.source),
        "unit": "wuxihuazhi cloud-packages episode directory",
        "local_directory": "{task}_{episode}",
        "skipped_directories": skipped,
        "tasks_without_episodes": empty,
    })
    print(f"Saved {len(episodes)} episodes in {len(batches)} batches -> {args.output_dir}")
    if skipped:
        print(f"Skipped {len(skipped)} root directories")
    if empty:
        print(f"Skipped {len(empty)} tasks without episodes")


if __name__ == "__main__":
    main()
