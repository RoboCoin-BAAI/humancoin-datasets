"""Plan Maiqingzhineng stereo clips into download CSVs.

Each download unit is one ``stereo_1920x1200-*`` dataset inside a session, for
example ``.../OE...__27b197d3/stereo_1920x1200-0/``. The local folder is flat:
``{session}_{clip}``. A session that only has a side-by-side
``stereo_3840x1200-*.mp4`` is recorded and skipped. Task directories end with
``__`` plus 8 hex characters. Export, connectivity, and copy-control prefixes
at the dataset root are recorded and skipped.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess

from humancoin_datasets.download_data.jianzhi.inventory import write_batches


SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/maiqingzhineng/"

TASK_NAME = re.compile(r".+__[0-9a-fA-F]{8}\Z")
SESSION_NAME = re.compile(
    r"OE\d+_\d+_\d+__D_\d+_[0-9a-fA-F]+__[0-9a-fA-F]{8}\Z")
CLIP_NAME = re.compile(r"stereo_1920x1200-[A-Za-z0-9][A-Za-z0-9-]*\Z")
CLIP_PREFIX = "stereo_1920x1200-"
SIDE_BY_SIDE_PREFIX = "stereo_3840x1200-"
IGNORED_DIRECTORIES = {"@eaDir"}


def local_directory_name(uri):
    """Flat local folder: ``{session}_{clip}`` directly under the batch."""
    parts = uri.rstrip("/").split("/")
    if len(parts) < 2:
        return None
    session, clip = parts[-2], parts[-1]
    if SESSION_NAME.fullmatch(session) and CLIP_NAME.fullmatch(clip):
        return session + "_" + clip
    return None


def side_by_side_name(clip):
    """``stereo_1920x1200-0`` pairs with ``stereo_3840x1200-0.mp4``."""
    if not CLIP_NAME.fullmatch(clip):
        return None
    return SIDE_BY_SIDE_PREFIX + clip[len(CLIP_PREFIX):] + ".mp4"


def side_by_side_uri(clip_uri):
    """Sibling side-by-side video next to a clip directory URI."""
    parts = clip_uri.rstrip("/").split("/")
    if not parts:
        return None
    name = side_by_side_name(parts[-1])
    if name is None:
        return None
    return "/".join(parts[:-1]) + "/" + name


def split_local_directory_name(name):
    session, marker, tail = name.partition("_stereo_1920x1200-")
    clip = "stereo_1920x1200-" + tail
    if marker and SESSION_NAME.fullmatch(session) and CLIP_NAME.fullmatch(clip):
        return session, clip
    return None


def list_directories(uri, tool, config):
    uri = uri.rstrip("/") + "/"
    result = subprocess.run(
        [str(tool), "-c", str(config), "ls", uri, "-d", "-L", "EN",
         "--loglevel=off"],
        capture_output=True, encoding="utf-8", errors="strict", check=True)
    directories = []
    for line in result.stdout.splitlines():
        path = line.strip()
        if not path.startswith(uri) or not path.endswith("/") or path == uri:
            continue
        name = path[len(uri):-1]
        if name and "/" not in name:
            directories.append((name, path))
    return directories


def discover(source, tool, config, workers=8):
    source = source.rstrip("/") + "/"
    tasks, skipped = [], []
    for name, path in list_directories(source, tool, config):
        if TASK_NAME.fullmatch(name):
            tasks.append(path)
        else:
            skipped.append(path)
    if not tasks:
        raise ValueError("No task directories found")

    def sessions_in(task):
        found, unexpected, ignored = [], [], []
        for name, path in list_directories(task, tool, config):
            if name in IGNORED_DIRECTORIES:
                ignored.append(path)
            elif SESSION_NAME.fullmatch(name):
                found.append(path)
            else:
                unexpected.append(path)
        return found, unexpected, ignored

    sessions, unexpected, ignored = [], [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for found, extra, ignored_here in pool.map(sessions_in, sorted(tasks)):
            sessions.extend(found)
            unexpected.extend(extra)
            ignored.extend(ignored_here)
    if unexpected:
        sample = ", ".join(sorted(unexpected)[:5])
        raise ValueError("Unexpected directories under task prefixes: " + sample)
    if not sessions:
        raise ValueError("No session directories found")

    def clips_in(session):
        found, extra, ignored_here = [], [], []
        for name, path in list_directories(session, tool, config):
            if name in IGNORED_DIRECTORIES:
                ignored_here.append(path)
            elif CLIP_NAME.fullmatch(name):
                found.append(path)
            else:
                extra.append(path)
        return found, extra, ignored_here, None if found else session

    clips, unexpected, empty_sessions = [], [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for found, extra, ignored_here, empty in pool.map(clips_in, sorted(set(sessions))):
            clips.extend(found)
            unexpected.extend(extra)
            ignored.extend(ignored_here)
            if empty:
                empty_sessions.append(empty)
    if unexpected:
        sample = ", ".join(sorted(unexpected)[:5])
        raise ValueError("Unexpected directories under sessions: " + sample)
    if not clips:
        raise ValueError("No stereo clips found")
    return (sorted(set(clips)), sorted(skipped), sorted(empty_sessions),
            sorted(ignored))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--ks3-tool", type=Path,
                        default=Path("/opt/ks3/ks3util-2.18"))
    parser.add_argument("--ks3-config", type=Path,
                        default=Path("/opt/ks3/ks3util-config-team"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 1:
        parser.error("batch-size and workers must be positive")
    if list(args.output_dir.glob("batch_*.csv")) or (args.output_dir / "inventory.json").exists():
        parser.error("Output already contains an inventory; use a new directory")
    clips, skipped, empty_sessions, ignored = discover(
        args.source, args.ks3_tool, args.ks3_config, args.workers)
    batches = write_batches(args.output_dir, clips, args.batch_size,
                            {"source": args.source.rstrip("/") + "/",
                             "unit": "stereo clip directory",
                             "skipped_prefixes": skipped,
                             "sessions_without_clips": empty_sessions,
                             "ignored_directories": ignored})
    inventory_path = args.output_dir / "inventory.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    inventory["total_clips"] = inventory.pop("total_sessions")
    inventory["clips"] = inventory.pop("sessions")
    inventory_path.write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(clips)} clips in {len(batches)} batches -> {args.output_dir}")
    if empty_sessions:
        print(f"Skipped {len(empty_sessions)} sessions with no stereo_1920x1200 directory")
    if ignored:
        print(f"Ignored {len(ignored)} @eaDir directories")


if __name__ == "__main__":
    main()
