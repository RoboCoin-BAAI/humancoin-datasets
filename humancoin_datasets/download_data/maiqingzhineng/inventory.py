"""Plan Maiqingzhineng session directories into 100-session download CSVs.

Each download unit is one session directory under a task prefix, for example
``.../家庭生活-厨房-餐厨事务-切菜__adb2aab8/OE...__27b197d3/``.
Task directories end with ``__`` plus 8 hex characters. Export, connectivity,
and copy-control prefixes at the dataset root are recorded and skipped.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess

from humancoin_datasets.download_data.jianzhi.inventory import write_batches


SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/maiqingzhineng/"

TASK_NAME = re.compile(r".+__[0-9a-fA-F]{8}\Z")
SESSION_NAME = re.compile(
    r"OE\d+_\d+_\d+__D_\d+_[0-9a-fA-F]+__[0-9a-fA-F]{8}\Z")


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
        found, unexpected = [], []
        for name, path in list_directories(task, tool, config):
            if SESSION_NAME.fullmatch(name):
                found.append(path)
            else:
                unexpected.append(path)
        return found, unexpected

    sessions, unexpected = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for found, extra in pool.map(sessions_in, sorted(tasks)):
            sessions.extend(found)
            unexpected.extend(extra)
    if unexpected:
        sample = ", ".join(sorted(unexpected)[:5])
        raise ValueError("Unexpected directories under task prefixes: " + sample)
    if not sessions:
        raise ValueError("No session directories found")
    return sorted(set(sessions)), sorted(skipped)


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
    sessions, skipped = discover(
        args.source, args.ks3_tool, args.ks3_config, args.workers)
    batches = write_batches(args.output_dir, sessions, args.batch_size,
                            {"source": args.source.rstrip("/") + "/",
                             "unit": "session directory",
                             "skipped_prefixes": skipped})
    print(f"Saved {len(sessions)} sessions in {len(batches)} batches -> {args.output_dir}")


if __name__ == "__main__":
    main()
