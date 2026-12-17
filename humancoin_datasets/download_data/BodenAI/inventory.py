"""Plan BodenAI session directories into 100-session download CSVs."""

import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess

from humancoin_datasets.download_data.jianzhi.inventory import write_batches


SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/BodenAI/"
BATCH = re.compile(r"batch\d+_\d+")
STEREO = re.compile(r"stereo_\d+x\d+")
SESSION = re.compile(
    r"\d+_(?:\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}(?:_t\d+)?|\d{2})")


def list_directories(uri, tool, config):
    uri = uri.rstrip("/") + "/"
    result = subprocess.run(
        [str(tool), "-c", str(config), "ls", uri, "-d", "-L", "EN",
         "--loglevel=off"],
        capture_output=True, encoding="utf-8", errors="strict", check=True)
    directories = set()
    for line in result.stdout.splitlines():
        child = line.strip()
        if child.startswith(uri) and child.endswith("/") and child != uri:
            name = child[len(uri):-1]
            if name and "/" not in name:
                directories.add(child)
    return sorted(directories)


def discover(source, tool, config):
    source = source.rstrip("/") + "/"
    sessions = []
    groups = Counter()
    for batch in list_directories(source, tool, config):
        batch_name = batch[len(source):-1]
        if not BATCH.fullmatch(batch_name):
            raise ValueError("Unexpected directory under BodenAI: " + batch)
        for stereo in list_directories(batch, tool, config):
            stereo_name = stereo[len(batch):-1]
            if not STEREO.fullmatch(stereo_name):
                raise ValueError("Unexpected directory under batch: " + stereo)
            found = list_directories(stereo, tool, config)
            if not found:
                raise ValueError("No session directories in " + stereo)
            for session in found:
                name = session[len(stereo):-1]
                if not SESSION.fullmatch(name):
                    raise ValueError("Unexpected session directory: " + session)
                sessions.append(session)
                groups[batch_name + "/" + stereo_name] += 1
            print(f"{batch_name}/{stereo_name}: {len(found)} sessions", flush=True)
    if not sessions:
        raise ValueError("No BodenAI session directories found")
    if len(sessions) != len(set(sessions)):
        raise ValueError("Duplicate session URIs")
    return sessions, dict(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument(
        "--ks3-tool", type=Path,
        default=Path("/opt/ks3/ks3util-2.18")
        if Path("/opt/ks3/ks3util-2.18").is_file()
        else Path.home() / ".config/ks3/ks3util")
    parser.add_argument(
        "--ks3-config", type=Path,
        default=Path("/opt/ks3/ks3util-config-team")
        if Path("/opt/ks3/ks3util-config-team").is_file()
        else Path.home() / ".config/ks3/config")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=100)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    if list(args.output_dir.glob("batch_*.csv")) or (args.output_dir / "inventory.json").exists():
        parser.error("Output already contains an inventory; use a new directory")
    sessions, groups = discover(args.source, args.ks3_tool, args.ks3_config)
    batches = write_batches(args.output_dir, sessions, args.batch_size,
                            {"source": args.source.rstrip("/") + "/",
                             "unit": "session directory",
                             "groups": groups})
    print(f"Saved {len(sessions)} sessions in {len(batches)} batches -> {args.output_dir}")


if __name__ == "__main__":
    main()
