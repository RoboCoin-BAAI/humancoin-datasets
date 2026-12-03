"""Plan Shutu clip directories into 100-clip download CSVs.

A clip is one immediate child directory whose name is a 22-character id.
``batch_csv`` sits beside those clips after the inventory is uploaded, so it
is skipped. Any other directory stops the inventory.
"""

import argparse
from pathlib import Path
import re
import subprocess

from humancoin_datasets.download_data.jianzhi.inventory import write_batches


SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/shutu/"
CLIP_NAME = re.compile(r"[A-Za-z0-9_-]{22}\Z")
SKIPPED_DIRECTORIES = {"batch_csv"}


def discover(source, tool, config):
    source = source.rstrip("/") + "/"
    result = subprocess.run(
        [str(tool), "-c", str(config), "ls", source, "-d", "-L", "EN",
         "--loglevel=off"],
        capture_output=True, encoding="utf-8", errors="strict", check=True)
    directories, unexpected = set(), []
    for line in result.stdout.splitlines():
        uri = line.strip()
        if not uri.startswith(source) or not uri.endswith("/") or uri == source:
            continue
        name = uri[len(source):-1]
        if "/" in name or not name:
            unexpected.append(uri)
        elif CLIP_NAME.fullmatch(name):
            directories.add(uri)
        elif name not in SKIPPED_DIRECTORIES:
            unexpected.append(uri)
    if unexpected:
        sample = ", ".join(sorted(unexpected)[:5])
        raise ValueError("Unexpected directories under Shutu root: " + sample)
    if not directories:
        raise ValueError("No Shutu clip directories found")
    return sorted(directories)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--ks3-tool", type=Path,
                        default=Path("/opt/ks3/ks3util-2.18"))
    parser.add_argument("--ks3-config", type=Path,
                        default=Path("/opt/ks3/ks3util-config-team"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=100)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    if list(args.output_dir.glob("batch_*.csv")) or (args.output_dir / "inventory.json").exists():
        parser.error("Output already contains an inventory; use a new directory")
    clips = discover(args.source, args.ks3_tool, args.ks3_config)
    batches = write_batches(args.output_dir, clips, args.batch_size,
                            {"source": args.source.rstrip("/") + "/",
                             "unit": "shutu clip directory"})
    print(f"Saved {len(clips)} clips in {len(batches)} batches -> {args.output_dir}")


if __name__ == "__main__":
    main()
