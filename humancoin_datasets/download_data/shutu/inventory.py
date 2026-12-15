"""Plan Shutu clip directories into 100-clip download CSVs.

A clip is one immediate child directory whose name is a 22-character id.
``batch_csv`` and ``shutu_humancoin`` sit beside those clips after inventory
and publication, so both are skipped. Any other directory stops the inventory.
"""

import argparse
from pathlib import Path
import re
import subprocess

from humancoin_datasets.download_data.jianzhi.inventory import write_batches


SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/shutu/"
DESTINATION = SOURCE + "shutu_humancoin/"
CLIP_NAME = re.compile(r"[A-Za-z0-9_-]{22}\Z")
PUBLISHED_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]*\Z")
SKIPPED_DIRECTORIES = {"batch_csv", "shutu_humancoin"}


def published_directory_name(name):
    """Drop leading hyphens so the converted folder is a valid repository name.

    ``--T9lSiKQqSs18cn3vmvLg`` becomes ``T9lSiKQqSs18cn3vmvLg``. A clip id that
    already starts with a letter, digit, or underscore stays unchanged.
    """
    published = name.lstrip("-")
    if not PUBLISHED_NAME.fullmatch(published):
        raise ValueError(f"Unsafe dataset directory name from {name}")
    return published


def original_clip_id(name):
    """Recover the 22-character source id from a raw or converted directory name."""
    if CLIP_NAME.fullmatch(name):
        return name
    if not name or len(name) >= 22:
        return None
    padded = "-" * (22 - len(name)) + name
    if CLIP_NAME.fullmatch(padded) and published_directory_name(padded) == name:
        return padded
    return None


def local_directory_name(uri):
    """Local folder is the clip id. Ids are unique, so the last path segment is enough."""
    name = uri.rstrip("/").rsplit("/", 1)[-1]
    if CLIP_NAME.fullmatch(name):
        return name
    return None


def discover(source, tool, config):
    source = source.rstrip("/") + "/"
    result = subprocess.run(
        [str(tool), "-c", str(config), "ls", source, "-d", "-L", "EN",
         "--loglevel=off"],
        capture_output=True, encoding="utf-8", errors="strict", check=True)
    directories, skipped, unexpected = set(), [], []
    for line in result.stdout.splitlines():
        uri = line.strip()
        if not uri.startswith(source) or not uri.endswith("/") or uri == source:
            continue
        name = uri[len(source):-1]
        if "/" in name or not name:
            unexpected.append(uri)
        elif CLIP_NAME.fullmatch(name):
            directories.add(uri)
        elif name in SKIPPED_DIRECTORIES:
            skipped.append(uri)
        else:
            unexpected.append(uri)
    if unexpected:
        sample = ", ".join(sorted(unexpected)[:5])
        raise ValueError("Unexpected directories under Shutu root: " + sample)
    if not directories:
        raise ValueError("No Shutu clip directories found")
    return sorted(directories), sorted(skipped)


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
    clips, skipped = discover(args.source, args.ks3_tool, args.ks3_config)
    batches = write_batches(args.output_dir, clips, args.batch_size,
                            {"source": args.source.rstrip("/") + "/",
                             "unit": "shutu clip directory",
                             "skipped_directories": skipped})
    print(f"Saved {len(clips)} clips in {len(batches)} batches -> {args.output_dir}")
    if skipped:
        print(f"Skipped {len(skipped)} pipeline directories")


if __name__ == "__main__":
    main()
