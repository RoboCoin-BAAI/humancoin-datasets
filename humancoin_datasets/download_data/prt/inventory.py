"""Write PRT KS3 inventories with 100 chunks per batch."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess

from humancoin_datasets.download_data.jianzhi.inventory import write_batches
from humancoin_datasets.upload_data.ks3 import parse_listing


SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/prt/"
SESSION_NAME = re.compile(r"[0-9]{8}_[0-9]{6}_[A-Z0-9]+")
CHUNK_NAME = re.compile(r"chunk_[0-9]+")


def discover(tool, config):
    def ls(uri, *options):
        return subprocess.check_output([
            str(tool), "-c", str(config), "ls", uri, *options,
            "-L", "EN", "--loglevel=off",
        ], encoding="utf-8")

    def children(uri):
        names = set()
        for line in ls(uri, "-d").splitlines():
            path = line.strip()
            if path.startswith(uri) and path.endswith("/") and path != uri:
                name = path[len(uri):-1]
                if "/" not in name:
                    names.add(name)
        return names

    def objects(uri):
        files = {
            item["uri"][len(uri):]: (item["size"], item["etag"])
            for item in parse_listing(ls(uri))
            if item["uri"].startswith(uri) and not item["uri"].endswith("/")
        }
        if not files:
            raise ValueError(f"Empty session: {uri}")
        return files

    dates = sorted(SOURCE + name + "/" for name in children(SOURCE)
                   if re.fullmatch(r"[0-9]{8}", name))
    sessions = []
    duplicates = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        devices = [date + name + "/" for date, names in zip(dates, pool.map(children, dates))
                   for name in sorted(names) if re.fullmatch(r"[0-9]{22}", name)]
        for device, names in zip(devices, pool.map(children, devices)):
            for name in sorted(names):
                uri = device + name + "/"
                if SESSION_NAME.fullmatch(name):
                    sessions.append(uri)
                    continue
                original = name.removesuffix(" (2)")
                if original == name or original not in names or not SESSION_NAME.fullmatch(original):
                    raise ValueError(f"Unexpected session directory: {uri}")
                duplicates[uri] = device + original + "/"

    for duplicate, original in duplicates.items():
        if objects(duplicate) != objects(original):
            raise ValueError(f"Session copy differs from original: {duplicate}")
    if not sessions:
        raise ValueError(f"No PRT session directories found: {SOURCE}")

    chunks = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for session, names in zip(sessions, pool.map(children, sessions)):
            chunk_names = [name for name in names if CHUNK_NAME.fullmatch(name)]
            if not chunk_names:
                raise ValueError(f"No PRT chunk directories found: {session}")
            chunks.extend(session + name + "/" for name in chunk_names)
    return sorted(chunks), sorted(duplicates)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="Local directory for batch CSVs and inventory.json")
    parser.add_argument("--by-chunk", action="store_true",
                        help="Accepted for compatibility. Batches always contain chunks.")
    parser.add_argument("--ks3-tool", type=Path, default=Path("/opt/ks3/ks3util-2.18"))
    parser.add_argument("--ks3-config", type=Path, default=Path("/opt/ks3/ks3util-config-team"))
    args = parser.parse_args(argv)
    output = args.output_dir.expanduser()
    if list(output.glob("batch_*.csv")) or (output / "inventory.json").exists():
        parser.error("Output already contains an inventory; use a new output directory")

    chunks, duplicates = discover(args.ks3_tool.expanduser(), args.ks3_config.expanduser())
    batches = write_batches(output, chunks, 100, {
        "source": SOURCE,
        "unit": "chunk directory",
        "skipped_duplicates": duplicates,
    }, record_key="chunks")
    print(f"共 {len(chunks)} 个 chunk，生成 {len(batches)} 个批次：{output}")


if __name__ == "__main__":
    main()
