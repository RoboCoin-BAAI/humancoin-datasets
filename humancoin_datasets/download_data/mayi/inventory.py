"""Plan Mayi episodes into download CSVs.

Mayi on KS3 is one LeRobot v3.0 dataset root (not jingdong ``instance-*`` folders).
Each CSV row is a logical shard URI under ``.../mayi/episode_shards/episode_NNNNNNN/``
used only as a stable unit id; the pipeline fetches real files from the dataset root.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

from humancoin_datasets.download_data.jianzhi.inventory import write_batches


SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/mayi/"
SHARD_PREFIX = SOURCE.rstrip("/") + "/episode_shards/"


def _ks3_list_parquet(tool: Path, config: Path, uri: str) -> list[str]:
    result = subprocess.run(
        [str(tool), "-c", str(config), "ls", uri.rstrip("/") + "/", "--loglevel=off"],
        capture_output=True, encoding="utf-8", errors="strict", check=True)
    found = []
    for line in result.stdout.splitlines():
        if "ks3://" in line and line.rstrip().endswith(".parquet"):
            found.append(line[line.index("ks3://"):].split()[0])
    if found:
        return sorted(set(found))
    # List chunk directories then files inside each.
    dirs = subprocess.run(
        [str(tool), "-c", str(config), "ls", uri.rstrip("/") + "/", "-d", "-L", "EN",
         "--loglevel=off"],
        capture_output=True, encoding="utf-8", errors="strict", check=True)
    files = []
    for line in dirs.stdout.splitlines():
        path = line.strip()
        if path.startswith("ks3://") and path.endswith("/"):
            files.extend(_ks3_list_parquet(tool, config, path))
    return sorted(set(files))


def download_episode_tables(source: str, tool: Path, config: Path, work: Path) -> pa.Table:
    root = source.rstrip("/") + "/"
    files = _ks3_list_parquet(tool, config, root + "meta/episodes/")
    if not files:
        raise ValueError(f"No episode parquet files under {root}meta/episodes/")
    work.mkdir(parents=True, exist_ok=True)
    tables = []
    for index, uri in enumerate(files):
        local = work / f"episodes_{index:03d}.parquet"
        subprocess.run(
            [str(tool), "-c", str(config), "cp", uri, str(local), "--loglevel=off"],
            check=True, capture_output=True)
        tables.append(pq.read_table(local))
    return pa.concat_tables(tables)


def discover(source: str, tool: Path, config: Path) -> list[str]:
    with tempfile.TemporaryDirectory(prefix="mayi_inventory_") as temporary:
        table = download_episode_tables(source, tool, config, Path(temporary))
        indices = sorted({int(value) for value in table.column("episode_index").to_pylist()})
    if not indices:
        raise ValueError("No episode_index values found in Mayi meta/episodes")
    return [f"{SHARD_PREFIX}episode_{index:07d}/" for index in indices]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--ks3-tool", type=Path,
                        default=Path.home() / ".config/ks3/ks3util")
    parser.add_argument("--ks3-config", type=Path,
                        default=Path.home() / ".config/ks3/config")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=100)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    if list(args.output_dir.glob("batch_*.csv")) or (args.output_dir / "inventory.json").exists():
        parser.error("Output already contains an inventory; use a new directory")
    sessions = discover(args.source, args.ks3_tool, args.ks3_config)
    batches = write_batches(args.output_dir, sessions, args.batch_size,
                            {"source": args.source.rstrip("/") + "/",
                             "unit": "mayi episode shard",
                             "annotate_camera": "observation.images.main"})
    print(f"Saved {len(sessions)} episodes in {len(batches)} batches -> {args.output_dir}")


if __name__ == "__main__":
    main()
