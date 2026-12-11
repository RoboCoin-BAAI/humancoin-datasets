"""Download Mayi episodes one at a time.

A batch CSV only lists logical ids such as ``episode_0000000``. The files for
that episode live on the shared LeRobot dataset root (parquet + raw videos)
plus the 2026-12-10 supplement (``rectified_sbs.mp4`` / ``rect_calib.json`` /
``video_info.json`` under ``supplement_20261210/``).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from pathlib import Path

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.base.run import read_batch
from humancoin_datasets.upload_data.ks3 import KS3, prefix


EPISODE = re.compile(r"episode_[0-9]{7}")
SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/mayi/"
VIDEO_KEYS = ("observation.images.main", "observation.images.head_right")
# Shared once into source_cache; ensure_source_file skips when already present.
SHARED_META = (
    "meta/info.json",
    "meta/camera_models.json",
    "supplement_20261210/index.csv",
)
SUPPLEMENT_PREFIX = "supplement_20261210"
SUPPLEMENT_FILES = ("rectified_sbs.mp4", "rect_calib.json", "video_info.json")


def episode_index_from_uri(uri: str) -> int:
    name = uri.rstrip("/").rsplit("/", 1)[-1]
    if not EPISODE.fullmatch(name):
        raise ValueError(f"Expected Mayi episode id ending in episode_NNNNNNN: {uri}")
    return int(name.rsplit("_", 1)[-1])


def ks3_cp(tool: Path, config: Path, source: str, destination: Path, jobs: int):
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(tool), "-c", str(config), "cp", source, str(destination),
         "-f", "-j", str(jobs), "--loglevel=off"],
        check=True, capture_output=True)


def ensure_source_file(args, relative: str) -> Path:
    local = args.source_cache / relative
    remote = args.dataset_source.rstrip("/") + "/" + relative
    if local.is_file() and local.stat().st_size > 0:
        return local
    print(f"  get {relative}", flush=True)
    ks3_cp(args.ks3_tool, args.ks3_config, remote, local, args.jobs)
    if not local.is_file() or local.stat().st_size <= 0:
        raise RuntimeError(f"Download failed: {remote}")
    client = KS3(args.ks3_tool, args.ks3_config)
    matches = [item for item in client.objects(remote) if item["uri"] == remote]
    if len(matches) != 1 or matches[0]["size"] != local.stat().st_size:
        raise RuntimeError(f"Downloaded size mismatch: {remote}")
    return local


def load_episode_row(args, episode_index: int) -> dict:
    import pyarrow.parquet as pq

    root = args.source_cache / "meta" / "episodes"
    files = sorted(root.glob("chunk-*/file-*.parquet"))
    if not files:
        ensure_source_file(args, "meta/info.json")
        for chunk in ("chunk-000", "chunk-001"):
            try:
                ensure_source_file(args, f"meta/episodes/{chunk}/file-000.parquet")
            except Exception:
                continue
        files = sorted(root.glob("chunk-*/file-*.parquet"))
    for path in files:
        table = pq.read_table(path)
        indices = table.column("episode_index").to_pylist()
        for row in range(table.num_rows):
            if int(indices[row]) == int(episode_index):
                return {name: table.column(name)[row].as_py() for name in table.column_names}
    raise ValueError(f"episode_index={episode_index} not found in Mayi episode tables")


def load_supplement_index(args) -> dict[int, dict]:
    path = ensure_source_file(args, f"{SUPPLEMENT_PREFIX}/index.csv")
    by_episode = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            episode_index = int(row["episode_index"])
            by_episode[episode_index] = row
    if not by_episode:
        raise ValueError(f"Empty supplement index: {path}")
    return by_episode


def supplement_relative_dir(row: dict) -> str:
    directory = (row.get("ks3_dir") or "").rstrip("/")
    if not directory:
        raise ValueError("supplement index row missing ks3_dir")
    name = directory.rsplit("/", 1)[-1]
    if not name.startswith("episode_"):
        raise ValueError(f"Unexpected supplement directory name: {name}")
    return f"{SUPPLEMENT_PREFIX}/{name}"


def episode_files(row: dict, *, include_raw_videos: bool) -> list[str]:
    """Parquet state is always required; raw videos are optional when SBS exists."""
    needed = [
        f"data/chunk-{int(row['data/chunk_index']):03d}/file-{int(row['data/file_index']):03d}.parquet",
    ]
    if include_raw_videos:
        for key in VIDEO_KEYS:
            needed.append(
                f"videos/{key}/chunk-{int(row[f'videos/{key}/chunk_index']):03d}/"
                f"file-{int(row[f'videos/{key}/file_index']):03d}.mp4")
    return needed


def download_episode_files(args, episode_index: int, raw: Path):
    """Fetch the shards for one episode into the shared cache and write a receipt.

    Layout matches other vendors' batch/episode receipt path:
    ``<output-dir>/<batch_id>/episode_NNNNNNN/``, while bytes live in
    ``source_cache`` (shared LeRobot mirror). Shared meta such as
    ``camera_models.json`` and ``supplement_20261210/index.csv`` are fetched
    once and reused. Supplement rectified assets are required.
    """
    shared = {}
    for relative in SHARED_META:
        path = ensure_source_file(args, relative)
        shared[relative] = path.stat().st_size
    row = load_episode_row(args, episode_index)
    sizes = dict(shared)

    supplement_index = load_supplement_index(args)
    if int(episode_index) not in supplement_index:
        raise ValueError(f"episode_index={episode_index} missing from {SUPPLEMENT_PREFIX}/index.csv")
    supplement_row = supplement_index[int(episode_index)]
    supplement_dir = supplement_relative_dir(supplement_row)
    for name in SUPPLEMENT_FILES:
        relative = f"{supplement_dir}/{name}"
        path = ensure_source_file(args, relative)
        sizes[relative] = path.stat().st_size

    include_raw_videos = bool(getattr(args, "download_raw_videos", False))
    for relative in episode_files(row, include_raw_videos=include_raw_videos):
        path = ensure_source_file(args, relative)
        sizes[relative] = path.stat().st_size

    raw.mkdir(parents=True, exist_ok=True)
    receipt = dict(
        source=args.dataset_source.rstrip("/") + "/",
        episode_index=int(episode_index),
        files=sizes,
        source_cache=str(args.source_cache),
        supplement_dir=supplement_dir,
        supplement_uuid=supplement_row.get("uuid"),
    )
    (raw / ".ks3_download.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    (raw / "SOURCE_CACHE").write_text(str(args.source_cache) + "\n", encoding="utf-8")
    return receipt


def _episode_indices(args) -> list[int]:
    if args.episode is not None and args.batch_id is None:
        return [args.episode]
    csv_path = args.csv
    if csv_path is None:
        csv_path = args.output_dir / "batches" / (args.batch_id + ".csv")
    csv_path = csv_path.expanduser().resolve()
    if not csv_path.is_file():
        raise ValueError(f"Batch CSV not found: {csv_path}")
    indices = [episode_index_from_uri(uri) for uri in read_batch(csv_path)]
    if args.episode is not None:
        if args.episode not in indices:
            raise ValueError(f"episode {args.episode} is not in {csv_path}")
        indices = [args.episode]
    if args.limit is not None:
        indices = indices[:args.limit]
    return indices


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", type=batch_name,
                        help="Read episode ids from this batch CSV")
    parser.add_argument("--csv", type=Path, help="Local batch CSV (default: <output-dir>/batches/<batch-id>.csv)")
    parser.add_argument("--episode", type=int, help="Download only this episode_index")
    parser.add_argument("--limit", type=int, help="Download only the first N episodes of the batch")
    parser.add_argument("--dataset-source", default=SOURCE, help="Mayi LeRobot dataset root on KS3")
    parser.add_argument("--output-dir", type=Path, default=Path.home() / "data/mayi",
                        help="Receipt root. Each episode writes <output-dir>/<batch-id>/episode_NNNNNNN/")
    parser.add_argument("--source-cache", type=Path, default=Path.home() / "data/mayi/source",
                        help="Shared local mirror of dataset files")
    parser.add_argument("--ks3-tool", type=Path, default=Path.home() / ".config/ks3/ks3util")
    parser.add_argument("--ks3-config", type=Path, default=Path.home() / ".config/ks3/config")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument(
        "--download-raw-videos", action="store_true",
        help="Also download observation.images.main/head_right (default: skip; use supplement SBS)")
    args = parser.parse_args(argv)
    if args.batch_id is None and args.episode is None:
        parser.error("Pass --batch-id, --episode, or both")
    if args.episode is not None and args.episode < 0:
        parser.error("--episode must be >= 0")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not 1 <= args.jobs <= 10000:
        parser.error("--jobs must be between 1 and 10000")
    args.output_dir = args.output_dir.expanduser().resolve()
    args.source_cache = args.source_cache.expanduser().resolve()
    args.dataset_source = prefix(args.dataset_source)
    indices = _episode_indices(args)
    batch_dir_name = args.batch_id or "episodes"
    failed = 0
    for number, episode_index in enumerate(indices, 1):
        name = f"episode_{episode_index:07d}"
        raw = args.output_dir / batch_dir_name / name
        print(f"[{number}/{len(indices)}] {name}", flush=True)
        try:
            receipt = download_episode_files(args, episode_index, raw)
        except Exception as error:
            failed += 1
            print(f"Failed {name}: {error}", flush=True)
            continue
        print(f"Downloaded {name}: {len(receipt['files'])} files -> {args.source_cache}", flush=True)
    print(f"Finished: {len(indices) - failed} succeeded, {failed} failed", flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
