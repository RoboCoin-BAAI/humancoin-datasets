"""Download the converter inputs of wuxihuazhi episodes.

Each CSV row is one ``cloud-packages/{task}/{artifact}/episode_XXXXXX/``
directory. Only the files the converter reads are fetched, into
``{output}/{batch}/{task}_episode_XXXXXX/`` with the relative layout kept;
``tracking.mp4``, ``ctrl.mp4``, ``rgb_preview.mp4`` and the other supplier
files (about 58% of the bytes) are skipped. ``audio.m4a`` and its timing file
are fetched when present.
"""

import argparse
import csv
from pathlib import Path
import tempfile
from urllib.parse import urlsplit

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.wuxihuazhi.inventory import (
    REQUIRED_FILES, SOURCE, default_config, default_tool, local_directory_name)
from humancoin_datasets.upload_data.ks3 import prefix
from humancoin_datasets.upload_data.wuxihuazhi.ks3 import WuxihuazhiKS3 as KS3

OPTIONAL_FILES = ("audio.m4a", "derived/audio_timing.json")


def read_episode_batch(batch_csv):
    """Read a wuxihuazhi batch CSV of episode directory URIs."""
    with Path(batch_csv).open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))
    if not rows or rows[0] != ["目标路径"]:
        raise ValueError("CSV must have a single '目标路径' header")
    paths, names = [], {}
    for row_number, row in enumerate(rows[1:], start=2):
        if not row or (len(row) == 1 and not row[0].strip()):
            continue
        if len(row) != 1:
            raise ValueError(f"CSV row {row_number} must contain exactly one path")
        source = row[0].strip()
        parsed = urlsplit(source)
        parts = parsed.path.strip("/").split("/")
        if (parsed.scheme != "ks3" or not parsed.netloc or parsed.query or parsed.fragment
                or not source.endswith("/") or "\\" in source or "\x00" in source
                or any(part in ("", ".", "..") for part in parts)):
            raise ValueError(f"Invalid KS3 episode directory on CSV row {row_number}: {source}")
        name = local_directory_name(source)
        if name is None:
            raise ValueError(f"CSV row {row_number} is not a wuxihuazhi episode: {source}")
        if name in names:
            raise ValueError(f"Duplicate episode on CSV row {row_number}: {name} ({names[name]} and {source})")
        names[name] = source
        paths.append(source)
    if not paths:
        raise ValueError("CSV contains no paths to download")
    return paths


def episode_files(source, listing):
    """Pick the converter inputs from an episode listing; every required file must be non-empty."""
    source = prefix(source)
    found = {item["uri"][len(source):]: item for item in listing if item["uri"].startswith(source)}
    missing = [name for name in REQUIRED_FILES if found.get(name, {}).get("size", 0) <= 0]
    if missing:
        raise RuntimeError(f"Episode {source} is missing or has empty {missing}")
    names = list(REQUIRED_FILES) + [name for name in OPTIONAL_FILES if name in found]
    empty = [name for name in names if found[name]["size"] <= 0]
    if empty:
        raise RuntimeError(f"Episode {source} has empty {empty}")
    return [dict(found[name], source_uri=found[name]["uri"], relative=name) for name in names]


def download_episode(source, directory, client):
    """Download one episode's converter inputs; files already matching are kept."""
    name = local_directory_name(source)
    if name is None:
        raise ValueError(f"Not a wuxihuazhi episode: {source}")
    target = Path(directory) / name
    items = episode_files(source, client.objects(prefix(source)))
    for item in items:
        client.download(item, target / item["relative"])
    return target, sum(item["size"] for item in items)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--batch-id", required=True, type=batch_name)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ks3-tool", type=Path, default=default_tool())
    parser.add_argument("--ks3-config", type=Path, default=default_config())
    args = parser.parse_args(argv)
    output = args.output_dir.expanduser().resolve()
    csv_directory = output / "batch_csv"
    csv_directory.mkdir(parents=True, exist_ok=True)
    client = KS3(args.ks3_tool, args.ks3_config)
    uri = prefix(args.source) + "batch_csv/" + args.batch_id + ".csv"
    with tempfile.TemporaryDirectory(dir=csv_directory) as temporary:
        downloaded = Path(temporary) / (args.batch_id + ".csv")
        client.copy(uri, str(downloaded))
        matches = [item for item in client.objects(uri) if item["uri"] == uri]
        if len(matches) != 1 or matches[0]["size"] != downloaded.stat().st_size:
            raise RuntimeError("Downloaded CSV size verification failed")
        paths = read_episode_batch(downloaded)
        downloaded.replace(csv_directory / downloaded.name)
    failed = 0
    for index, source in enumerate(paths, 1):
        print(f"[{index}/{len(paths)}] {source}", flush=True)
        try:
            target, size = download_episode(source, output / args.batch_id, client)
            print(f"Downloaded {target} ({size / 1e6:.1f} MB)", flush=True)
        except (OSError, RuntimeError) as error:
            failed += 1
            print(f"Failed: {error}", flush=True)
    print(f"Finished: {len(paths) - failed} succeeded, {failed} failed", flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
