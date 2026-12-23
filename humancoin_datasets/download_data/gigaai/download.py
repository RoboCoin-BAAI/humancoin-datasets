"""Download one GigaAI batch of clip files.

Each CSV row is one ``{recording}_{window}.mcap``. The file is stored flat as
``{output}/{batch}/{stem}.mcap`` so a later conversion can read the batch
directory directly.
"""

import argparse
import csv
from pathlib import Path
import tempfile
from urllib.parse import urlsplit

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.gigaai.inventory import (
    SOURCE, default_config, default_tool, local_directory_name)
from humancoin_datasets.upload_data.ks3 import KS3, prefix


def read_clip_batch(batch_csv):
    """Read a GigaAI CSV and keep one mcap URI per clip."""
    with Path(batch_csv).open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))
    if not rows or rows[0] != ["目标路径"]:
        raise ValueError("CSV must have a single '目标路径' header")
    paths = []
    destinations = {}
    for row_number, row in enumerate(rows[1:], start=2):
        if not row or (len(row) == 1 and not row[0].strip()):
            continue
        if len(row) != 1:
            raise ValueError(f"CSV row {row_number} must contain exactly one path")
        source = row[0].strip()
        parsed = urlsplit(source)
        parts = parsed.path.strip("/").split("/")
        if (parsed.scheme != "ks3" or not parsed.netloc or not parsed.path.strip("/")
                or parsed.query or parsed.fragment or source.endswith("/")
                or "\\" in source or "\x00" in source
                or any(part in ("", ".", "..") for part in parts)):
            raise ValueError(f"Invalid KS3 path on CSV row {row_number}: {source}")
        name = local_directory_name(source)
        if name is None:
            raise ValueError(f"CSV row {row_number} is not a GigaAI clip: {source}")
        if name in destinations:
            raise ValueError(
                f"Duplicate clip on CSV row {row_number}: {name} "
                f"({destinations[name]} and {source})"
            )
        destinations[name] = source
        paths.append(source)
    if not paths:
        raise ValueError("CSV contains no paths to download")
    return paths


def download_clip(source, directory, client):
    """Download one mcap and keep it when the existing file already matches."""
    name = local_directory_name(source)
    if name is None or source.endswith("/"):
        raise ValueError(f"Not a GigaAI clip: {source}")
    matches = [item for item in client.objects(source) if item["uri"] == source]
    if len(matches) != 1 or matches[0]["size"] <= 0:
        raise RuntimeError(f"Clip not found: {source}")
    item = dict(matches[0], source_uri=source)
    target = Path(directory) / f"{name}.mcap"
    before = target.stat().st_mtime_ns if target.is_file() else None
    client.download(item, target)
    if not target.is_file() or target.stat().st_size != item["size"]:
        raise RuntimeError(f"Clip size mismatch: {target}")
    reused = before is not None and target.stat().st_mtime_ns == before
    return target, reused


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--batch-id", required=True, type=batch_name)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ks3-tool", type=Path, default=default_tool())
    parser.add_argument("--ks3-config", type=Path, default=default_config())
    args = parser.parse_args(argv)
    root = prefix(args.source)
    output = args.output_dir.expanduser().resolve()
    batch_dir = output / args.batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)
    csv_directory = output / "batch_csv"
    csv_directory.mkdir(parents=True, exist_ok=True)
    client = KS3(args.ks3_tool, args.ks3_config)
    uri = root + "batch_csv/" + args.batch_id + ".csv"
    with tempfile.TemporaryDirectory(dir=csv_directory) as temporary:
        downloaded = Path(temporary) / (args.batch_id + ".csv")
        print(f"Fetching {uri}", flush=True)
        client.copy(uri, str(downloaded))
        matches = [item for item in client.objects(uri) if item["uri"] == uri]
        if len(matches) != 1 or matches[0]["size"] != downloaded.stat().st_size:
            raise RuntimeError("Downloaded CSV size verification failed")
        paths = read_clip_batch(downloaded)
        downloaded.replace(csv_directory / downloaded.name)
    failed = 0
    for index, source in enumerate(paths, 1):
        print(f"[{index}/{len(paths)}] {source}", flush=True)
        try:
            target, reused = download_clip(source, batch_dir, client)
            print(f"{'Reused' if reused else 'Downloaded'} {target}", flush=True)
        except (OSError, RuntimeError) as error:
            failed += 1
            print(f"Failed: {error}", flush=True)
    print(f"Finished: {len(paths) - failed} succeeded, {failed} failed", flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
