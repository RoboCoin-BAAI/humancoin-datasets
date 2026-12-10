"""Download one qiyuxiyin batch of delivered datasets.

Each CSV row is one dataset. A retained unit is a directory of
``dataset.tar.part-*`` files and is stored as ``{batch}/{unit_id}/``. A reused
pilot is one ``.tar`` and is stored as ``{batch}/{session}/{session}.tar``.
"""

import argparse
import csv
import json
from pathlib import Path
import shutil
import tempfile
from urllib.parse import urlsplit

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.downloader import KS3Downloader, RECEIPT
from humancoin_datasets.download_data.gigaai.inventory import default_config, default_tool
from humancoin_datasets.download_data.qiyuxiyin.inventory import SOURCE, local_directory_name
from humancoin_datasets.upload_data.ks3 import KS3, prefix


def read_clip_batch(batch_csv):
    """Read a qiyuxiyin CSV and keep one local folder per dataset."""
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
                or parsed.query or parsed.fragment or "\\" in source or "\x00" in source
                or any(part in ("", ".", "..") for part in parts)):
            raise ValueError(f"Invalid KS3 path on CSV row {row_number}: {source}")
        if source.endswith("/"):
            source = source.rstrip("/") + "/"
        elif not source.endswith(".tar"):
            raise ValueError(f"CSV row {row_number} is not a dataset directory or pilot tar: {source}")
        name = local_directory_name(source)
        if name is None:
            raise ValueError(f"CSV row {row_number} is not a qiyuxiyin dataset: {source}")
        if name in destinations:
            raise ValueError(
                f"Duplicate dataset on CSV row {row_number}: {name} "
                f"({destinations[name]} and {source})"
            )
        destinations[name] = source
        paths.append(source)
    if not paths:
        raise ValueError("CSV contains no paths to download")
    return paths


def require_archive_parts(path):
    """A unit download is complete when its tar parts are numbered from part-000.

    When ``.ks3_download.json`` exists, every recorded ``dataset.tar.part-*`` must
    be present at the recorded size. Missing directories raise ``RuntimeError`` so
    pipeline reuse checks can fall through to a fresh download.
    """
    path = Path(path)
    if path.is_symlink() or not path.is_dir():
        raise RuntimeError(f"Dataset archive parts are missing or not numbered from part-000: {path}")
    receipt = path / RECEIPT
    if receipt.is_file():
        files = json.loads(receipt.read_text(encoding="utf-8")).get("files") or {}
        names = sorted(name for name in files if name.startswith("dataset.tar.part-"))
        expected = [f"dataset.tar.part-{index:03d}" for index in range(len(names))]
        if not names or names != expected:
            raise RuntimeError(f"Dataset archive parts are missing or not numbered from part-000: {path}")
        for name in names:
            item = path / name
            if not item.is_file() or item.stat().st_size != files[name] or item.stat().st_size <= 0:
                raise RuntimeError(
                    f"Dataset archive parts are missing or not numbered from part-000: {path}")
        return
    names = sorted(item.name for item in path.iterdir()
                   if item.is_file() and item.name.startswith("dataset.tar.part-"))
    expected = [f"dataset.tar.part-{index:03d}" for index in range(len(names))]
    if not names or names != expected or any((path / name).stat().st_size <= 0 for name in names):
        raise RuntimeError(f"Dataset archive parts are missing or not numbered from part-000: {path}")


def download_pilot(source, directory, client):
    """Download one pilot tar into ``{directory}/{session}/``."""
    name = local_directory_name(source)
    filename = source.rsplit("/", 1)[-1]
    if name is None or not source.endswith(".tar"):
        raise ValueError(f"Not a qiyuxiyin pilot tar: {source}")
    matches = [item for item in client.objects(source) if item["uri"] == source]
    if len(matches) != 1 or matches[0]["size"] <= 0:
        raise RuntimeError(f"Pilot tar not found: {source}")
    target = Path(directory) / name / filename
    before = target.stat().st_mtime_ns if target.is_file() else None
    client.download(dict(matches[0], source_uri=source), target)
    if not target.is_file() or target.stat().st_size != matches[0]["size"]:
        raise RuntimeError(f"Pilot size mismatch: {target}")
    reused = before is not None and target.stat().st_mtime_ns == before
    return target, reused


def download_dataset(source, downloader, client):
    """Download one unit directory or one pilot tar."""
    if source.endswith(".tar"):
        return download_pilot(source, downloader.output_root, client)
    name = local_directory_name(source)
    if name is None:
        raise ValueError(f"Not a qiyuxiyin dataset directory: {source}")
    destination = Path(downloader.output_root) / name
    # Incomplete local units must be removed; the shared downloader refuses reuse
    # without replacing the directory.
    if destination.exists():
        try:
            require_archive_parts(destination)
        except RuntimeError:
            if destination.is_symlink() or not destination.is_dir():
                raise
            shutil.rmtree(destination)
    result = downloader.download(source)
    require_archive_parts(result.path)
    return result.path, result.reused


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--batch-id", required=True, type=batch_name)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ks3-tool", type=Path, default=default_tool())
    parser.add_argument("--ks3-config", type=Path, default=default_config())
    parser.add_argument("--jobs", type=int, default=64)
    args = parser.parse_args(argv)
    if not 1 <= args.jobs <= 10000:
        parser.error("--jobs must be between 1 and 10000")
    root = prefix(args.source)
    output = args.output_dir.expanduser().resolve()
    downloader = KS3Downloader(output / args.batch_id, args.ks3_tool, args.ks3_config, args.jobs)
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
            target, reused = download_dataset(source, downloader, client)
            print(f"{'Reused' if reused else 'Downloaded'} {target}", flush=True)
        except (OSError, RuntimeError) as error:
            failed += 1
            print(f"Failed: {error}", flush=True)
    print(f"Finished: {len(paths) - failed} succeeded, {failed} failed", flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
