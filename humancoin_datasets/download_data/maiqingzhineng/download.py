"""Download Maiqingzhineng clips together with their side-by-side videos.

Each CSV row is one ``stereo_1920x1200-*`` directory. The matching
``stereo_3840x1200-*.mp4`` sits beside that directory in the same session, so
``stereo_1920x1200-0`` brings ``stereo_3840x1200-0.mp4``. The clip is stored as
``{session}_{clip}`` and the video is placed inside that folder.

The shared batch reader rejects rows that share a final path segment. Maiqing
clips do that, so this module reads the CSV itself and publishes each clip
under ``{session}_{clip}`` by calling the shared downloader's locked transfer.
"""

import argparse
import csv
import fcntl
from pathlib import Path
import tempfile
from urllib.parse import urlsplit

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.downloader import (
    KS3Downloader, DownloadError, session_source)
from humancoin_datasets.download_data.maiqingzhineng.inventory import (
    local_directory_name, side_by_side_name, side_by_side_uri)
from humancoin_datasets.upload_data.ks3 import KS3, prefix


SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/maiqingzhineng/"


def default_tool():
    server = Path("/opt/ks3/ks3util-2.18")
    return server if server.is_file() else Path.home() / "Documents/ks3_internal/ks3util-2.18"


def default_config():
    server = Path("/opt/ks3/ks3util-config-team")
    return server if server.is_file() else Path.home() / "Documents/ks3_internal/ks3util-config-pwm"


def read_clip_batch(batch_csv):
    """Read a Maiqing CSV and keep one local folder per ``{session}_{clip}``."""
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
        source = source.rstrip("/") + "/"
        name = local_directory_name(source)
        if name is None:
            raise ValueError(f"CSV row {row_number} is not a Maiqingzhineng stereo clip: {source}")
        if name in destinations:
            raise ValueError(
                f"Duplicate clip directory on CSV row {row_number}: {name} "
                f"({destinations[name]} and {source})"
            )
        destinations[name] = source
        paths.append(source)
    if not paths:
        raise ValueError("CSV contains no paths to download")
    return paths


def download_named(downloader, source, name):
    """Publish ``source`` as ``output_root/name`` using the shared locked transfer."""
    source, _default_name = session_source(source)
    if (name != Path(name).name or name in {".", "..", ".downloads", ".locks"}
            or "/" in name or "\\" in name or "\x00" in name):
        raise DownloadError("Local directory name must be one path component")
    locks = downloader.output_root / ".locks"
    locks.mkdir(exist_ok=True)
    with (locks / (name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return downloader._download_locked(source, name)


def download_clip(source, downloader, client):
    """Download one clip directory and its paired side-by-side mp4."""
    name = local_directory_name(source)
    video_uri = side_by_side_uri(source)
    if name is None or video_uri is None:
        raise ValueError(f"Not a Maiqingzhineng stereo clip: {source}")
    video_name = side_by_side_name(source.rstrip("/").split("/")[-1])
    result = download_named(downloader, source, name)
    matches = [item for item in client.objects(video_uri) if item["uri"] == video_uri]
    if len(matches) != 1:
        raise RuntimeError(f"Side-by-side video not found: {video_uri}")
    item = dict(matches[0], source_uri=video_uri)
    client.download(item, result.path / video_name)
    return result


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
            result = download_clip(source, downloader, client)
            print(f"{'Reused' if result.reused else 'Downloaded'} {result.path}", flush=True)
        except (OSError, RuntimeError) as error:
            failed += 1
            print(f"Failed: {error}", flush=True)
    print(f"Finished: {len(paths) - failed} succeeded, {failed} failed", flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
