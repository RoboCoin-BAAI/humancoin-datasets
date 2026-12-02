"""Download Maiqingzhineng clips together with their side-by-side videos.

Each CSV row is one ``stereo_1920x1200-*`` directory. The matching
``stereo_3840x1200-*.mp4`` sits beside that directory in the same session, so
``stereo_1920x1200-0`` brings ``stereo_3840x1200-0.mp4``. The clip is stored as
``{session}_{clip}`` and the video is placed inside that folder.
"""

import argparse
from pathlib import Path
import tempfile

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.base.run import read_batch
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


def download_clip(source, downloader, client):
    """Download one clip directory and its paired side-by-side mp4."""
    name = local_directory_name(source)
    video_uri = side_by_side_uri(source)
    if name is None or video_uri is None:
        raise ValueError(f"Not a Maiqingzhineng stereo clip: {source}")
    video_name = side_by_side_name(source.rstrip("/").split("/")[-1])
    result = downloader.download(source, name=name)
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
    from humancoin_datasets.download_data.downloader import KS3Downloader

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
        paths = read_batch(downloaded, local_directory_name)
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
