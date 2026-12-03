"""Download selected aiouszhineng episode directories from KS3."""

import argparse
from pathlib import Path
import re
import sys

from humancoin_datasets.download_data.downloader import DownloadError, KS3Downloader

SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/aiouzhineng/"
EPISODE = re.compile(
    r"episode_[0-9]{5}_[0-9]{4}_[0-9]{2}_[0-9]{2}_[0-9]{2}_[0-9]{2}_[0-9]{2}"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", action="append", required=True, help="Episode directory name")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ks3-tool", required=True, type=Path)
    parser.add_argument("--ks3-config", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    episodes = []
    for episode in args.episode:
        if not EPISODE.fullmatch(episode):
            parser.error(f"Invalid episode name: {episode}")
        episodes.append(episode)

    try:
        downloader = KS3Downloader(args.output_dir, args.ks3_tool, args.ks3_config, args.jobs)
    except DownloadError as exc:
        parser.error(str(exc))

    failed = 0
    for index, episode in enumerate(episodes, start=1):
        source = f"{SOURCE}{episode}/"
        print(f"[{index}/{len(episodes)}] {source}", flush=True)
        try:
            result = downloader.download(source)
        except DownloadError as exc:
            failed += 1
            print(f"Download failed: {exc}", file=sys.stderr, flush=True)
            continue
        state = "reused" if result.reused else "downloaded"
        print(f"{state} {result.path}", flush=True)
    print(f"Finished: {len(episodes) - failed} succeeded, {failed} failed.", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
