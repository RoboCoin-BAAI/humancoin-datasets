"""Plan GigaAI clip files into 100-clip download CSVs.

A recording is one UUID directory under the GigaAI root. A clip is one
``{recording}_{start}-{end}.mcap`` inside that directory. ``docs`` is the
supplier delivery note, and ``batch_csv`` and ``gigaai_humancoin`` sit beside
the recordings after inventory and publication, so those three are skipped.
An empty recording is recorded and skipped. Any other directory or file stops
the inventory.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess

from humancoin_datasets.download_data.jianzhi.inventory import write_batches


SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/gigaai/"
DESTINATION = SOURCE + "gigaai_humancoin/"
RECORDING_NAME = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z")
CLIP_NAME = re.compile(
    r"(?P<recording>[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"
    r"_(?P<window>\d{4}-\d{4})\.mcap\Z")
SKIPPED_DIRECTORIES = {"batch_csv", "docs", "gigaai_humancoin"}


def default_tool():
    server = Path("/opt/ks3/ks3util-2.18")
    return server if server.is_file() else Path.home() / "Documents/ks3_internal/ks3util-2.18"


def default_config():
    server = Path("/opt/ks3/ks3util-config-team")
    return server if server.is_file() else Path.home() / "Documents/ks3_internal/ks3util-config-pwm"


def local_directory_name(uri):
    """Local folder is the mcap stem. Stems include the recording id, so they are unique."""
    name = uri.rstrip("/").rsplit("/", 1)[-1]
    if CLIP_NAME.fullmatch(name):
        return name[:-len(".mcap")]
    return None


def _prefix(uri):
    return uri.rstrip("/") + "/"


def recording_directories(source, text):
    """Split a root directory listing into recordings and pipeline directories."""
    source = _prefix(source)
    recordings, skipped, unexpected = set(), [], []
    for line in text.splitlines():
        uri = line.strip()
        if not uri.startswith(source) or not uri.endswith("/") or uri == source:
            continue
        name = uri[len(source):-1]
        if "/" in name or not name:
            unexpected.append(uri)
        elif name in SKIPPED_DIRECTORIES:
            skipped.append(uri)
        elif RECORDING_NAME.fullmatch(name):
            recordings.add(uri)
        else:
            unexpected.append(uri)
    if unexpected:
        sample = ", ".join(sorted(unexpected)[:5])
        raise ValueError("Unexpected directories under GigaAI root: " + sample)
    if not recordings:
        raise ValueError("No GigaAI recording directories found")
    return sorted(recordings), sorted(skipped)


def object_rows(prefix, text):
    """Return ``(uri, size)`` for objects whose URI starts at ``prefix``."""
    prefix = _prefix(prefix)
    rows = []
    for line in text.splitlines():
        offset = line.find(prefix)
        if offset < 0:
            continue
        fields = line[:offset].split()
        if len(fields) < 3:
            continue
        rows.append((line[offset:].rstrip(), int(fields[-3])))
    return rows


def clips_in_recording(recording, text):
    """Mcap clips directly inside one recording. The directory marker is ignored."""
    recording = _prefix(recording)
    recording_id = recording.rstrip("/").rsplit("/", 1)[-1]
    if not RECORDING_NAME.fullmatch(recording_id):
        raise ValueError(f"Not a GigaAI recording: {recording}")
    clips = set()
    for uri, size in object_rows(recording, text):
        if uri == recording:
            continue
        name = uri[len(recording):]
        match = CLIP_NAME.fullmatch(name)
        if "/" in name or uri.endswith("/") or match is None or match.group("recording") != recording_id:
            raise ValueError(f"Unexpected object under recording {recording_id}: {uri}")
        if size <= 0:
            raise ValueError(f"Empty clip: {uri}")
        clips.add(uri)
    return sorted(clips)


def _run(tool, config, arguments):
    result = subprocess.run(
        [str(tool), "-c", str(config), *arguments, "--loglevel=off"],
        capture_output=True, encoding="utf-8", errors="strict", check=True)
    return result.stdout


def discover(source, tool, config, workers=8):
    source = _prefix(source)
    recordings, skipped = recording_directories(
        source, _run(tool, config, ["ls", source, "-d", "-L", "EN"]))
    clips, empty = [], []

    def listed(recording):
        return recording, _run(tool, config, ["ls", recording, "-L", "EN"])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (recording, text) in enumerate(pool.map(listed, recordings), start=1):
            found = clips_in_recording(recording, text)
            if found:
                clips.extend(found)
            else:
                empty.append(recording)
            if index == 1 or index % 100 == 0 or index == len(recordings):
                print(f"Scanned {index} recordings; {len(clips)} clips; "
                      f"{len(empty)} empty", flush=True)
    if not clips:
        raise ValueError("No GigaAI clips found")
    return sorted(clips), skipped, sorted(empty)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--ks3-tool", type=Path, default=default_tool())
    parser.add_argument("--ks3-config", type=Path, default=default_config())
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 1:
        parser.error("batch-size and workers must be positive")
    if list(args.output_dir.glob("batch_*.csv")) or (args.output_dir / "inventory.json").exists():
        parser.error("Output already contains an inventory; use a new directory")
    clips, skipped, empty = discover(args.source, args.ks3_tool, args.ks3_config, args.workers)
    batches = write_batches(args.output_dir, clips, args.batch_size, {
        "source": _prefix(args.source),
        "unit": "gigaai clip mcap",
        "skipped_directories": skipped,
        "recordings_without_clips": empty,
    })
    print(f"Saved {len(clips)} clips in {len(batches)} batches -> {args.output_dir}")
    if skipped:
        print(f"Skipped {len(skipped)} pipeline directories")
    if empty:
        print(f"Skipped {len(empty)} recordings without clips")


if __name__ == "__main__":
    main()
