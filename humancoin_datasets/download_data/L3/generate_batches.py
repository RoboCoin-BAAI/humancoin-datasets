"""Generate date-filtered EGOL3 batch CSVs and optionally upload them."""

import argparse
import csv
from datetime import date
from pathlib import Path
import re

from humancoin_datasets.download_data.base.run import read_batch
from humancoin_datasets.upload_data.ks3 import KS3, prefix


SOURCE = "ks3://baai-eai-datasets/data/EGOL3/"
SESSION = re.compile(
    re.escape(SOURCE)
    + r"L3-(?:001|002|003)-(\d{4}-\d{2}-\d{2})-(\d{2}-\d{2}-\d{2})/"
)


def generate(args, client):
    sessions = {}
    for line in client._run(["ls", SOURCE, "-d"]).splitlines():
        uri = line.strip()
        match = SESSION.fullmatch(uri)
        if match is None:
            continue
        day, time = match.groups()
        if args.start_date.isoformat() <= day <= args.end_date.isoformat():
            sessions[uri] = (day, time)

    ordered = sorted(sessions, key=lambda uri: (*sessions[uri], uri))
    if not ordered:
        raise ValueError("No standard EGOL3 sessions matched the date range")

    latest_batch = 0
    for old_csv in sorted(args.output_dir.glob("*.csv")):
        match = re.fullmatch(r"batch_([0-9]+)\.csv", old_csv.name)
        if match:
            latest_batch = max(latest_batch, int(match[1]))
        for uri in read_batch(old_csv):
            if uri in sessions:
                raise ValueError(f"Session already listed in {old_csv}: {uri}")

    destination = prefix(args.upload_dir) if args.upload_dir else None
    start_batch = args.start_batch if args.start_batch is not None else latest_batch + 1
    batches = []
    for number, offset in enumerate(range(0, len(ordered), args.batch_size), start_batch):
        path = args.output_dir / f"batch_{number:07d}.csv"
        batches.append((path, ordered[offset:offset + args.batch_size]))

    existing = {item["uri"] for item in client.objects(destination)} if destination else set()
    for path, _ in batches:
        if path.exists():
            raise FileExistsError(f"Local CSV already exists: {path}")
        if destination and destination + path.name in existing:
            raise FileExistsError(f"KS3 CSV already exists: {destination}{path.name}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path, uris in batches:
        with path.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["目标路径"])
            writer.writerows((uri,) for uri in uris)
        if read_batch(path) != uris:
            raise RuntimeError(f"CSV validation failed: {path}")
        print(f"{path}: {len(uris)} sessions", flush=True)

    if destination:
        for path, _ in batches:
            uri = destination + path.name
            client.copy(str(path.resolve()), uri)
            sizes = [item["size"] for item in client.objects(uri) if item["uri"] == uri]
            if sizes != [path.stat().st_size]:
                raise RuntimeError(f"Uploaded CSV size verification failed: {uri}")
            print(f"Verified {uri}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", required=True, type=date.fromisoformat)
    parser.add_argument("--end-date", required=True, type=date.fromisoformat)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--upload-dir", help="Exact KS3 prefix for CSV files; omit for local generation")
    parser.add_argument("--batch-size", type=int, default=100, help="Maximum sessions per CSV (default: 100)")
    parser.add_argument("--start-batch", type=int, help="First batch number (default: next number in output directory)")
    parser.add_argument("--ks3-tool", type=Path, default=Path("/opt/ks3/ks3util-2.18"))
    parser.add_argument("--ks3-config", type=Path, default=Path("/opt/ks3/ks3util-config-team"))
    args = parser.parse_args(argv)
    if args.start_date > args.end_date:
        parser.error("--start-date must be on or before --end-date")
    if args.batch_size < 1 or (args.start_batch is not None and args.start_batch < 1):
        parser.error("--batch-size and --start-batch must be positive")

    try:
        generate(args, KS3(args.ks3_tool.expanduser(), args.ks3_config.expanduser()))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
