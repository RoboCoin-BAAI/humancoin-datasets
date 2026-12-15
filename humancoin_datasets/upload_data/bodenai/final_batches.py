"""Publish original-to-final KS3 path mappings for BodenAI batches."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.upload_data.ks3 import KS3, prefix

HEADERS = ("原始数据路径", "最终数据路径")
SKIP_NAMES = {"summary.json"}


def upload_destinations(upload):
    result = (upload or {}).get("result")
    if isinstance(result, dict):
        items = [result]
    elif isinstance(result, list):
        items = result
    else:
        items = []
    destinations = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        uri = item.get("destination_uri")
        if not isinstance(uri, str) or not uri.strip():
            continue
        uri = prefix(uri)
        if uri in seen:
            continue
        seen.add(uri)
        destinations.append(uri)
    return destinations


def from_records(report):
    """One row per uploaded segment. Source is the original BodenAI session URI."""
    rows = []
    report = Path(report)
    for path in sorted(report.iterdir() if report.is_dir() else []):
        if (not path.is_file() or not path.name.endswith(".json")
                or path.name in SKIP_NAMES or path.name.endswith("_error.json")):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "stages" not in data:
            continue
        upload = data.get("stages", {}).get("upload", {})
        # Partial segment uploads on a skipped session are not a published dataset.
        if upload.get("status") != "done":
            continue
        source = data.get("identity", {}).get("source")
        if not isinstance(source, str) or not source.strip():
            continue
        source = prefix(source)
        for destination in upload_destinations(upload):
            rows.append((source, destination))
    return rows


def publish(rows, batch, destination, directory, client, csv_folder="final_batch_csv"):
    if csv_folder not in ("final_batch_csv", "publish_batch_csv"):
        raise ValueError("Unsupported batch CSV folder")
    batch = batch_name(batch)
    pairs = sorted(set((prefix(source), prefix(target)) for source, target in rows if source and target))
    if not pairs:
        raise ValueError("No successfully uploaded datasets available for final CSV")
    # Same-task BodenAI sessions used to share Mayi-style leaves and overwrite on
    # KS3. Prefer the last source for each destination so the CSV still publishes
    # (matching overwrite semantics) instead of failing the whole batch.
    by_target = {}
    conflicts = 0
    for source, target in pairs:
        previous = by_target.get(target)
        if previous is not None and previous != source:
            conflicts += 1
        by_target[target] = source
    if conflicts:
        print(
            f"WARNING: {conflicts} conflicting final paths; "
            "keeping last source per destination",
            flush=True,
        )
    pairs = sorted((source, target) for target, source in by_target.items())
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (batch + ".csv")
    fd, temp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(HEADERS)
            writer.writerows(pairs)
        Path(temp).replace(path)
    finally:
        Path(temp).unlink(missing_ok=True)
    uri = prefix(destination) + csv_folder + "/" + path.name
    client.copy(str(path), uri)
    with tempfile.TemporaryDirectory() as work:
        check = Path(work) / path.name
        client.copy(uri, str(check))
        if check.read_bytes() != path.read_bytes():
            raise RuntimeError("Final batch CSV readback verification failed")
    print(f"Final batch CSV verified: {uri} ({len(pairs)} datasets)", flush=True)
    return uri


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True, type=batch_name)
    parser.add_argument("--report-root", type=Path, default=Path.home() / "data/BodenAI_pipeline")
    parser.add_argument("--destination", required=True)
    parser.add_argument("--ks3-tool", default=str(Path.home() / ".config/ks3/ks3util"))
    parser.add_argument("--ks3-config", default=str(Path.home() / ".config/ks3/config"))
    args = parser.parse_args()
    report = args.report_root / args.batch_id
    publish(from_records(report), args.batch_id, args.destination,
            args.report_root / "final_batch_csv", KS3(args.ks3_tool, args.ks3_config))


if __name__ == "__main__":
    main()
