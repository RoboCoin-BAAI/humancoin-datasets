"""Publish original-to-final KS3 path mappings after a qiyuxiyin batch upload.

One delivered unit can convert into many episode directories, so the same
original URI may appear on multiple rows. Final paths stay unique.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.upload_data.ks3 import KS3, prefix


HEADERS = ("原始数据路径", "最终数据路径")


def from_records(report):
    """Original unit URI and published episode paths for successful uploads."""
    rows = []
    for path in sorted(Path(report).glob("*.json")):
        if path.name == "summary.json" or path.name.endswith("_error.json"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        upload = data.get("stages", {}).get("upload", {})
        if upload.get("status") != "done":
            continue
        source = data.get("identity", {}).get("source")
        episodes = (upload.get("result") or {}).get("episodes") or []
        if not source or not episodes:
            raise ValueError(f"Uploaded unit record is missing paths: {path}")
        for episode in episodes:
            target = episode.get("destination_uri")
            if not target:
                raise ValueError(f"Uploaded episode is missing destination_uri: {path}")
            rows.append((source, target))
    return rows


def publish(rows, batch, destination, directory, client, csv_folder="final_batch_csv"):
    if csv_folder not in ("final_batch_csv", "publish_batch_csv"):
        raise ValueError("Unsupported batch CSV folder")
    batch = batch_name(batch)
    pairs = sorted({(prefix(source), prefix(target)) for source, target in rows})
    if not pairs:
        raise ValueError("No successfully uploaded datasets available for final CSV")
    targets = [target for _, target in pairs]
    if len(set(targets)) != len(targets):
        raise ValueError("Conflicting final path mappings")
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
    parser.add_argument("--report-root", type=Path, default=Path.home() / "data/qiyuxiyin_pipeline")
    parser.add_argument("--destination", required=True)
    parser.add_argument("--ks3-tool", type=Path, default=Path("/opt/ks3/ks3util-2.18"))
    parser.add_argument("--ks3-config", type=Path, default=Path("/opt/ks3/ks3util-config-team"))
    args = parser.parse_args()
    raise SystemExit("Rebuild mappings through upload_data.qiyuxiyin.run")


if __name__ == "__main__":
    main()
