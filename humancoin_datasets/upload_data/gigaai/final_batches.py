"""Publish original-to-final KS3 path mappings after a GigaAI batch upload."""

import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.gigaai.inventory import local_directory_name
from humancoin_datasets.upload_data.ks3 import KS3, prefix


HEADERS = ("原始数据路径", "最终数据路径")


def publish(rows, batch, destination, directory, client, csv_folder="final_batch_csv"):
    if csv_folder not in ("final_batch_csv", "publish_batch_csv"):
        raise ValueError("Unsupported batch CSV folder")
    batch = batch_name(batch)
    pairs = sorted({(prefix(source), prefix(target)) for source, target in rows})
    if not pairs:
        raise ValueError("No successfully uploaded datasets available for final CSV")
    if len({source for source, _ in pairs}) != len(pairs) or len({target for _, target in pairs}) != len(pairs):
        raise ValueError("Conflicting original/final path mappings")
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


def is_clip_stem(name):
    return local_directory_name("ks3://example/" + str(name) + ".mcap") == name


def from_records(report):
    """Original and published paths for clips whose upload stage succeeded."""
    rows = []
    for path in sorted(Path(report).glob("*.json")):
        if path.name == "summary.json" or path.name.endswith("_error.json"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if not is_clip_stem(data.get("clip", "")):
            continue
        upload = data.get("stages", {}).get("upload", {})
        if upload.get("status") != "done":
            continue
        source = data.get("identity", {}).get("source")
        target = (upload.get("result") or {}).get("destination_uri")
        if not source or not target:
            raise ValueError(f"Uploaded clip record is missing paths: {path}")
        rows.append((source, target))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True, type=batch_name)
    parser.add_argument("--report-root", type=Path, default=Path.home() / "data/gigaai_pipeline")
    parser.add_argument("--destination", required=True)
    parser.add_argument("--ks3-tool", type=Path, default=Path("/opt/ks3/ks3util-2.18"))
    parser.add_argument("--ks3-config", type=Path, default=Path("/opt/ks3/ks3util-config-team"))
    args = parser.parse_args()
    report = args.report_root.expanduser() / args.batch_id
    publish(from_records(report), args.batch_id, args.destination,
            args.report_root.expanduser() / "final_batch_csv",
            KS3(args.ks3_tool, args.ks3_config))


if __name__ == "__main__":
    main()
