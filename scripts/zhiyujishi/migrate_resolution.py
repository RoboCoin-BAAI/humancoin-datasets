"""Publish verified 1600x900 copies of existing Zhiyujishi recordings."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from humancoin_datasets.upload_data.base.cleanup import file_sizes
from humancoin_datasets.upload_data.jingdong.final_batches import HEADERS, publish
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix
from humancoin_datasets.upload_data.zhiyujishi.run import (
    DESTINATION, FINAL_ANNOTATION, OLD_GROUP, RAW_ANNOTATION, publication_parts, read_metadata,
    resized_group, resolution_receipt_uri, source_recording_id,
)
from scripts.zhiyujishi.crop_existing import check_ffmpeg, crop_dataset, validate
from scripts.zhiyujishi.migrate_upload_names import data_files, download_metadata, index


def file_snapshot(client, uri):
    return {item["uri"].removeprefix(uri): [item["size"], item["etag"]]
            for item in client.objects(uri)
            if item["uri"].startswith(uri) and item["uri"] != uri and not item["uri"].endswith("/")}


def stage_recording(client, root, old, target, listing, recording_id, ffmpeg):
    expected = {path: list(value) for path, value in data_files(listing).items()}
    marker = resolution_receipt_uri(root, recording_id)
    with TemporaryDirectory() as work:
        work = Path(work)
        marker_file = work / "receipt.json"
        identity = dict(source_uri=old, source_objects=expected, destination_uri=target)
        current_target = file_snapshot(client, target)
        if any(item["uri"] == marker for item in client.objects(marker)):
            client.copy(marker, str(marker_file))
            receipt = read_metadata(marker_file)
            previous = receipt["source_objects"]
            recorded_target = receipt.get("destination_uri", receipt.get("upload", {}).get("destination_uri"))
            if (receipt["source_uri"] != old or recorded_target != target
                    or any(previous.get(path) != value for path, value in expected.items())):
                raise RuntimeError(f"Existing migration receipt disagrees with KS3: {old}")
            if "upload" in receipt:
                if receipt["target_objects"] != current_target:
                    raise RuntimeError(f"Verified target changed on KS3: {target}")
                return current_target
            if previous != expected:
                raise RuntimeError(f"Incomplete source for unfinished migration: {old}")
        elif current_target:
            raise RuntimeError(f"Target already exists without a migration receipt: {target}")
        dataset = work / target.rstrip("/").rsplit("/", 1)[1]
        dataset.mkdir()
        client._run(["cp", old, str(dataset) + "/", "-r", "-f", "-j", "4", "--parallel", "4",
                     "--bigfile-threshold", "32MB", "--part-size", "8MB"])
        if file_sizes(dataset) != {name: size for name, (size, _) in expected.items()}:
            raise RuntimeError(f"Downloaded files differ from the source inventory: {old}")
        info, labels, raw = (read_metadata(dataset / name) for name in ("meta/info.json", FINAL_ANNOTATION, RAW_ANNOTATION))
        if source_recording_id(raw, old) != recording_id:
            raise ValueError(f"Source annotation recording ID differs: {old}")
        crop_dataset(dataset, ffmpeg)
        info = read_metadata(dataset / "meta/info.json")
        group, name = publication_parts(dataset, info, labels, recording_id)
        if target != prefix(root + group + "/" + name):
            raise ValueError(f"Target path disagrees with cropped metadata: {old}")
        validate(dataset)
        if file_snapshot(client, old) != expected or file_snapshot(client, target) != current_target:
            raise RuntimeError(f"Source or target changed while preparing {old}")
        atomic_json(marker_file, identity)
        client.copy(str(marker_file), marker)
        receipt = client.upload_directory(dataset, target, recursive_copy=True)
        actual = file_snapshot(client, target)
        if {path: entry[0] for path, entry in actual.items()} != receipt["file_sizes"]:
            raise RuntimeError(f"Published object set differs: {target}")
        readback = work / "info.json"
        client.copy(target + "meta/info.json", str(readback))
        if readback.read_bytes() != (dataset / "meta/info.json").read_bytes():
            raise RuntimeError(f"Published metadata differs: {target}")
        if file_snapshot(client, old) != expected:
            raise RuntimeError(f"Source changed while publishing: {old}")
        atomic_json(marker_file, dict(**identity, upload=receipt, target_objects=actual))
        client.copy(str(marker_file), marker)
        check = work / "receipt-check.json"
        client.copy(marker, str(check))
        if check.read_bytes() != marker_file.read_bytes():
            raise RuntimeError(f"Migration receipt readback differs: {marker}")
        return actual


def migrate(client, root, workers, ffmpeg, recording_id, apply, cutover):
    snapshot, manifests = index(client, root)
    replacements = {}
    ids = set()
    for old in sorted(snapshot):
        group, name = old.removeprefix(root).strip("/").split("/")
        match = re.fullmatch(r"l1_[a-z0-9_]+-([0-9]+)", name)
        if not OLD_GROUP.fullmatch(group):
            continue
        if not match:
            raise ValueError(f"Run migrate_upload_names first for {old}")
        original_id = match[1]
        if recording_id and original_id != recording_id:
            continue
        if original_id in ids:
            raise ValueError(f"Duplicate legacy publication for recording {original_id}")
        ids.add(original_id)
        new = prefix(f"{root}{resized_group(group)}/{name}")
        replacements[old] = (new, original_id)
    print(f"{len(replacements)} legacy datasets, {len(manifests)} published batch CSVs", flush=True)
    if not apply:
        for old, (new, _) in replacements.items():
            print(f"{old} -> {new}")
        return
    if replacements:
        check_ffmpeg(ffmpeg)
    verified = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(stage_recording, client, root, old, new, snapshot[old], name, ffmpeg): (old, new)
                for old, (new, name) in replacements.items()}
        failed = 0
        for job in as_completed(jobs):
            old, new = jobs[job]
            try:
                verified[new] = job.result()
            except Exception as error:
                failed += 1
                print(f"Failed {old}: {error}", flush=True)
            else:
                print(f"Verified {new}", flush=True)
    if failed:
        raise RuntimeError(f"{failed} recordings failed verification; retry before switching published paths")
    if not cutover or not replacements:
        return

    current, current_manifests = index(client, root)
    current_legacy = {uri for uri in current if OLD_GROUP.fullmatch(uri.removeprefix(root).split("/")[0])}
    if (current_legacy != set(replacements) or current_manifests != manifests
            or any(current.get(uri) != snapshot[uri] for uri in replacements)
            or any({path: list(value) for path, value in data_files(current.get(uri, {})).items()} != expected
                   for uri, expected in verified.items())):
        raise RuntimeError("Legacy datasets or batch CSVs changed during migration")
    with TemporaryDirectory() as temp:
        work = Path(temp)
        rewritten = {}
        for manifest, (size, _) in sorted(manifests.items()):
            local = work / Path(manifest).name
            download_metadata(client, root + manifest, local, size)
            with local.open(encoding="utf-8-sig", newline="") as stream:
                header, *rows = csv.reader(stream)
            if tuple(header) != HEADERS:
                raise ValueError(f"Unexpected CSV columns: {manifest}")
            if any(target.startswith(root) and OLD_GROUP.fullmatch(target.removeprefix(root).split("/")[0])
                   and target not in replacements for _, target in rows):
                raise ValueError(f"Unmatched legacy path in {manifest}")
            if any(target in replacements for _, target in rows):
                rewritten[local.stem] = [(source, replacements[target][0] if target in replacements else target)
                                         for source, target in rows]
        for batch, rows in rewritten.items():
            publish(rows, batch, root, work / "rewritten", client)
        final, _ = index(client, root)
        if any(final.get(old) != snapshot[old] or final.get(new) != current.get(new)
               for old, (new, _) in replacements.items()):
            raise RuntimeError("Migrated objects changed during CSV publication")
        keys = work / "old_keys.txt"
        bucket_uri = f"ks3://{root.split('/')[2]}/"
        keys.write_text("".join(old.removeprefix(bucket_uri) + path + "\n"
                                for old in replacements for path in snapshot[old]), encoding="utf-8")
        client._run(["rm", bucket_uri, "--object-file", keys, "-f"])
        final, _ = index(client, root)
        if any(old in final or final.get(new) != current.get(new) for old, (new, _) in replacements.items()):
            raise RuntimeError("Final KS3 verification failed")
    print(f"Switched and verified {len(replacements)} published datasets", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", default=DESTINATION)
    parser.add_argument("--ks3-tool", default="/opt/ks3/ks3util-2.18")
    parser.add_argument("--ks3-config", type=Path, default=Path("/opt/ks3/ks3util-config-team"))
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--recording-id")
    parser.add_argument("--apply", action="store_true", help="Upload and verify new datasets; retain old paths")
    parser.add_argument("--cutover", action="store_true", help="Switch batch CSVs and remove verified legacy paths")
    args = parser.parse_args()
    if args.workers < 1 or (args.cutover and (not args.apply or args.recording_id)):
        parser.error("--cutover requires --apply for all recordings and --workers must be positive")
    migrate(KS3(args.ks3_tool, args.ks3_config.expanduser()), prefix(args.destination), args.workers,
            args.ffmpeg, args.recording_id, args.apply, args.cutover)


if __name__ == "__main__":
    main()
