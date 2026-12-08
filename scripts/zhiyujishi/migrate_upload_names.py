"""Rename published Zhiyujishi datasets after pausing their batch pipeline."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from humancoin_datasets.upload_data.jingdong.final_batches import HEADERS, publish
from humancoin_datasets.upload_data.ks3 import KS3, prefix
from humancoin_datasets.upload_data.zhiyujishi.run import (
    DESTINATION, FINAL_ANNOTATION, RAW_ANNOTATION, STEREO_KEYS,
    publication_parts, read_metadata, source_recording_id,
)


def index(client, root):
    datasets = defaultdict(dict)
    manifests = {}
    for item in client.objects(root):
        relative = item["uri"].removeprefix(root)
        if re.fullmatch(r"final_batch_csv/batch_[0-9]{7}\.csv", relative):
            manifests[relative] = (item["size"], item["etag"])
        group, _, tail = relative.partition("/")
        name, _, file = tail.partition("/")
        if group.startswith("l1_") and name and (file or tail.endswith("/")):
            datasets[prefix(root + group + "/" + name)][file] = (item["size"], item["etag"])
    return datasets, manifests


def data_files(files):
    return {path: value for path, value in files.items() if path and not path.endswith("/")}


def download_metadata(client, uri, path, size):
    client.copy(uri, str(path))
    if path.stat().st_size != size:
        raise RuntimeError(f"Downloaded metadata size differs: {uri}")


def target_for(client, root, old, files):
    group, recording_id = old[len(root):].strip("/").split("/")
    metadata = ("meta/info.json", FINAL_ANNOTATION, RAW_ANNOTATION)
    videos = (f"videos/chunk-000/{key}/episode_000000.mp4" for key in STEREO_KEYS)
    if not all(files.get(path, (0,))[0] > 0 for path in (*metadata, *videos)):
        raise ValueError(f"Incomplete publication: {old}")
    with TemporaryDirectory() as work:
        values = []
        for path in metadata:
            local = Path(work) / Path(path).name
            download_metadata(client, old + path, local, files[path][0])
            values.append(read_metadata(local))
    info, labels, raw = values
    computed_group, name = publication_parts(old.rstrip("/"), info, labels, source_recording_id(raw, old))
    if computed_group != group or not name.endswith("-" + recording_id):
        raise ValueError(f"Published group or ID disagrees with metadata: {old}")
    return prefix(root + group + "/" + name)


def migrate(client, root, workers, apply):
    snapshot, manifests = index(client, root)
    originals = sorted(uri for uri in snapshot if re.search(r"/[0-9]+/$", uri))
    with ThreadPoolExecutor(max_workers=workers) as pool, TemporaryDirectory() as work:
        targets = list(pool.map(lambda uri: target_for(client, root, uri, snapshot[uri]), originals))
        replacements = dict(zip(originals, targets))
        if len(set(targets)) != len(targets):
            raise ValueError("Two published datasets resolve to the same new path")
        for old, new in replacements.items():
            previous = data_files(snapshot.get(new, {}))
            if any(snapshot[old].get(path) != value for path, value in previous.items()):
                raise ValueError(f"Conflicting files already exist at {new}")
            print(f"{old} -> {new}", flush=True)
        print(f"{len(originals)} legacy datasets, {len(manifests)} published batch CSVs", flush=True)
        if not apply or not originals:
            return

        def copy(old):
            target = replacements[old]
            if data_files(snapshot[old]) != data_files(snapshot.get(target, {})):
                client._run(["cp", old, target, "-r", "-u", "--update-rule", "1", "-j", "8",
                             "--parallel", "1", "--bigfile-threshold", "5GB"])

        list(pool.map(copy, originals))
        current, current_manifests = index(client, root)
        current_originals = {uri: files for uri, files in current.items() if re.search(r"/[0-9]+/$", uri)}
        if current_originals != {uri: snapshot[uri] for uri in originals} or current_manifests != manifests:
            raise RuntimeError("Legacy datasets or batch CSVs changed during migration")
        for old, new in replacements.items():
            if data_files(current[new]) != data_files(snapshot[old]):
                raise RuntimeError(f"Copied object sizes or ETags differ: {new}")

        work = Path(work)
        for manifest, (size, _) in sorted(manifests.items()):
            path = work / Path(manifest).name
            download_metadata(client, root + manifest, path, size)
            with path.open(encoding="utf-8-sig", newline="") as stream:
                header, *rows = csv.reader(stream)
            if tuple(header) != HEADERS:
                raise ValueError(f"Unexpected final CSV columns: {manifest}")
            if any(target in replacements for _, target in rows):
                publish([(source, replacements.get(target, target)) for source, target in rows],
                        path.stem, root, work / "rewritten", client)

        # Delete only the exact old keys compared against the verified copies.
        keys = work / "old_keys.txt"
        bucket = root.split("/", 3)[2]
        bucket_uri = f"ks3://{bucket}/"
        keys.write_text("".join(old.removeprefix(bucket_uri) + path + "\n"
                                for old in originals for path in snapshot[old]), encoding="utf-8")
        client._run(["rm", bucket_uri, "--object-file", keys, "-f"])
        final, _ = index(client, root)
        if any(uri in final for uri in originals):
            raise RuntimeError("Old KS3 keys remain after deletion")
        if any(data_files(final[new]) != data_files(snapshot[old]) for old, new in replacements.items()):
            raise RuntimeError("Renamed KS3 keys changed after verification")
        print(f"Renamed and verified {len(originals)} datasets", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", default=DESTINATION)
    parser.add_argument("--ks3-tool", default="/opt/ks3/ks3util-2.18")
    parser.add_argument("--ks3-config", type=Path, default=Path("/opt/ks3/ks3util-config-team"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--apply", action="store_true", help="Copy, verify and replace the old KS3 keys")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    migrate(KS3(args.ks3_tool, args.ks3_config.expanduser()), prefix(args.destination), args.workers, args.apply)


if __name__ == "__main__":
    main()
