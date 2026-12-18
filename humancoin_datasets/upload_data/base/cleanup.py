"""Verify recorded local and remote files before removing pipeline data."""

import json
import shutil

from humancoin_datasets.download_data.downloader import RECEIPT


def file_sizes(directory, exclude=None):
    files = {}
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Refusing to clean up a directory with a symlink: {path}")
        if path.is_file() and path != exclude:
            files[path.relative_to(directory).as_posix()] = path.stat().st_size
    return files


def cleanup(raw, converted, source, receipt, client):
    for directory in (raw, converted):
        if directory.resolve() != directory or (directory.exists() and not directory.is_dir()):
            raise ValueError(f"Unsafe cleanup directory: {directory}")
    if not raw.exists() and not converted.exists():
        return
    destination = receipt["destination_uri"]
    expected = receipt["file_sizes"]
    if not expected:
        raise ValueError("Cleanup requires a verified upload receipt")
    remote = {item["uri"]: item["size"] for item in client.objects(destination)}
    if any(remote.get(destination + name) != size for name, size in expected.items()):
        raise ValueError(f"Upload no longer matches its receipt: {destination}")
    if converted.exists() and file_sizes(converted) != expected:
        raise ValueError(f"Converted files changed since upload: {converted}")
    if raw.exists():
        path = raw / RECEIPT
        if path.is_symlink():
            raise ValueError(f"Download receipt must not be a symlink: {path}")
        download = json.loads(path.read_text(encoding="utf-8"))
        if download["source"] != source or file_sizes(raw, exclude=path) != download["files"]:
            raise ValueError(f"Raw files changed since download: {raw}")
    for directory in (raw, converted):
        if directory.exists():
            shutil.rmtree(directory)
