"""Download a PRT chunk batch and its device calibration XML files."""

import argparse
import csv
import fcntl
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
from uuid import uuid4
import xml.etree.ElementTree as ET

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.downloader import (
    DownloadError,
    DownloadResult,
    KS3Downloader,
    RECEIPT as LEGACY_RECEIPT,
)
from humancoin_datasets.download_data.prt.inventory import CHUNK_NAME, SESSION_NAME, SOURCE
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json


CALIBRATION_DIRS = ("内外参", "280小时内外参", "373小时内外参")
VIDEO_STREAMS = ("vst_left", "vst_right")
RECEIPT = ".prt_download.json"
EXCLUDED_VIDEOS = ("cv_lower_camera.mp4", "cv_upper_camera.mp4")
CHUNK_PATH = re.compile(
    re.escape(SOURCE) + r"[0-9]{8}/[0-9]{22}/"
    + SESSION_NAME.pattern + "/" + CHUNK_NAME.pattern + "/"
)


class PRTDownloader(KS3Downloader):
    """Reuse shared source validation and locking for PRT color-only downloads."""

    def _excluded(self, relative):
        return any(fnmatch.fnmatchcase(Path(relative).name, pattern) for pattern in EXCLUDED_VIDEOS)

    def _download_locked(self, source, name):
        destination = self.output_root / name
        if destination.exists() or destination.is_symlink():
            self._verify_existing(destination, source)
            return DownloadResult(destination, name, reused=True)

        work = self.output_root / ".downloads" / uuid4().hex
        payload = work / "payload"
        reports = work / "reports"
        payload.mkdir(parents=True)
        reports.mkdir()
        command = [
            str(self.tool), "cp", source, str(payload), "-r", "-f",
            "-j", str(self.jobs), "-c", str(self.config),
            "--output-dir", str(reports), "--output-item", "failed",
            "--checkpoint-dir", str(work / "checkpoint"), "--loglevel=off",
        ]
        for pattern in EXCLUDED_VIDEOS:
            command.extend(["--exclude", pattern])
        try:
            with (work / "ks3.log").open("w") as log:
                process = subprocess.Popen(command, cwd=work, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                try:
                    code = process.wait()
                except BaseException:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait()
                    raise
            if code != 0:
                raise DownloadError(f"KS3 exited with code {code}")
            for manifest in reports.glob("*failed*"):
                if not manifest.is_file():
                    continue
                lines = [line for line in manifest.read_text(errors="replace").splitlines() if line.strip()]
                if (len(lines) > 1 or any("error message:" in line for line in lines)
                        or (lines and " cp " not in lines[0])):
                    raise DownloadError("KS3 reported failed files in its result manifest")
            files = {}
            for path in payload.rglob("*"):
                if path.is_symlink():
                    raise DownloadError("Downloaded payload contains a symbolic link")
                if path.is_file():
                    relative = path.relative_to(payload).as_posix()
                    if self._excluded(relative):
                        raise DownloadError(f"KS3 returned an excluded file: {relative}")
                    files[relative] = path.stat().st_size
            if not files:
                raise DownloadError("KS3 returned no files for the chunk prefix")
            if RECEIPT in files or LEGACY_RECEIPT in files:
                raise DownloadError("Remote payload conflicts with the reserved download receipts")
            (payload / RECEIPT).write_text(json.dumps({
                "source": source, "files": files, "exclude": list(EXCLUDED_VIDEOS),
            }, indent=2))
            if destination.exists() or destination.is_symlink():
                raise DownloadError("Destination appeared during download; refusing to overwrite")
            payload.rename(destination)
        except (OSError, DownloadError) as error:
            raise DownloadError(f"{error}; temporary data and log: {work}") from error
        shutil.rmtree(work, ignore_errors=True)
        return DownloadResult(destination, name)

    def _verify_existing(self, destination, source):
        try:
            if destination.is_symlink() or not destination.is_dir():
                raise ValueError("Destination is not a regular directory")
            receipt_path = destination / RECEIPT
            if not receipt_path.exists():
                receipt_path = destination / LEGACY_RECEIPT
            receipt = json.loads(receipt_path.read_text())
            if receipt["source"] != source or not receipt["files"]:
                raise ValueError("Source does not match the existing download")
            if not set(receipt.get("exclude", [])).issubset(EXCLUDED_VIDEOS):
                raise ValueError("Existing download omitted files required by PRT")
            for relative, size in receipt["files"].items():
                if self._excluded(relative):
                    continue
                path = destination / relative
                if (path.is_symlink() or not path.resolve().is_relative_to(destination.resolve())
                        or not path.is_file() or path.stat().st_size != size):
                    raise ValueError("A recorded file is missing or changed")
            # Earlier PRT downloads used the shared receipt name for filtered data.
            if receipt_path.name == LEGACY_RECEIPT and receipt.get("exclude"):
                receipt_path.replace(destination / RECEIPT)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise DownloadError(f"Existing directory cannot be safely reused: {destination}") from error


def read_chunks(path):
    sources = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ["目标路径"]:
            raise ValueError("CSV must have a single '目标路径' header")
        for number, row in enumerate(reader, 2):
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            if len(row) != 1:
                raise ValueError(f"CSV row {number} must contain exactly one chunk URI")
            source = row[0].strip().rstrip("/") + "/"
            if not CHUNK_PATH.fullmatch(source):
                raise ValueError(f"Expected a PRT date/device/session/chunk directory: {source}")
            if source in seen:
                raise ValueError(f"Duplicate PRT chunk URI on CSV row {number}: {source}")
            seen.add(source)
            sources.append(source)
    if not sources:
        raise ValueError("CSV contains no chunk paths to download")
    return sources


def archive_calibration(client, item, directory):
    if directory.parent.is_symlink() or directory.is_symlink():
        raise ValueError(f"Calibration archive cannot use symbolic links: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        partial = Path(temporary) / "calibration.xml"
        client.copy(item["uri"], str(partial))
        if partial.stat().st_size != item["size"]:
            raise RuntimeError(f"Downloaded calibration size mismatch: {item['uri']}")
        raw = partial.read_bytes()
        xml = ET.fromstring(raw)
        if xml.tag != "DeviceConfiguration" or not xml.findall("Camera"):
            raise ValueError(f"Unexpected calibration XML structure: {item['uri']}")
        target = directory / (hashlib.sha256(raw).hexdigest() + ".xml")
        try:
            os.link(partial, target)
        except FileExistsError:
            if target.is_symlink() or not target.is_file() or target.read_bytes() != raw:
                raise ValueError(f"Existing archived calibration does not match its hash: {target}")
    return target


def calibration_index(client):
    calibrations = {}
    for directory in CALIBRATION_DIRS:
        prefix = SOURCE + directory + "/"
        for item in client.objects(prefix):
            if not item["uri"].startswith(prefix):
                raise ValueError(f"Unexpected calibration source: {item['uri']}")
            match = re.fullmatch(r"([0-9]{22})\.xml", item["uri"][len(prefix):])
            if match:
                calibrations.setdefault(match[1], []).append(item)
    return calibrations


def attach_calibration(chunk, source, device, digest, source_uris):
    directory = chunk / "calibrations"
    metadata = directory / "source.json"
    if chunk.is_symlink() or directory.is_symlink() or metadata.is_symlink():
        raise ValueError("Chunk calibration files must be regular files")
    receipt_path = chunk / RECEIPT
    if not receipt_path.exists():
        receipt_path = chunk / LEGACY_RECEIPT
    if receipt_path.exists():
        files = json.loads(receipt_path.read_text())["files"]
        if metadata.relative_to(chunk).as_posix() in files:
            raise ValueError("Source data conflicts with the added chunk calibration files")
    if metadata.exists():
        previous = json.loads(metadata.read_text(encoding="utf-8"))
        if (not isinstance(previous, dict) or previous.get("source_uri") != source
                or previous.get("device_id") != device):
            raise ValueError(f"Existing calibration metadata belongs to another chunk or device: {metadata}")
        previous_digest = previous.get("calibration_sha256")
        if "calibration_sha256" not in previous:
            legacy = directory / f"{device}.xml"
            if previous.get("calibration_path") != legacy.name or legacy.is_symlink():
                raise ValueError(f"Invalid legacy calibration metadata: {metadata}")
            previous_digest = hashlib.sha256(legacy.read_bytes()).hexdigest()
        if previous_digest != digest:
            raise ValueError(f"Calibration differs from the version already recorded for {chunk}")
    atomic_json(metadata, {
        "source_uri": source,
        "device_id": device,
        "calibration_sha256": digest,
        "calibration_source_uris": source_uris,
        "selected_video_streams": list(VIDEO_STREAMS),
    })


def prepare_calibrations(sources, output, client):
    """Archive the calibration XML required by each source chunk."""
    output = Path(output).expanduser().resolve()
    raw_root = output.parent
    archive = (raw_root.parent if raw_root.name == "raw" else raw_root) / "calibration_archive"
    available = calibration_index(client)
    prepared = {}
    for source in sources:
        if not CHUNK_PATH.fullmatch(source):
            raise ValueError(f"Expected a PRT chunk directory: {source}")
        device = source[len(SOURCE):].split("/", 2)[1]
        matches = available.get(device, [])
        if not matches:
            raise ValueError(f"No calibration XML found for device {device}")
        if len({(item["size"], item["etag"]) for item in matches}) != 1:
            raise ValueError(f"Conflicting calibration XML files for device {device}")
        if device not in prepared:
            prepared[device] = {
                "path": archive_calibration(client, matches[0], archive / device),
                "source_uris": [match["uri"] for match in matches],
            }
    return prepared


def download_chunk(source, output, tool, config, jobs, calibration):
    """Download and verify one chunk without downloading the rest of its batch."""
    if not CHUNK_PATH.fullmatch(source):
        raise ValueError(f"Expected a PRT chunk directory: {source}")
    output = Path(output).expanduser().resolve()
    relative = source[len(SOURCE):].rstrip("/")
    date, device, session, _chunk = relative.split("/")
    parent = output / date / device / session
    if not parent.resolve().is_relative_to(output):
        raise ValueError("Download destination escapes the batch directory")
    result = PRTDownloader(parent, tool, config, jobs).download(source)
    for stream in VIDEO_STREAMS:
        if not any((result.path / stream).glob("*.mp4")):
            raise ValueError(f"Missing color video stream: {stream}")
    target = calibration["path"]
    attach_calibration(result.path, source, device, target.stem, calibration["source_uris"])
    print(f"Downloaded {result.path}; calibration: {target}", flush=True)
    return result.path


def download_batch(sources, output, tool, config, jobs):
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    raw_root = output.parent
    archive = (raw_root.parent if raw_root.name == "raw" else raw_root) / "calibration_archive"
    client = KS3(tool, config)
    with (output / ".prt_download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        calibrations = calibration_index(client)
        archived = {}
        manifest = {"unit": "chunk directory", "chunks": []}
        failed = 0
        for index, source in enumerate(sources, 1):
            relative = source[len(SOURCE):].rstrip("/")
            date, device, session, _chunk = relative.split("/")
            record = {
                "source_uri": source,
                "relative_path": relative,
                "device_id": device,
                "selected_video_streams": list(VIDEO_STREAMS),
                "status": "pending",
            }
            manifest["chunks"].append(record)
            atomic_json(output / "download_manifest.json", manifest)
            print(f"[{index}/{len(sources)}] {source}", flush=True)
            try:
                matches = calibrations.get(device, [])
                if not matches:
                    raise ValueError(f"No calibration XML found for device {device}")
                if len({(item["size"], item["etag"]) for item in matches}) != 1:
                    raise ValueError(f"Conflicting calibration XML files for device {device}")
                parent = output / date / device / session
                if not parent.resolve().is_relative_to(output):
                    raise ValueError("Download destination escapes the batch directory")
                if device not in archived:
                    archived[device] = archive_calibration(client, matches[0], archive / device)
                target = archived[device]
                source_uris = [match["uri"] for match in matches]
                result = PRTDownloader(parent, tool, config, jobs).download(source)
                for stream in VIDEO_STREAMS:
                    if not any((result.path / stream).glob("*.mp4")):
                        raise ValueError(f"Missing color video stream: {stream}")
                attach_calibration(result.path, source, device, target.stem, source_uris)
                record.update(status="downloaded", calibration_sha256=target.stem,
                              calibration_source_uris=source_uris,
                              calibration_path=os.path.relpath(target, output))
                print(f"Downloaded {result.path}; calibration: {target}", flush=True)
            except (OSError, RuntimeError, ValueError, ET.ParseError) as error:
                failed += 1
                record.update(status="failed", error=str(error))
                print(f"Failed: {error}", flush=True)
            atomic_json(output / "download_manifest.json", manifest)
    print(f"Finished: {len(sources) - failed} succeeded, {failed} failed", flush=True)
    return int(failed > 0)


def fetch_batch(client, batch, path):
    uri = f"{SOURCE}batch_csv/{batch}.csv"
    client.copy(uri, str(path))
    matches = [item for item in client.objects(uri) if item["uri"] == uri]
    if len(matches) != 1 or matches[0]["size"] != path.stat().st_size:
        raise RuntimeError("Downloaded CSV size verification failed")
    return read_chunks(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    batch = parser.add_mutually_exclusive_group(required=True)
    batch.add_argument("--batch-csv", type=Path, help="Local batch CSV, e.g. batch_0000001.csv")
    batch.add_argument("--batch-id", type=batch_name, help="Read a batch CSV from PRT KS3 batch_csv/")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ks3-tool", type=Path, default=Path("/opt/ks3/ks3util-2.18"))
    parser.add_argument("--ks3-config", type=Path, default=Path("/opt/ks3/ks3util-config-team"))
    parser.add_argument("--jobs", type=int, default=32)
    args = parser.parse_args(argv)
    if not 1 <= args.jobs <= 10000:
        parser.error("--jobs must be between 1 and 10000")
    tool, config = args.ks3_tool.expanduser().resolve(), args.ks3_config.expanduser().resolve()

    with tempfile.TemporaryDirectory(prefix="prt-batch-") as directory:
        if args.batch_csv:
            batch_csv = args.batch_csv.expanduser()
            try:
                name = batch_name(batch_csv.stem)
            except argparse.ArgumentTypeError as error:
                parser.error(str(error))
        else:
            name = args.batch_id
            batch_csv = Path(directory) / (name + ".csv")
        try:
            sources = (read_chunks(batch_csv) if args.batch_csv
                       else fetch_batch(KS3(tool, config), name, batch_csv))
        except (OSError, UnicodeError, csv.Error, ValueError) as error:
            parser.error(str(error))

    return download_batch(sources, args.output_dir / name, tool, config, args.jobs)


if __name__ == "__main__":
    raise SystemExit(main())
