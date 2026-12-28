import hashlib
import json
from pathlib import Path
import sys

import pytest

from humancoin_datasets.download_data.prt import run


@pytest.mark.parametrize("keep_failed_download", [True, False])
def test_failed_chunk_download_retention(tmp_path, monkeypatch, keep_failed_download):
    config = tmp_path / "config"
    config.touch()

    def fail_download(command, *, cwd, **kwargs):
        (cwd / "payload" / "partial.mp4").touch()
        return type("FailedDownload", (), {"wait": lambda self: 1})()

    monkeypatch.setattr(run.subprocess, "Popen", fail_download)
    downloader = run.PRTDownloader(tmp_path, sys.executable, config)
    downloader.keep_failed_download = keep_failed_download
    with pytest.raises(run.DownloadError, match="KS3 exited with code 1"):
        downloader._download_locked(run.SOURCE + "example/chunk_000/", "chunk_000")
    assert not (tmp_path / "chunk_000").exists()
    assert bool(list((tmp_path / ".downloads").iterdir())) == keep_failed_download


def test_shared_calibration_across_batches_keeps_existing_chunk_version(tmp_path, monkeypatch):
    device = "1150065703226042300106"
    session = "20260702_230621_JWRZSL"
    prefix = f"20261030/{device}/{session}"
    xml_uri = f"{run.SOURCE}内外参/{device}.xml"
    raw_xml = b"<DeviceConfiguration><Camera /></DeviceConfiguration>"

    class FakeKS3:
        def objects(self, uri):
            if not xml_uri.startswith(uri):
                return []
            return [dict(uri=xml_uri, size=len(raw_xml), etag=hashlib.md5(raw_xml).hexdigest())]

        def copy(self, source, destination):
            assert source == xml_uri
            Path(destination).write_bytes(raw_xml)

    def download(downloader, source):
        name = source.rstrip("/").split("/")[-1]
        chunk = downloader.output_root / name
        for stream in run.VIDEO_STREAMS:
            (chunk / stream).mkdir(parents=True, exist_ok=True)
            (chunk / stream / f"{stream}_video.mp4").touch()
        return run.DownloadResult(chunk, name)

    monkeypatch.setattr(run.PRTDownloader, "download", download)
    raw_root = tmp_path / "prt/raw"
    digest = hashlib.sha256(raw_xml).hexdigest()
    archived = tmp_path / "prt/calibration_archive" / device / f"{digest}.xml"
    for number in (1, 2):
        batch = f"batch_{number:07d}"
        relative = f"{prefix}/chunk_{number:03d}"
        batch_csv = tmp_path / f"{batch}.csv"
        batch_csv.write_text(f"目标路径\n{run.SOURCE}{relative}/\n", encoding="utf-8")
        output = raw_root / batch
        source, = run.read_chunks(batch_csv)
        calibration_info = run.prepare_calibrations([source], output, FakeKS3())
        run.download_chunk(source, output, sys.executable, batch_csv, 1, calibration_info[device])
        calibration = output / relative / "calibrations"
        assert list(calibration.iterdir()) == [calibration / "source.json"]
        assert json.loads((calibration / "source.json").read_text())["calibration_sha256"] == digest

    assert list(archived.parent.iterdir()) == [archived]
    assert archived.read_bytes() == raw_xml
    raw_xml = raw_xml.replace(b"<Camera />", b'<Camera name="changed" />')
    changed = run.prepare_calibrations([source], output, FakeKS3())
    with pytest.raises(ValueError, match="Calibration differs"):
        run.download_chunk(source, output, sys.executable, batch_csv, 1, changed[device])
    assert json.loads((calibration / "source.json").read_text())["calibration_sha256"] == digest
