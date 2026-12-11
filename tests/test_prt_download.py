import hashlib
import json
from pathlib import Path
import sys

from humancoin_datasets.download_data.prt import run


def test_shared_calibration_across_batches_keeps_existing_chunk_version(tmp_path, monkeypatch):
    device = "1150065703226042300106"
    session = "20260702_230621_JWRZSL"
    prefix = f"20261030/{device}/{session}"
    xml_uri = f"{run.SOURCE}内外参/{device}.xml"
    raw_xml = b"<DeviceConfiguration><Camera /></DeviceConfiguration>"

    class FakeKS3:
        def __init__(self, tool, config):
            pass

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

    monkeypatch.setattr(run, "KS3", FakeKS3)
    monkeypatch.setattr(run.PRTDownloader, "download", download)
    raw_root = tmp_path / "prt/raw"
    config = tmp_path / "ks3-config"
    config.touch()
    options = ["--output-dir", str(raw_root), "--ks3-tool", sys.executable, "--ks3-config", str(config)]
    digest = hashlib.sha256(raw_xml).hexdigest()
    archived = tmp_path / "prt/calibration_archive" / device / f"{digest}.xml"
    for number in (1, 2):
        batch = f"batch_{number:07d}"
        relative = f"{prefix}/chunk_{number:03d}"
        batch_csv = tmp_path / f"{batch}.csv"
        batch_csv.write_text(f"目标路径\n{run.SOURCE}{relative}/\n", encoding="utf-8")
        assert run.main(["--batch-csv", str(batch_csv), *options]) == 0
        output = raw_root / batch
        calibration = output / relative / "calibrations"
        assert list(calibration.iterdir()) == [calibration / "source.json"]
        assert json.loads((calibration / "source.json").read_text())["calibration_sha256"] == digest
        record, = json.loads((output / "download_manifest.json").read_text())["chunks"]
        assert (output / record["calibration_path"]).resolve() == archived

    assert list(archived.parent.iterdir()) == [archived]
    assert archived.read_bytes() == raw_xml
    raw_xml = raw_xml.replace(b"<Camera />", b'<Camera name="changed" />')
    assert run.main(["--batch-csv", str(batch_csv), *options]) == 1
    assert json.loads((calibration / "source.json").read_text())["calibration_sha256"] == digest
