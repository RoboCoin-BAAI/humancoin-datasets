import json

import pytest

from humancoin_datasets.download_data.base.run import read_batch
from humancoin_datasets.download_data.prt import inventory


@pytest.mark.parametrize("copy_etag", ["identical", "changed"])
def test_prt_inventory_batches_sessions_and_checks_copies(tmp_path, monkeypatch, copy_etag):
    source = inventory.SOURCE
    date1, date2 = source + "20261027/", source + "20261028/"
    device1, device2 = [date + "1150065703226042300149/" for date in (date1, date2)]
    sessions = [
        f"{device1 if i < 99 else device2}20260801_{10000 + i:06d}_ABCDEF/"
        for i in range(101)
    ]
    original = sessions[0]
    duplicate = original.rstrip("/") + " (2)/"
    directories = {
        source: [date2, source + "内外参/", date1, source + "$RECYCLE.BIN/"],
        date1: [device1],
        date2: [device2],
        device1: [duplicate, *reversed(sessions[:99])],
        device2: list(reversed(sessions[99:])),
    }

    def ls(command, *, encoding):
        uri = command[4]
        if "-d" in command:
            return "\n".join([uri, *directories[uri]])
        etag = {original: "identical", duplicate: copy_etag}[uri]
        return f"2026-11-07 11:14:01 +0800 CST 5 STANDARD {etag} {uri}chunk_000/video.mp4\n"

    monkeypatch.setattr(inventory.subprocess, "check_output", ls)
    args = ["--output-dir", str(tmp_path)]
    if copy_etag == "changed":
        with pytest.raises(ValueError, match="Session copy differs"):
            inventory.main(args)
        assert list(tmp_path.iterdir()) == []
        return

    inventory.main(args)

    for index, expected in enumerate((sessions[:100], sessions[100:]), 1):
        csv_path = tmp_path / f"batch_{index:07d}.csv"
        assert csv_path.read_bytes().startswith(b"\xef\xbb\xbf")
        assert read_batch(csv_path) == expected
    data = json.loads((tmp_path / "inventory.json").read_text(encoding="utf-8"))
    assert data["batches"] == {"batch_0000001.csv": 100, "batch_0000002.csv": 1}
    assert data["skipped_duplicates"] == [duplicate]
