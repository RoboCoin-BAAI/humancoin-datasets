import json

import pytest

from humancoin_datasets.download_data.prt import inventory


@pytest.mark.parametrize("copy_etag", ["identical", "changed"])
def test_prt_inventory_batches_chunks_and_checks_copies(tmp_path, monkeypatch, copy_etag):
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
    chunks = [session + "chunk_000/" for session in sessions]
    chunks.insert(1, original + "chunk_001/")
    directories.update({session: [session + "chunk_000/", session + "logs/"]
                        for session in sessions})
    directories[original].insert(0, original + "chunk_001/")

    def ls(command, *, encoding):
        uri = command[4]
        if "-d" in command:
            return "\n".join([uri, *directories[uri]])
        etag = {original: "identical", duplicate: copy_etag}[uri]
        return "\n".join(f"2026-11-07 11:14:01 +0800 CST 5 STANDARD {etag} {uri}{name}/video.mp4"
                         for name in ("chunk_000", "chunk_001"))

    monkeypatch.setattr(inventory.subprocess, "check_output", ls)
    args = ["--output-dir", str(tmp_path)]
    if copy_etag == "changed":
        with pytest.raises(ValueError, match="Session copy differs"):
            inventory.main(args)
        assert list(tmp_path.iterdir()) == []
        return

    inventory.main(args)

    for index, expected in enumerate((chunks[:100], chunks[100:]), 1):
        csv_path = tmp_path / f"batch_{index:07d}.csv"
        assert csv_path.read_bytes().startswith(b"\xef\xbb\xbf")
        assert csv_path.read_text(encoding="utf-8-sig").splitlines() == ["目标路径", *expected]
    data = json.loads((tmp_path / "inventory.json").read_text(encoding="utf-8"))
    assert data["chunks"] == chunks
    assert data["total_chunks"] == len(chunks)
    assert data["batches"] == {"batch_0000001.csv": 100, "batch_0000002.csv": 2}
    assert data["skipped_duplicates"] == [duplicate]
