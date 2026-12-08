import pytest

from humancoin_datasets.download_data.gigaai.inventory import (
    clips_in_recording, local_directory_name, recording_directories)

SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/gigaai/"
RECORDING = SOURCE + "019eb623-e8ff-7ea1-9de0-f8f818d59fd9/"
CLIP = RECORDING + "019eb623-e8ff-7ea1-9de0-f8f818d59fd9_0143-0213.mcap"


def listing(*rows):
    lines = ["LastModifiedTime                      Size(B)  StorageClass   ETAG                                  ObjectName"]
    for uri, size in rows:
        lines.append(f"2026-11-03 06:56:30.506 +0800 CST {size:11d}      STANDARD   abc      {uri}")
    return "\n".join(lines)


def test_recording_directories_keep_uuid_directories_only():
    text = "\n".join([
        SOURCE + "019eb623-e8ff-7ea1-9de0-f8f818d59fd9/",
        SOURCE + "batch_csv/",
        SOURCE + "docs/",
        SOURCE + "gigaai_humancoin/",
    ])
    recordings, skipped = recording_directories(SOURCE, text)
    assert recordings == [RECORDING]
    assert skipped == [SOURCE + "batch_csv/", SOURCE + "docs/", SOURCE + "gigaai_humancoin/"]


def test_clips_ignore_the_directory_marker():
    text = listing((RECORDING, 0), (CLIP, 116512426))
    assert clips_in_recording(RECORDING, text) == [CLIP]
    assert local_directory_name(CLIP) == "019eb623-e8ff-7ea1-9de0-f8f818d59fd9_0143-0213"


def test_empty_recording_has_no_clips():
    assert clips_in_recording(RECORDING, listing((RECORDING, 0))) == []


def test_unexpected_file_stops_the_recording():
    with pytest.raises(ValueError, match="Unexpected object"):
        clips_in_recording(RECORDING, listing((RECORDING + "notes.txt", 12)))


def test_empty_clip_is_rejected():
    with pytest.raises(ValueError, match="Empty clip"):
        clips_in_recording(RECORDING, listing((CLIP, 0)))
