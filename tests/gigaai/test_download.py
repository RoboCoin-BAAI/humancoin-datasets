import pytest

from humancoin_datasets.download_data.gigaai.download import read_clip_batch


SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/gigaai/"
CLIP = SOURCE + "019eb623-e8ff-7ea1-9de0-f8f818d59fd9/019eb623-e8ff-7ea1-9de0-f8f818d59fd9_0143-0213.mcap"


def test_read_clip_batch_keeps_the_mcap_uri(tmp_path):
    path = tmp_path / "batch_0000001.csv"
    path.write_text("目标路径\n" + CLIP + "\n", encoding="utf-8-sig")
    assert read_clip_batch(path) == [CLIP]


def test_read_clip_batch_rejects_a_directory(tmp_path):
    path = tmp_path / "batch_0000001.csv"
    path.write_text("目标路径\n" + SOURCE + "batch_csv/\n", encoding="utf-8-sig")
    with pytest.raises(ValueError, match="Invalid KS3 path"):
        read_clip_batch(path)


def test_read_clip_batch_rejects_a_non_clip(tmp_path):
    path = tmp_path / "batch_0000001.csv"
    path.write_text("目标路径\n" + SOURCE + "019eb623-e8ff-7ea1-9de0-f8f818d59fd9/notes.txt\n",
                    encoding="utf-8-sig")
    with pytest.raises(ValueError, match="not a GigaAI clip"):
        read_clip_batch(path)


def test_read_clip_batch_rejects_a_duplicate_stem(tmp_path):
    path = tmp_path / "batch_0000001.csv"
    other = CLIP.replace("019eb623-e8ff-7ea1-9de0-f8f818d59fd9/", "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee/", 1)
    path.write_text("目标路径\n" + CLIP + "\n" + other + "\n", encoding="utf-8-sig")
    with pytest.raises(ValueError, match="Duplicate clip"):
        read_clip_batch(path)
