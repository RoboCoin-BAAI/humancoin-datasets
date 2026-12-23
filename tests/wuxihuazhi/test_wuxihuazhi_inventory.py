import pytest

from humancoin_datasets.download_data.wuxihuazhi.inventory import (
    REQUIRED_FILES, episodes_in_task, local_directory_name, root_directories, task_directories)

SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/wuxihuazhi/"
PACKAGES = SOURCE + "cloud-packages/"
TASK = PACKAGES + "143424/"
ARTIFACT = "365af084-70c1-4263-8451-6755c2a0f259"
EPISODE = TASK + ARTIFACT + "/episode_000001/"


def listing(*rows):
    lines = ["LastModifiedTime                      Size(B)  StorageClass   ETAG                                  ObjectName"]
    for uri, size in rows:
        lines.append(f"2026-12-08 12:32:56.018 +0800 CST {size:11d}      STANDARD   abc      {uri}")
    return "\n".join(lines)


def full_episode(episode=EPISODE, size=10):
    return [(episode + name, size) for name in REQUIRED_FILES]


def task_files(artifact=ARTIFACT):
    return [(TASK + artifact + ".delivery.json", 573),
            (TASK + artifact + "/task_manifest.json", 285)]


def test_root_scans_cloud_packages_and_skips_other_formats():
    text = "\n".join([SOURCE + "__bench/", PACKAGES, SOURCE + "huazhi-packages/",
                      SOURCE + "task-132/", SOURCE + "batch_csv/"])
    packages, skipped = root_directories(SOURCE, text)
    assert packages == PACKAGES
    assert skipped == [SOURCE + "__bench/", SOURCE + "batch_csv/",
                       SOURCE + "huazhi-packages/", SOURCE + "task-132/"]


def test_unknown_root_directory_stops():
    with pytest.raises(ValueError, match="Unexpected directories"):
        root_directories(SOURCE, "\n".join([PACKAGES, SOURCE + "new-delivery/"]))


def test_task_directories_are_numeric():
    assert task_directories(PACKAGES, "\n".join([TASK, PACKAGES + "143425/"])) == [
        TASK, PACKAGES + "143425/"]
    with pytest.raises(ValueError, match="Unexpected entries"):
        task_directories(PACKAGES, PACKAGES + "notes/")


def test_episode_rows_and_local_name():
    text = listing(*task_files(), *full_episode(), (EPISODE + "derived/qc_signals.csv", 5))
    assert episodes_in_task(TASK, text) == [EPISODE]
    assert local_directory_name(EPISODE) == "143424_episode_000001"


def test_task_without_episodes_is_empty():
    assert episodes_in_task(TASK, listing(*task_files())) == []


def test_missing_required_file_stops():
    rows = [row for row in full_episode() if not row[0].endswith("rgb.mp4")]
    with pytest.raises(ValueError, match="missing"):
        episodes_in_task(TASK, listing(*rows))


def test_empty_file_stops():
    with pytest.raises(ValueError, match="empty files"):
        episodes_in_task(TASK, listing(*full_episode(size=0)))


def test_second_artifact_stops():
    other = "4eff00c8-d13e-430b-a14c-da61b3c4c031"
    rows = full_episode() + full_episode(TASK + other + "/episode_000000/")
    with pytest.raises(ValueError, match="2 artifacts"):
        episodes_in_task(TASK, listing(*rows))


def test_unexpected_object_stops():
    with pytest.raises(ValueError, match="Unexpected object"):
        episodes_in_task(TASK, listing((TASK + "readme.txt", 3)))
