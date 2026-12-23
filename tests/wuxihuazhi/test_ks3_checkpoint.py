from pathlib import Path

from humancoin_datasets.upload_data.ks3 import KS3
from humancoin_datasets.upload_data.wuxihuazhi.ks3 import WuxihuazhiKS3


def test_shared_copy_does_not_inject_checkpoint_dirs(monkeypatch, tmp_path):
    seen = []

    def fake_run(command, **kwargs):
        seen.append(command)
        class Result:
            returncode = 0
            stdout = ""
            stderr = ""
        return Result()

    monkeypatch.setattr("humancoin_datasets.upload_data.ks3.subprocess.run", fake_run)
    KS3(tmp_path / "ks3util", tmp_path / "config").copy("ks3://bucket/a.mp4", str(tmp_path / "a.mp4"))
    assert "--checkpoint-dir" not in seen[0]
    assert "--output-dir" not in seen[0]


def test_wuxihuazhi_copy_uses_a_private_checkpoint_directory(monkeypatch, tmp_path):
    seen = []

    def fake_run(command, **kwargs):
        seen.append(command)
        class Result:
            returncode = 0
            stdout = ""
            stderr = ""
        return Result()

    monkeypatch.setattr("humancoin_datasets.upload_data.ks3.subprocess.run", fake_run)
    client = WuxihuazhiKS3(tmp_path / "ks3util", tmp_path / "config")
    client.copy("ks3://bucket/a.mp4", str(tmp_path / "a.mp4"))
    client.copy("ks3://bucket/b.mp4", str(tmp_path / "b.mp4"))
    assert len(seen) == 2
    dirs = []
    for command in seen:
        assert "--checkpoint-dir" in command and "--output-dir" in command
        checkpoint = Path(command[command.index("--checkpoint-dir") + 1])
        output = Path(command[command.index("--output-dir") + 1])
        dirs.append(checkpoint)
        assert checkpoint.name == "checkpoint" and output.name == "output"
        assert checkpoint.parent == output.parent
    assert dirs[0] != dirs[1]


def test_wuxihuazhi_listing_does_not_create_checkpoint_dirs(monkeypatch, tmp_path):
    seen = []

    def fake_run(command, **kwargs):
        seen.append(command)
        class Result:
            returncode = 0
            stdout = ""
            stderr = ""
        return Result()

    monkeypatch.setattr("humancoin_datasets.upload_data.ks3.subprocess.run", fake_run)
    WuxihuazhiKS3(tmp_path / "ks3util", tmp_path / "config").objects("ks3://bucket/prefix/")
    assert seen[0][1] == "ls"
    assert "--checkpoint-dir" not in seen[0]
