import hashlib
from pathlib import Path

from scripts.zhiyujishi import backfill_imucam as backfill


def test_backfill_uploads_only_missing_yaml_and_reads_it_back(capsys):
    root = "ks3://test-bucket/zhiyujishi/"
    dataset = root + "l1_study_room_pack_task_1920x1180_30fps_2views/l1_study_room_pack_box-186463/"
    target = dataset + backfill.IMUCAM_PATH
    original = {
        dataset + backfill.SOURCE_FILES[0]: b"{}",
        dataset + backfill.SOURCE_FILES[1]: b"resolution: [1920, 1180]\n",
        dataset + "meta/info.json": b"{}",
        **{dataset + f"videos/chunk-000/{key}/episode_000000.mp4": b"video"
           for key in backfill.STEREO_KEYS},
    }

    class Client:
        def __init__(self):
            self.objects_by_uri = original.copy()
            self.reads = []
            self.writes = []

        def objects(self, uri):
            return [dict(uri=key, size=len(data), etag=hashlib.md5(data).hexdigest())
                    for key, data in self.objects_by_uri.items() if key.startswith(uri)]

        def copy(self, source, destination):
            self.reads.append(source)
            Path(destination).write_bytes(self.objects_by_uri[source])

        def _run(self, args):
            assert args[0] == "cp" and args[2:6] == [target, "-u", "--update-rule", "1"]
            self.writes.append(target)
            self.objects_by_uri.setdefault(target, Path(args[1]).read_bytes())

    def generate(source, rectification):
        assert source == b"{}"
        return {"cam0": rectification}

    client = Client()
    options = dict(recording_id="186463", workers=1)
    assert backfill.backfill(client, root, generate, apply=False, **options) == 0
    assert not client.writes and "ready=1" in capsys.readouterr().out
    assert backfill.backfill(client, root, generate, apply=True, **options) == 0
    assert client.reads[-1] == target and client.writes == [target]
    assert client.objects_by_uri == {**original, target: b"cam0:\n  resolution:\n  - 1920\n  - 1180\n"}
    assert "verified=1" in capsys.readouterr().out
    read_count = len(client.reads)
    assert backfill.backfill(client, root, generate, apply=True, **options) == 0
    assert len(client.reads) == read_count and client.writes == [target]
    assert "exists=1" in capsys.readouterr().out
