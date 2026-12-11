import json

from humancoin_datasets.download_data.base.run import read_batch
from humancoin_datasets.download_data.wujiedongli import inventory


def test_batches_contain_whole_task_directories(tmp_path, monkeypatch):
    source = inventory.SOURCE
    tasks = [f"{source}task-{i:03d}/" for i in range(101)]
    listing = "\n".join([
        *reversed(tasks), tasks[0], tasks[0] + "data/", source + "batch_csv/",
        source + ".transfer-probes/", source + "task-invalid/",
    ])

    def ks3(argv, **kwargs):
        assert argv[-3:] == ["ls", source, "-d"]
        return listing

    monkeypatch.setattr(inventory.subprocess, "check_output", ks3)
    inventory.main(["--output-dir", str(tmp_path)])
    for number, expected in enumerate((tasks[:100], tasks[100:]), 1):
        path = tmp_path / f"batch_{number:07d}.csv"
        assert read_batch(path) == expected
    manifest = json.loads((tmp_path / "inventory.json").read_text())
    assert manifest["total_tasks"] == 101
    assert manifest["tasks"] == tasks
