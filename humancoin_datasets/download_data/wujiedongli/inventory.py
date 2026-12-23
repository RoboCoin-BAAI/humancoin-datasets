"""Write single-column KS3 CSVs with 100 Wujiedongli task directories per batch."""

import argparse
from pathlib import Path
import re
import subprocess

from humancoin_datasets.download_data.jianzhi.inventory import write_batches


SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/wujiedongli/"
TASK = re.compile(r"task-[0-9]+")


def is_task_source(uri):
    return uri.startswith(SOURCE) and uri.endswith("/") and bool(TASK.fullmatch(uri[len(SOURCE):-1]))


def discover(source, tool, config):
    command = [str(tool), "-c", str(config), "-L", "EN", "--loglevel=off",
               "--disable-endpoint-redirect", "--connect-timeout=8", "--read-timeout=30"]
    listing = subprocess.check_output([*command, "ls", SOURCE, "-d"], encoding="utf-8")
    tasks = set()
    for line in listing.splitlines():
        uri = line.strip()
        if uri.startswith(source) and is_task_source(uri):
            tasks.add(uri)
    if not tasks:
        raise ValueError(f"No task directories found under {source}")
    return sorted(tasks)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source", default=SOURCE, help="Wujiedongli root or one task-* prefix")
    parser.add_argument("--ks3-tool", type=Path, default=Path("/opt/ks3/ks3util-2.18"))
    parser.add_argument("--ks3-config", type=Path)
    args = parser.parse_args(argv)
    source = args.source.rstrip("/") + "/"
    if not re.fullmatch(re.escape(SOURCE) + rf"(?:{TASK.pattern}/)?", source):
        parser.error("--source must be the Wujiedongli root or one task-* prefix")
    output = args.output_dir.expanduser()
    if list(output.glob("batch_*.csv")) or (output / "inventory.json").exists():
        parser.error("Output already contains an inventory; use a new output directory")

    tool = args.ks3_tool.expanduser()
    if tool == Path("/opt/ks3/ks3util-2.18") and not tool.is_file():
        tool = "ks3util"
    config = args.ks3_config or next((p for p in (
        Path("/opt/ks3/ks3util-config-team"), Path.home() / "ks3/ks3util-config-pwm",
    ) if p.is_file()), Path.home() / ".ks3utilconfig")
    tasks = discover(source, tool, config.expanduser())
    batches = write_batches(output, tasks, 100, {"source": source, "unit": "task directory"},
                            record_key="tasks")
    print(f"共 {len(tasks)} 个 task，生成 {len(batches)} 个批次：{output}")


if __name__ == "__main__":
    main()
