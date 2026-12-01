"""Write Tashizhineng KS3 download lists with 100 directories per batch."""

import argparse
from pathlib import Path
import subprocess

from humancoin_datasets.download_data.jianzhi.inventory import write_batches


SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/tashizhineng/"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="Local directory for batch CSVs and inventory.json")
    args = parser.parse_args()
    output = args.output_dir.expanduser()

    listing = subprocess.check_output([
        "/opt/ks3/ks3util-2.18", "-c", "/opt/ks3/ks3util-config-team",
        "ls", SOURCE, "-d", "-L", "EN", "--loglevel=off",
    ], encoding="utf-8")

    directories = set()
    for line in listing.splitlines():
        uri = line.strip()
        if not uri.startswith(SOURCE) or not uri.endswith("/"):
            continue
        name = uri[len(SOURCE):-1]
        if name.startswith("worldcode_") and "/" not in name:
            directories.add(uri)

    if not directories:
        raise SystemExit(f"未找到 worldcode_ 开头的一级数据目录：{SOURCE}")

    batches = write_batches(output, sorted(directories), 100, {
        "source": SOURCE, "unit": "directory",
    })
    print(f"共 {len(directories)} 条数据，生成 {len(batches)} 个批次：{output}")


if __name__ == "__main__":
    main()