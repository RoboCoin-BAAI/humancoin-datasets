"""Export Zhangyudongli episode paths in batches of 100."""

import argparse
from pathlib import Path
import re
import subprocess

from humancoin_datasets.download_data.jianzhi.inventory import write_batches


SOURCE = (
    "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/"
    "zhangyudongli/synapx_dataset_v1/episodes/"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ks3-tool", default="/opt/ks3/ks3util-2.18")
    parser.add_argument("--ks3-config", default="/opt/ks3/ks3util-config-team")
    args = parser.parse_args()

    result = subprocess.run(
        [args.ks3_tool, "-c", args.ks3_config, "ls", SOURCE, "-d", "-L", "EN",
         "--loglevel=off"],
        stdout=subprocess.PIPE, encoding="utf-8", check=True,
    )
    episode_uri = re.compile(re.escape(SOURCE) + r"[0-9]+/")
    paths = sorted({uri for line in result.stdout.splitlines()
                    if episode_uri.fullmatch(uri := line.strip())})
    if not paths:
        parser.error(f"No numeric episode directories found under {SOURCE}")

    batches = write_batches(args.output_dir, paths, 100,
                            {"source": SOURCE, "unit": "episode directory"})
    print(f"Saved {len(paths)} episodes in {len(batches)} CSVs -> {args.output_dir}")


if __name__ == "__main__":
    main()
