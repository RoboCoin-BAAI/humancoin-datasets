"""Run one BodenAI batch or an inclusive range."""

import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-batch", "--start_batch", type=int)
    parser.add_argument("--end-batch", "--end_batch", type=int)
    args, pipeline_args = parser.parse_known_args()
    pipeline = Path(__file__).with_name("pipeline.py")
    has_batch_id = any(arg.split("=", 1)[0] == "--batch-id" for arg in pipeline_args)
    if args.start_batch is None and args.end_batch is None:
        if not has_batch_id:
            parser.error(
                "Provide --batch-id N, or --start-batch/--end-batch "
                "(example: --start-batch 1 --end-batch 190 --delete-local)")
        return subprocess.call([sys.executable, "-u", str(pipeline), *pipeline_args])
    if args.start_batch is None or args.end_batch is None:
        parser.error("--start-batch and --end-batch must be supplied together")
    if not 1 <= args.start_batch <= args.end_batch:
        parser.error("Require 1 <= start-batch <= end-batch")
    if has_batch_id:
        parser.error("Do not combine --batch-id with a batch range")
    failed = []
    for batch in range(args.start_batch, args.end_batch + 1):
        print(f"=== batch {batch}: start {datetime.now().isoformat()} ===", flush=True)
        result = subprocess.call([
            sys.executable, "-u", str(pipeline), "--batch-id", str(batch), *pipeline_args,
        ])
        print(f"=== batch {batch}: exit {result} {datetime.now().isoformat()} ===", flush=True)
        if result:
            failed.append(batch)
    print(f"Batches with errors: {failed}", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
