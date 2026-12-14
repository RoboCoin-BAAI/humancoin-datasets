"""Show the current PRT batch from a background run's log and PID file."""

import argparse
from pathlib import Path
import re
import subprocess
import sys
import time


BATCH_START = re.compile(r"(batch_\d+): (\d+) chunks")
CHUNK_STAGE = re.compile(r"(\S+/chunk_\d+): (.+)")
CHUNK_FAILURE = re.compile(r"Failed ks3://\S+/prt/(\S+/chunk_\d+)/: .*")
STAGES = {
    "downloading": "下载中",
    "converting": "转换中",
    "reusing full conversion": "复用转换结果，校验中",
    "annotating or validating existing annotation": "标注或校验标注中",
    "uploading": "上传中",
    "uploaded and removed local files": "已上传",
    "uploaded": "已上传",
    "already published and verified": "已核验",
}


def read_status(log):
    batch, total, chunks = "等待清单", "—", {}
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            line = line.rstrip("\n")
            if match := BATCH_START.fullmatch(line):
                batch, total = match.groups()
                chunks.clear()
            elif match := CHUNK_FAILURE.fullmatch(line):
                chunks[match[1]] = "失败"
            elif (match := CHUNK_STAGE.fullmatch(line)) and match[2] in STAGES:
                chunks[match[1]] = STAGES[match[2]]
    return batch, total, chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="Log path printed by run_background.sh")
    parser.add_argument("--once", action="store_true", help="Print once and exit")
    args = parser.parse_args()
    log = args.log.expanduser()
    try:
        pid = int(log.with_suffix(".pid").read_text().strip())
        if pid <= 0:
            raise ValueError("PID must be positive")
        while True:
            fields = subprocess.run(["ps", "-p", str(pid), "-o", "stat=,etime=,args="],
                                    capture_output=True, text=True).stdout.split(maxsplit=2)
            running = len(fields) == 3 and fields[0][0] not in "ZX" and "scripts/prt/pipeline.py" in fields[2]
            batch, total, chunks = read_status(log)
            uploaded = sum(stage == "已上传" for stage in chunks.values())
            verified = sum(stage == "已核验" for stage in chunks.values())
            failed = sum(stage == "失败" for stage in chunks.values())
            active = {path: stage for path, stage in chunks.items()
                      if running and stage not in ("已上传", "已核验", "失败")}
            if sys.stdout.isatty() and not args.once:
                print("\033[2J\033[H", end="")
            print(f"PID {pid} | " + (f"运行 {fields[1]} | {fields[0]}" if running else "已停止"))
            print(f"批次 {batch} | 总数 {total}")
            print(f"成功 {uploaded + verified} | 本次上传 {uploaded} | 已发布核验 {verified}"
                  f" | 失败 {failed} | 处理中 {len(active)}")
            print("当前条目：" if active else "当前条目：无")
            for path, stage in sorted(active.items()):
                print(f"  {path}: {stage}")
            sys.stdout.flush()
            if args.once or not running:
                return
            time.sleep(10)
    except (OSError, ValueError) as error:
        parser.exit(1, f"无法读取监控状态：{error}\n")
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
