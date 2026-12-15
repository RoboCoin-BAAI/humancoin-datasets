"""Monitor the six Wujiedongli batches inventoried on 2026-12-14."""
import argparse
from datetime import datetime, timedelta
from pathlib import Path
import re
import time
from zoneinfo import ZoneInfo

TOTALS = (7828, 6752, 7247, 6198, 5874, 3270)
EPISODE = re.compile(r"(task-\d+)[-_](episode_\d+)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    pid_file = args.log.with_suffix(".pid")
    pid = int(pid_file.read_text())
    started = pid_file.stat().st_mtime
    batch = 0
    done, uploaded, active, failures = set(), set(), set(), set()
    print(f"监控 PID {pid} | 北京时间 | 共 {sum(TOTALS)} 条 episode | 每 10 秒刷新", flush=True)
    with args.log.open("rb") as log:
        while True:
            try:
                running = b"scripts/wujiedongli/pipeline.py" in Path(f"/proc/{pid}/cmdline").read_bytes()
            except FileNotFoundError:
                running = False
            while raw := log.readline():
                if running and not raw.endswith(b"\n"):
                    log.seek(-len(raw), 1)
                    break
                line = raw.decode(errors="replace")
                if match := re.match(r"batch_(\d+): \d+ tasks", line):
                    batch = int(match[1])
                    active.clear()
                elif match := re.match(r"Failed ks3://\S+/(task-\d+)/:", line):
                    failures.add((batch, match[1]))
                    active.discard(match[1])
                elif line.startswith("Failed batch_"):
                    print(line.strip(), flush=True)
                elif line.startswith(("task-", "Verified ")) and (match := EPISODE.search(line)):
                    task, episode = match.groups()
                    key = (batch, task, episode)
                    if line.startswith("Verified ") or ": reusing verified KS3 episode at " in line:
                        done.add(key)
                        active.discard(task)
                        if line.startswith("Verified "):
                            uploaded.add(key)
                    elif key not in done:
                        active.add(task)
            now = datetime.now(ZoneInfo("Asia/Shanghai"))
            elapsed = timedelta(seconds=max(0, int(now.timestamp() - started)))
            current = f"batch_{batch:07d} ({batch}/6)" if batch else "扫描 KS3"
            total = TOTALS[batch - 1] if 1 <= batch <= len(TOTALS) else "—"
            ok = sum(key[0] == batch for key in done)
            failed = sum(key[0] == batch for key in failures)
            status = f"运行 {elapsed}" if running else "进程已退出"
            print(f"{now:%H:%M:%S} 当前 {current} | {status} | 本批成功 {ok}/{total} 失败任务 {failed}"
                  f" | 累计成功 {len(done)}/{sum(TOTALS)} 失败任务 {len(failures)}"
                  f" | 上传校验 {len(uploaded)} 复用 {len(done - uploaded)}"
                  f" | 进行中 {len(active) if running else 0} | 剩余 {sum(TOTALS) - len(done)}", flush=True)
            if args.once or not running:
                break
            time.sleep(10)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
