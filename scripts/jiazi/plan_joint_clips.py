import argparse
import csv
import json
from bisect import bisect_left, bisect_right
from pathlib import Path

parser = argparse.ArgumentParser(description="Plan Jiazi clips using EMG coverage and video timestamps.")
parser.add_argument("--intervals", type=Path, required=True)
parser.add_argument("--maps", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

events = json.loads(args.intervals.read_bytes())
fields = ("event", "clip", "start_s", "end_s", "duration_s", "first_frame", "end_frame_exclusive")
clips = []
for event in events:
    name = event["event"]
    path = args.maps / name / "aligned" / "video_frames.json"
    mapping = json.loads(path.read_bytes())["video_to_delivery"]
    times = [row["delivery_time_s"] if isinstance(row, dict) else row[1] for row in mapping]
    if not times or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError(f"{name}: invalid frame timestamps")
    breaks = [0]
    breaks.extend(i for i in range(1, len(times)) if times[i] - times[i - 1] > 0.05)
    breaks.append(len(times))
    number = 0
    for first, last in zip(breaks, breaks[1:]):
        for start, end in event["valid"]:
            left, right = max(start, times[first]), min(end, times[last - 1])
            if right <= left:
                continue
            begin_frame = bisect_left(times, left, first, last)
            end_frame = min(bisect_left(times, end, first, last),
                            bisect_right(times, right, first, last))
            if begin_frame >= end_frame:
                continue
            number += 1
            clips.append((name, number, left, right, right-left, begin_frame, end_frame))

args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow(fields)
    writer.writerows(clips)
print(f"{len(events)} events, {len(clips)} clips, {sum(row[4] for row in clips)/3600:.4f} hours")
for cutoff in (1, 5, 10, 30):
    kept = [row for row in clips if row[4] >= cutoff]
    print(cutoff, len(kept), round(sum(row[4] for row in kept)/3600, 4))
