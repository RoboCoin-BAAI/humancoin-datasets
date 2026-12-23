"""Suggest task boundaries from timestamped thumbnails using a vision API."""

import argparse
import base64
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


SAMPLE_SECONDS = 10
FRAMES_PER_REQUEST = 8
REQUEST_TIMEOUT = 120


def thumbnail(video, second, ffmpeg):
    result = subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-ss", str(second), "-i", str(video),
         "-map", "0:v:0", "-frames:v", "1", "-vf", "scale=512:-2",
         "-c:v", "mjpeg", "-f", "image2pipe", "-"],
        check=True, capture_output=True,
    )
    if not result.stdout:
        raise ValueError(f"No video frame at {second:.3f}s in {video}")
    return base64.b64encode(result.stdout).decode("ascii")


def request_cuts(url, model, key, video, seconds, ffmpeg):
    content = [{"type": "text", "text": (
        'The frames are in order, ten seconds apart. Identify changes in the '
        'wearer\'s overall task. Keep steps toward the same goal together. '
        'Ignore head movement and brief pauses. Suggest boundaries only between '
        'the supplied frames and use the first timestamp of the new task. '
        'Return only JSON: {"cuts":[{"time_s":90,"reason":"new task"}]}. '
        'Return {"cuts":[]} if no task change is visible.'
    )}]
    for second in seconds:
        content.append({"type": "text", "text": f"Video time: {second:.3f} seconds"})
        content.append({"type": "image_url", "image_url": {
            "url": "data:image/jpeg;base64," + thumbnail(video, second, ffmpeg),
        }})
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = Request(url, headers=headers, data=json.dumps({
        "model": model, "messages": [{"role": "user", "content": content}],
        "max_tokens": 512,
    }).encode("utf-8"))
    for attempt in (1, 2):
        try:
            with urlopen(request, timeout=REQUEST_TIMEOUT) as response:
                message = json.load(response)["choices"][0]["message"]["content"].strip()
            break
        except HTTPError as error:
            if attempt == 2 or error.code not in (408, 429, 500, 502, 503, 504):
                raise RuntimeError(f"Jiazi vision API returned HTTP {error.code}") from error
        except (URLError, TimeoutError) as error:
            if attempt == 2:
                raise RuntimeError(
                    f"Jiazi vision API failed twice for video seconds "
                    f"{seconds[0]:.1f}–{seconds[-1]:.1f} "
                    f"(timeout {REQUEST_TIMEOUT}s per attempt)"
                ) from error
        print(f"Retrying vision request for {seconds[0]:.1f}–{seconds[-1]:.1f}s",
              file=sys.stderr, flush=True)
    if message.startswith("```") and message.endswith("```"):
        message = message.split("\n", 1)[1].rsplit("```", 1)[0]
    cuts = []
    for cut in json.loads(message)["cuts"]:
        second = float(cut["time_s"])
        if seconds[0] < second <= seconds[-1] and math.isfinite(second):
            cuts.append(second)
    return cuts


def vision_settings():
    model = os.environ.get("JIAZI_VISION_MODEL", "").strip() or "qwen3.7-plus"
    url = os.environ.get("JIAZI_VISION_API_URL", "").strip()
    if url:
        return url, model, os.environ.get("JIAZI_VISION_API_KEY", "").strip()

    url = os.environ.get("DASHSCOPE_BASE_URL", "").strip().rstrip("/")
    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not url or not key:
        raise RuntimeError("Set DASHSCOPE_API_KEY and DASHSCOPE_BASE_URL for clips over 180 seconds")
    if not url.endswith("/chat/completions"):
        if urlsplit(url).path in ("", "/"):
            url += "/v1"
        url += "/chat/completions"
    return url, model, key


def suggest_cuts(video, start, end, ffmpeg="ffmpeg"):
    url, model, key = vision_settings()
    seconds = [start + i * SAMPLE_SECONDS
               for i in range(math.ceil((end - start) / SAMPLE_SECONDS))]
    cuts = set()
    # Share a frame across requests so a boundary cannot fall between batches.
    stride = FRAMES_PER_REQUEST - 1
    for offset in range(0, len(seconds) - 1, stride):
        batch = seconds[offset:offset + FRAMES_PER_REQUEST]
        cuts.update(request_cuts(url, model, key, video, batch, ffmpeg))
    return sorted(cuts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    if not 0 <= args.start < args.end < math.inf:
        parser.error("Expected 0 <= start < end")
    print(json.dumps({"cuts_s": suggest_cuts(args.video, args.start, args.end, args.ffmpeg)}))
