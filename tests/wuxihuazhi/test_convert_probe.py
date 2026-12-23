import importlib.util
from pathlib import Path
import subprocess

import pytest

CONVERTER = (Path(__file__).resolve().parents[2]
             / "third_party/Multi-Frequency-LeRobot/format_convert/wuxihuazhi/convert_wuxihuazhi.py")
spec = importlib.util.spec_from_file_location("convert_wuxihuazhi", CONVERTER)
convert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert)


def test_video_description_reads_headers_without_counting_frames(monkeypatch, tmp_path):
    seen = {}

    def fake_run(command, **kwargs):
        seen["command"] = command
        class Result:
            returncode = 0
            stdout = (
                '{"streams":[{"width":3840,"height":1200,"codec_name":"hevc",'
                '"pix_fmt":"yuv420p","avg_frame_rate":"30/1"}]}'
            )
            stderr = ""
        return Result()

    monkeypatch.setattr(convert.subprocess, "run", fake_run)
    info = convert.video_description(tmp_path / "rgb.mp4", "ffprobe")
    assert "-count_frames" not in seen["command"]
    assert "nb_read_frames" not in " ".join(seen["command"])
    assert info == dict(width=3840, height=1200, codec="hevc", pix_fmt="yuv420p", fps=30.0)


def test_cpu_quota_prefers_cgroup_limit(monkeypatch, tmp_path):
    cpu_max = tmp_path / "cpu.max"
    cpu_max.write_text("1600000 100000\n", encoding="utf-8")
    monkeypatch.setattr(convert, "Path", lambda value: cpu_max if str(value) == "/sys/fs/cgroup/cpu.max" else Path(value))
    assert convert.cpu_quota() == 16


def test_decode_sbs_frames_reads_every_source_frame(tmp_path):
    video = tmp_path / "rgb.mp4"
    encoded = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "color=c=red:s=3840x1200:r=30",
         "-frames:v", "3", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video)],
        capture_output=True, text=True)
    if encoded.returncode:
        pytest.skip(encoded.stderr.strip() or "ffmpeg cannot create a test video")
    frames = list(convert.decode_sbs_frames(video, "ffmpeg", 1))
    assert len(frames) == 3
    assert frames[0].shape == (1200, 3840, 3)
