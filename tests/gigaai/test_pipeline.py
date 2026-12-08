import importlib.util
import io
import json
from argparse import Namespace
from pathlib import Path

from humancoin_datasets.upload_data.gigaai.run import plan


STEM = "019d4f4c-5f53-75be-80c8-b6eea76083cc_0641-0711"


def pipeline_module():
    path = Path(__file__).resolve().parents[2] / "scripts/gigaai/pipeline.py"
    spec = importlib.util.spec_from_file_location("gigaai_pipeline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_publish_path_uses_rectified_left_resolution(tmp_path):
    dataset = tmp_path / STEM
    (dataset / "annotation").mkdir(parents=True)
    (dataset / "meta").mkdir()
    (dataset / "annotation/episode_000000_structured.json").write_text(json.dumps({
        "scene_classification": {"area": "factory"},
        "common_task_name": "assembly_task",
        "task_name": "assemble_parts",
    }), encoding="utf-8")
    (dataset / "meta/info.json").write_text(json.dumps({
        "fps": 30,
        "features": {
            "observation.images.head_left_rectified": {
                "dtype": "video", "shape": [1166, 1920, 3], "fps": 30},
            "observation.images.head_right_rectified": {
                "dtype": "video", "shape": [1166, 1920, 3], "fps": 30},
        },
    }), encoding="utf-8")
    item, = plan(dataset, "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/gigaai/gigaai_humancoin/")
    assert item["destination"].endswith(
        "l1_factory_assembly_task_1920x1166_30fps_2views/"
        f"l1_factory_assemble_parts_{STEM}/")


def test_annotation_samples_one_frame_per_second(tmp_path, monkeypatch):
    module = pipeline_module()
    captured = {}

    def fake(arguments, stream=None, env=None):
        captured["args"] = [str(item) for item in arguments]

    monkeypatch.setattr(module, "command", fake)
    converted = tmp_path / "converted"
    converted.mkdir()
    args = Namespace(python="python", model="qwen3.7-plus", sample_fps=1.0,
                     ffprobe="ffprobe", ffmpeg="ffmpeg")
    try:
        module.run_logged_stage("annotate", args, tmp_path / "clip.mcap", converted, io.StringIO())
    except FileNotFoundError:
        pass
    index = captured["args"].index("--sample-fps")
    assert captured["args"][index + 1] == "1"


def test_convert_blurs_before_annotation():
    module = pipeline_module()
    assert "blur" not in module.STAGES
    assert module.STAGES.index("convert") < module.STAGES.index("load")
    assert module.STAGES.index("load") < module.STAGES.index("annotate")
    assert module.STAGES.index("annotate") < module.STAGES.index("upload")


def test_convert_command_passes_face_weights(tmp_path, monkeypatch):
    module = pipeline_module()
    captured = {}

    def fake(arguments, stream=None, env=None):
        captured["args"] = [str(item) for item in arguments]
        captured["env"] = env

    monkeypatch.setattr(module, "command", fake)
    converted = tmp_path / "clip"
    weights = tmp_path / "face.pt"
    weights.write_bytes(b"x")
    args = Namespace(python="python", ffprobe="ffprobe", ffmpeg="ffmpeg",
                     face_weights=weights, blur_device="cuda", blur_threads=2, blur_gpu="0")
    module.run_logged_stage("convert", args, tmp_path / "clip.mcap", converted, io.StringIO())
    assert "--face-weights" in captured["args"]
    assert captured["args"][captured["args"].index("--face-weights") + 1] == str(weights)
    assert captured["args"][captured["args"].index("--blur-device") + 1] == "cuda"
    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == "0"


def test_convert_reuse_requires_privacy_mask(tmp_path):
    module = pipeline_module()
    converted = tmp_path / "clip"
    (converted / "meta").mkdir(parents=True)
    (converted / "meta/info.json").write_text("{}", encoding="utf-8")
    assert not module.stage_complete("convert", tmp_path / "clip.mcap", converted)
    (converted / "calibrations").mkdir()
    (converted / module.PRIVACY_MASK).write_text("{}", encoding="utf-8")
    assert module.stage_complete("convert", tmp_path / "clip.mcap", converted)


def test_existing_convert_gets_post_privacy(tmp_path, monkeypatch):
    module = pipeline_module()
    converted = tmp_path / "clip"
    (converted / "meta").mkdir(parents=True)
    (converted / "meta/info.json").write_text("{}", encoding="utf-8")
    seen = {}

    def fake_blur(clip, args):
        seen["clip"] = clip
        (clip / "calibrations").mkdir(exist_ok=True)
        (clip / module.PRIVACY_MASK).write_text("{}", encoding="utf-8")
        return ["completed", "completed"]

    monkeypatch.setattr(module, "blur_clip", fake_blur)
    args = Namespace(blur_state=tmp_path / "state", face_weights=tmp_path / "face.pt",
                     blur_device="cpu", blur_threads=1, ffmpeg="ffmpeg", ffprobe="ffprobe")
    assert module.run_logged_stage("convert", args, tmp_path / "clip.mcap", converted, io.StringIO()) == [
        "completed", "completed"]
    assert seen["clip"] == converted
