import io
import json
from pathlib import Path
import sys
import urllib.request

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from format_convert.zhiyujishi import convert_zhiyujishi as converter
from format_convert.zhiyujishi.convert_zhiyujishi import rectify_hand, stereo_geometry, structured_annotation


def test_stereo_geometry_and_hand_projection():
    size = (1920, 1200)
    k = np.array([[1020., 0., 959.5], [0., 1020., 599.5], [0., 0., 1.]])
    d = np.array([.03, -.01, 0., 0.])
    r, _ = cv2.Rodrigues(np.array([.001, .013, -.001]))
    transform = np.eye(4)
    transform[:3, :3] = r
    transform[:3, 3] = [-.06, -.0003, .0014]
    intrinsics = dict(camera_model="pinhole", distortion_model="equidistant",
                      distortion_coefficients=d.tolist(), parameters=dict(fx=1020., fy=1020., cx=959.5, cy=599.5))
    attachment = json.dumps(dict(cameras=[dict(id=f"cam{i}", resolution=list(size), intrinsics=intrinsics)
                                          for i in range(2)],
                                 extrinsics=dict(convention="p_to = R * p_from + t", transforms=[
                                     dict(from_frame="cam0", to_frame="cam1", matrix=transform.tolist())])))
    camera_info = {f"head_{side}": [dict(camera_info=dict(frame_id=f"cam{i}", width=size[0], height=size[1],
                    distortion_model="equidistant", k=k.ravel().tolist(), d=d.tolist()))]
                   for i, side in enumerate(("left", "right"))}
    params, maps, left_camera = stereo_geometry(attachment, camera_info)
    assert params["resolution"] == [1600, 900]
    baseline = -params["P2"][0][3] / params["P2"][0][0]
    assert baseline == pytest.approx(np.linalg.norm(transform[:3, 3]))
    assert all(m[0].shape[:2] == tuple(params["resolution"][::-1]) for m in maps)
    xyz = np.tile([.15, .05, .7], (21, 1)).astype(float)
    measured, _ = cv2.fisheye.projectPoints(xyz.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), k, d)
    pixel_spec = dict(image_topic="/ab/cam_0/rgb/compressed", image_width=size[0], image_height=size[1])
    rotated, error = rectify_hand([(100, xyz.ravel())], [(100, measured.ravel())], pixel_spec, left_camera, params)
    expected = cv2.fisheye.undistortPoints(measured, k, d, R=np.array(params["R1"]), P=np.array(params["P1"]))
    np.testing.assert_allclose(rotated.reshape(-1, 3), xyz @ np.array(params["R1"]).T)
    homogeneous = rotated.reshape(-1, 3) @ np.array(params["P1"])[:, :3].T
    np.testing.assert_allclose(homogeneous[:, :2] / homogeneous[:, 2:], expected.reshape(-1, 2), atol=1e-6)
    right = rotated.reshape(-1, 3) @ np.array(params["P2"])[:, :3].T + np.array(params["P2"])[:, 3]
    disparity = (homogeneous[:, 0] - right[:, 0]) / homogeneous[:, 2]
    reconstructed = np.column_stack((expected.reshape(-1, 2), disparity, np.ones(len(disparity)))) @ np.array(params["Q"]).T
    np.testing.assert_allclose(reconstructed[:, :3] / reconstructed[:, 3:], rotated.reshape(-1, 3))
    assert error < 1e-6
    with pytest.raises(ValueError, match="does not match left-image projection"):
        rectify_hand([(100, xyz.ravel())], [(100, measured.ravel() + 10)], pixel_spec, left_camera, params)


@pytest.mark.parametrize("description", ["把书放入托盘", None])
def test_structured_annotation_clips_and_preserves_source_evidence(tmp_path, description):
    valid = dict(startTime=100, endTime=3_000_000_100, verbs=["拿起", "放入"], description=description,
                 objects=["书"], referenceObjects=["托盘"], hand="right")
    invalid = {**valid, "verbs": ["无效"]}
    source = dict(status="completed", annoDetail=dict(timeSegment=dict(segments=[invalid, valid])))
    raw = json.dumps(source).encode()
    result = structured_annotation(tmp_path / "annotation.json", tmp_path / "out", raw, source,
                                   1_000_000_100, 2_000_000_100, "整理")
    row, = result["subtask"]
    assert (row["start_s"], row["end_s"], row["text"], row["arm"], row["object"]) == (
        0, 1, description or "", "right", "书"
    )
    assert row["action"] == [] and row["destination"] is None
    assert result["annotation_provenance"]["source_segments"] == [
        dict(index=1, verbs=valid["verbs"], reference_objects=["托盘"])]


@pytest.mark.parametrize("gateway, missing_id", [(False, False), (True, False), (False, True)])
def test_translate_annotation_uses_argus_api_and_preserves_source_evidence(monkeypatch, gateway, missing_id):
    row = dict(start_s=0.125, end_s=1.5, arm="right", text="拿起书", object="书", action=[])
    evidence = dict(source_segments=[dict(index=3, verbs=["拿起"])])
    annotation = dict(task_description="整理", subtask=[row], annotation_provenance=evidence)
    for name in ("XMSXB_API_KEY", "XMSXB_BASE_URL", "DASHSCOPE_API_KEY", "DASHSCOPE_BASE_URL",
                 "ARGUS_ESTIMATED_CNY_LEDGER"):
        monkeypatch.delenv(name, raising=False)
    prefix = "XMSXB" if gateway else "DASHSCOPE"
    monkeypatch.setenv(f"{prefix}_API_KEY", "test-key")
    monkeypatch.setenv(f"{prefix}_BASE_URL", "https://argus.test/v1")

    def respond(request, timeout):
        assert request.full_url == "https://argus.test/v1/chat/completions" and timeout == 120
        assert request.get_header("Authorization") == "Bearer test-key"
        body = json.loads(request.data)
        assert body["model"] == "qwen3.7-plus" and body["response_format"] == {"type": "json_object"}
        assert ("chat_template_kwargs" in body) == (not gateway)
        message, = body["messages"]
        assert json.loads(message["content"].split("\n", 1)[1]) == {
            "texts": {"0": "整理", "1": "拿起书", "2": "书"}, "glossary": {},
        }
        translations = {"2": "book", "1": "Pick up the book", "0": "Tidy up"}
        if missing_id:
            del translations["1"]
        content = json.dumps(dict(translations=translations))
        return io.BytesIO(json.dumps(dict(choices=[dict(finish_reason="stop", message=dict(content=content))])).encode())

    monkeypatch.setattr(urllib.request, "urlopen", respond)
    if missing_id:
        with pytest.raises(ValueError, match="changed the source text IDs"):
            converter.translate_annotation(annotation, converter.TRANSLATION_MODEL)
        assert annotation["task_description"] == "整理" and row["text"] == "拿起书"
        return
    converter.translate_annotation(annotation, converter.TRANSLATION_MODEL)
    assert annotation["task_description"] == "Tidy up"
    assert (row["text"], row["object"], row["start_s"], row["end_s"], row["arm"]) == (
        "Pick up the book", "book", 0.125, 1.5, "right")
    assert evidence["source_segments"] == [dict(index=3, verbs=["拿起"])]


def test_translate_annotation_rejects_untranslated_result(monkeypatch):
    annotation = dict(task_description="整理", subtask=[], annotation_provenance={})
    monkeypatch.setattr(converter, "translate_texts", lambda texts, model: texts)
    with pytest.raises(ValueError, match="non-English"):
        converter.translate_annotation(annotation, converter.TRANSLATION_MODEL)
    assert annotation["task_description"] == "整理"


def test_missing_task_and_subtask_text_stay_empty(monkeypatch):
    annotation = dict(task_description=None, subtask=[dict(text="", object=None)])

    def unexpected_request(*args, **kwargs):
        pytest.fail("Task summarization requires at least one action description")

    monkeypatch.setattr(converter, "request_qwen_json", unexpected_request)
    converter.translate_annotation(annotation, converter.TRANSLATION_MODEL)
    assert annotation["task_description"] is None


@pytest.mark.parametrize("desc", [None, "186460"])
def test_missing_task_is_summarized_from_subtasks(tmp_path, monkeypatch, desc):
    segment = dict(startTime=0, endTime=1_000_000_000, verbs=["place"],
                   description="Place books in a tray.", objects=["books"], hand="both")
    source = dict(annoDetail=dict(desc=desc, timeSegment=dict(segments=[segment])))
    source_file = tmp_path / "186460" / "annotation.json"
    annotation = structured_annotation(source_file, tmp_path / "out", b"", source, 0, 1_000_000_000, None)
    assert annotation["task_description"] is None

    def summarize(content, model, max_tokens):
        assert json.loads(content.split("\n", 1)[1]) == [segment["description"]]
        assert model == converter.TRANSLATION_MODEL
        return {"task_description": "Organize books in a tray"}

    monkeypatch.setattr(converter, "request_qwen_json", summarize)
    converter.translate_annotation(annotation, converter.TRANSLATION_MODEL)
    assert annotation["task_description"] == "Organize books in a tray"
    assert annotation["annotation_provenance"]["task_description_source"] == "subtasks"


def test_batch_cli_uses_requested_encoder_and_continues_after_failure(tmp_path, monkeypatch):
    source = tmp_path / "source" / "batch_0000001"
    output = tmp_path / "output" / "batch_0000001"
    for name in ("186460", "186461"):
        sample = source / name
        sample.mkdir(parents=True)
        (sample / "data.mcap").touch()
        (sample / "annotation.json").touch()
    calls = []

    def convert(recording, target, *, ffmpeg, translation_model, **kwargs):
        assert translation_model is None
        calls.append((recording, target, ffmpeg))
        if recording.name == "186460":
            raise ValueError("Bad recording")
        return {"output": str(target)}

    encoder = "/opt/ego/bin/ffmpeg"
    monkeypatch.setattr(converter.shutil, "which", lambda command: command)
    monkeypatch.setattr(converter, "convert", convert)
    assert converter.main(["--source", str(source), "--output-dir", str(output), "--ffmpeg", encoder]) == 1
    assert calls == [(source / name, output / name, encoder) for name in ("186460", "186461")]
