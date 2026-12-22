import json
from pathlib import Path

from scripts.wuxihuazhi import annotate
from review.standard import validate_final
from review.structured_draft import build


def annotation():
    return dict(schema_version="1.0", episode_dir=None,
                source=dict(file="source.json", sha256="a" * 64), timesteps_s=[], finish_reason="stop",
                objects=[], scene=None, subtask=[], task_description=None, key_events=[],
                state_changes=[], tasks=[], scene_graph=[], recovery=[], instruction_variants=[],
                data_issues=[], viewpoint="first_person", performance_review=None, task_name=None,
                common_task_name="other_task", actions=dict(vocabulary=[]),
                scene_classification=dict(category="other", area="other", original_description=None))


def stitched_annotation():
    source = annotation()
    source["subtask"] = [dict(
        start_s=0, end_s=2, action=["wash"], object="cup",
        source_piece=dict(index=1, t0_s=0.0, t1_s=209.6),
        joined_from=[dict(start_s=0, end_s=2)])]
    source["key_events"] = [dict(
        t_s=1.5, label="cup washed", kind="success", outcome="success",
        source_piece=dict(index=1, t0_s=0.0, t1_s=209.6))]
    source["tasks"] = [dict(
        start_s=0, end_s=2, task="wash cup", objects=["cup"], outcome="success",
        success_predicate="cup is clean", completed_at_s=2, note=None,
        source_piece=dict(index=2, t0_s=209.6, t1_s=420.0),
        joined_from=[dict(task="wash cup")])]
    source["data_issues"] = [dict(
        issue="hands leave the frame", category="observability_loss",
        severity="low", t_s=1.0, evidence="head camera",
        part=1, parts=[1, 2])]
    return source


def test_project_standard_drops_stitch_metadata_and_keeps_schema_fields():
    projected = annotate.project_standard(stitched_annotation())
    assert "source_piece" not in projected["subtask"][0]
    assert "joined_from" not in projected["subtask"][0]
    assert "source_piece" not in projected["key_events"][0]
    assert "source_piece" not in projected["tasks"][0]
    assert "joined_from" not in projected["tasks"][0]
    assert projected["data_issues"][0] == dict(
        issue="hands leave the frame", category="observability_loss",
        severity="low", t_s=1.0, evidence="head camera")
    draft = build(projected)
    validate_final(draft)
    assert "source_piece" not in draft["subtask"][0]


def test_unprojected_stitch_metadata_fails_shared_draft_validation():
    import pytest
    with pytest.raises(Exception, match="source_piece"):
        build(stitched_annotation())


def test_prepare_structured_input_projects_run_final_without_rewriting_it(tmp_path):
    source = tmp_path / "episode_000000.json"
    payload = dict(parse_ok=True, labels=dict(
        scene=dict(setting="workshop", objects=[]),
        timeline=[dict(start_s=0, end_s=2, action="wash cup",
                       source_piece=dict(index=1, t0_s=0.0, t1_s=209.6))],
        key_events=[dict(t_s=1.0, label="done", kind="success", outcome="success",
                         source_piece=dict(index=1, t0_s=0.0, t1_s=209.6))],
        tasks=[dict(start_s=0, end_s=2, task="wash cup", objects=["cup"], outcome="success",
                    success_predicate="clean", completed_at_s=2,
                    source_piece=dict(index=1, t0_s=0.0, t1_s=209.6))],
        data_issues=[dict(issue="blur", category="image_quality", severity="low",
                          t_s=1.0, evidence="frame", part=1)]))
    source.write_text(json.dumps(payload), encoding="utf-8")
    prepared = annotate.prepare_structured_input(source)
    draft = build(prepared)
    validate_final(draft)
    saved = json.loads(source.read_text(encoding="utf-8"))
    assert saved["labels"]["timeline"][0]["source_piece"]["index"] == 1
    assert saved["labels"]["data_issues"][0]["part"] == 1
    assert "source_piece" not in draft["subtask"][0]
    assert "part" not in draft["data_issues"][0]


def test_reusable_labels_accept_stitched_output_without_run_json(tmp_path):
    job = tmp_path / "job"
    output = job / "run_final" / "out"
    output.mkdir(parents=True)
    (output / "episode_000000.json").write_text(json.dumps(dict(
        parse_ok=True, labels=dict(timeline=[]))), encoding="utf-8")
    assert annotate.reusable_labels(job)
    assert not (job / "run_final" / "run.json").exists()


def test_label_command_disables_shared_structured_extraction():
    command = annotate.label_command(dict(command=["python", "-m", "review", "--no-board"]))
    assert command[-1] == "--no-structured"
    assert annotate.label_command(dict(command=command)) == command
