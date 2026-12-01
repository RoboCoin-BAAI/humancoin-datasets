import pytest

from review.structured_draft import build, normalize_record
from test_base_review import annotation


def test_object_list_and_punctuated_destination_survive_validation():
    source = annotation()
    source['subtask'] = [dict(
        start_s=0, end_s=2, action='move',
        object=['green toy car', 'red toy car', 'blue toy car'],
        **{' “destination”, ': None},
    )]
    result = build(source)
    row = result['subtask'][0]
    assert row['object'] == 'green toy car; red toy car; blue toy car'
    assert row['destination'] is None
    assert ' “destination”, ' not in row
    assert isinstance(source['subtask'][0]['object'], list)
    assert build(result) == result


def test_outcome_cleanup_retains_original_input(monkeypatch):
    # Isolate normalization from unrelated event fields required by the schema.
    monkeypatch.setattr('review.standard.validate_final', lambda value: None)
    source = annotation()
    source['key_events'] = [{'outcome': ' “success'}]
    assert build(source)['key_events'][0]['outcome'] == 'success'
    assert source['key_events'][0]['outcome'] == ' “success'


def test_conflicting_keys_are_not_silently_overwritten():
    with pytest.raises(ValueError, match='Conflicting'):
        normalize_record({'destination': 'table', ' “destination”, ': 'bin'}, {'destination'})
    assert normalize_record({'unknown': 1}, {'destination'}) == {'unknown': 1}
