"""Classify a Zhiyujishi recording by its final Argus labels."""

from humancoin_datasets.upload_data.base.publication import publication_labels
from humancoin_datasets.upload_data.ks3 import prefix


RAW_ANNOTATION = "annotation/raw_episode_000000_structured.json"
DESTINATION = "ks3://baai-eai-pwm/archebase_1000/zhiyujishi_humancoin/"


def plan_recording(sample, info, recording_id, destination):
    group, name = publication_labels(sample, info)
    return prefix(f"{prefix(destination)}{group}/{name}-{recording_id}")
