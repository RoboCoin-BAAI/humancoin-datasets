import pytest

from humancoin_datasets.download_data.qiyuxiyin.inventory import (
    bare_hand_unit,
    candidate_device_unit,
    dataset_rows,
    load_bare_hand_allowlist,
    local_directory_name,
    unit_device,
)


SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/qiyuxiyin/"
BARE_UNIT = "recording_primary_box-20260926-f37b_20261015_151828_01__master-000"


def review():
    return {
        "retained_units": [
            {
                "unit_id": BARE_UNIT,
                "status": "delivered",
                "episodes": 2,
                "archive_parts": [
                    {"key": ("deliveries/raw21_nonfactory_20261103/sources/"
                             f"{BARE_UNIT}/dataset.tar.part-000")},
                    {"key": ("deliveries/raw21_nonfactory_20261103/sources/"
                             f"{BARE_UNIT}/dataset.tar.part-001")},
                ],
            },
            {
                "unit_id": "recording_primary_box-20260916-d6e1_20261006_064700_02__master-000",
                "status": "delivered",
                "episodes": 4,
                "archive_parts": [
                    {"key": ("deliveries/raw21_nonfactory_20261103/sources/"
                             "recording_primary_box-20260916-d6e1_20261006_064700_02__master-000/"
                             "dataset.tar.part-000")},
                ],
            },
            {
                "unit_id": "recording_primary_box-20260916-89e7_20261029_085433_01__master-000",
                "status": "delivered",
                "episodes": 8,
                "archive_parts": [
                    {"key": ("deliveries/raw21_emg_topup_20261106/sources/"
                             "recording_primary_box-20260916-89e7_20261029_085433_01__master-000/"
                             "dataset.tar.part-000")},
                ],
            },
            {
                "unit_id": "recording_primary_box-20260926-7b2a_20261006_173728__master-000",
                "status": "delivered",
                "episodes": 3,
                "archive_parts": [
                    {"key": ("deliveries/raw21_nonfactory_20261103/sources/"
                             "recording_primary_box-20260926-7b2a_20261006_173728__master-000/"
                             "dataset.tar.part-000")},
                ],
            },
            {
                "unit_id": "recording_primary_box-20260810-237d_20261029_115110_01__master-000",
                "status": "delivered",
                "episodes": 1,
                "archive_parts": [
                    {"key": ("deliveries/raw21_nonfactory_20261103/sources/"
                             "recording_primary_box-20260810-237d_20261029_115110_01__master-000/"
                             "dataset.tar.part-000")},
                ],
            },
        ],
        "reused_pilot": [{
            "episodes": 1,
            "receipt": {"object": ("delivery-pilots/raw21_20261102/actual-v21-20261103/"
                                   "recording_primary_box-20260810-237d_20261011_130903_01.tar")},
        }],
    }


def test_local_names_keep_the_unit_id_and_the_pilot_stem():
    unit = SOURCE + "deliveries/drop/sources/recording_primary_box-20260926-f37b_20261015_151828_01__master-000/"
    pilot = SOURCE + "delivery-pilots/raw/recording_primary_box-20260810-237d_20261011_130903_01.tar"
    assert local_directory_name(unit) == "recording_primary_box-20260926-f37b_20261015_151828_01__master-000"
    assert local_directory_name(pilot) == "recording_primary_box-20260810-237d_20261011_130903_01"
    assert local_directory_name(SOURCE + "batch_csv/") is None


def test_candidate_devices_still_need_unit_evidence():
    assert unit_device(BARE_UNIT) == "f37b"
    assert candidate_device_unit(
        f"deliveries/raw21_nonfactory_20261103/sources/{BARE_UNIT}/dataset.tar.part-000",
        BARE_UNIT)
    assert not candidate_device_unit(
        "deliveries/raw21_emg_topup_20261106/sources/recording_primary_box-20260916-89e7_x/dataset.tar.part-000",
        "recording_primary_box-20260916-89e7_20261029_085433_01__master-000")
    assert not candidate_device_unit(
        "deliveries/raw21_nonfactory_20261103/sources/recording_primary_box-20260926-7b2a_x/dataset.tar.part-000",
        "recording_primary_box-20260926-7b2a_20261006_173728__master-000")


def test_allowlist_keeps_only_screened_bare_units(tmp_path):
    screen = tmp_path / "bare_hand_units.json"
    screen.write_text(
        '{"bare_hand_unit_ids": ["' + BARE_UNIT + '"], "method": "test"}\n',
        encoding="utf-8")
    allowlist, payload = load_bare_hand_allowlist(screen)
    assert payload["method"] == "test"
    assert bare_hand_unit("deliveries/raw21_nonfactory_20261103/x/dataset.tar.part-000", BARE_UNIT, allowlist)
    assert not bare_hand_unit(
        "deliveries/raw21_nonfactory_20261103/x/dataset.tar.part-000",
        "recording_primary_box-20260916-d6e1_20261006_064700_02__master-000",
        allowlist)
    rows, episodes, skipped = dataset_rows(SOURCE, review(), allowlist)
    assert episodes == 2
    assert rows == [SOURCE + f"deliveries/raw21_nonfactory_20261103/sources/{BARE_UNIT}/"]
    assert skipped == {
        "emg_topup_or_other_delivery": 1,
        "gloved_nonfactory_devices": 1,
        "unchecked_nonfactory_devices": 1,
        "not_on_hand_screen_allowlist": 1,
        "reused_pilots": 1,
    }


def test_split_archive_is_rejected():
    payload = review()
    payload["retained_units"][0]["archive_parts"][1]["key"] = (
        f"deliveries/raw21_nonfactory_20261103/other/{BARE_UNIT}/dataset.tar.part-001")
    with pytest.raises(ValueError, match="split across directories"):
        dataset_rows(SOURCE, payload, frozenset({BARE_UNIT}))
