import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from humancoin_datasets.upload_data.tashizhineng import run


class TashizhinengUploadTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.batch = Path(directory.name)
        self.sample = self.batch / "worldcode_sample"
        self.destination = "ks3://test-bucket/tashizhineng"
        self.labels = ["--area", "kitchen", "--common-task-name", "pour_task"]
        self.target = self.destination + "/l1_kitchen_pour_task_1920x1536_30fps_6views/worldcode_sample/"
        wrists = ("observation.images.left_wrist_camera_ldl_video", "observation.images.left_wrist_camera_ldr_video",
                  "observation.images.right_wrist_camera_rdl_video", "observation.images.right_wrist_camera_rdr_video")
        self.info = {"features": {
            key: {"dtype": "video", "shape": [1536, 1920, 3], "fps": 30.0}
            for key in (*run.CHEST_VIDEOS, *wrists)
        }}
        self.info["features"]["observation.images.depth_left_chest_video_rectified"] = {"dtype": "video"}
        metadata = self.sample / "meta" / "info.json"
        metadata.parent.mkdir(parents=True)
        metadata.write_text(json.dumps(self.info), encoding="utf-8")

    def test_dry_run_plans_sample_and_batch_without_uploading(self):
        for source in (self.sample, self.batch):
            with self.subTest(source=source), patch.object(run, "KS3") as client, \
                 patch.object(run, "validate_dataset_load") as validate, redirect_stdout(io.StringIO()) as output:
                status = run.main(["--batch-dir", str(source), "--destination", self.destination,
                                   *self.labels, "--dry-run"])
                self.assertEqual(status, 0)
                self.assertIn(f"{self.sample} -> {self.target}", output.getvalue())
                client.assert_not_called()
                validate.assert_not_called()

    def test_plan_requires_labels_and_uses_annotation_when_available(self):
        with self.assertRaisesRegex(ValueError, "--area"):
            run.plan(self.batch, self.destination)
        annotation = self.sample / "annotation" / "episode_000000_structured.json"
        annotation.parent.mkdir()
        annotation.write_text(json.dumps({"scene_classification": {"area": "office"},
                                          "common_task_name": "organize_task"}), encoding="utf-8")
        item, = run.plan(self.batch, self.destination, "kitchen", "pour_task")
        self.assertEqual(item[1], self.destination + "/l1_office_organize_task_1920x1536_30fps_6views/worldcode_sample/")

    def test_upload_validates_sample_then_uses_the_same_target(self):
        with patch.object(run, "KS3") as client, patch.object(run, "validate_dataset_load") as validate, \
             redirect_stdout(io.StringIO()):
            upload = client.return_value.upload_directory

            def upload_after_validation(*args, **kwargs):
                validate.assert_called_once_with(self.sample, "HumanCOIN/worldcode_sample", self.info,
                                                  mode='sampled')
                return {"files": 1, "destination_uri": self.target}

            upload.side_effect = upload_after_validation
            self.assertEqual(run.main(["--batch-dir", str(self.sample), "--destination", self.destination,
                                       *self.labels]), 0)
            upload.assert_called_once_with(self.sample, self.target, recursive_copy=True)


if __name__ == "__main__":
    unittest.main()
