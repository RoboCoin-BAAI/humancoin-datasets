import csv
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

from scripts.tashizhineng import pipeline


class TashizhinengPipelineTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        name = "worldcode_sample"
        batch = "batch_0000001"
        self.raw = root / "raw" / batch / name
        self.converted = root / "converted" / batch / name
        self.report = root / "report" / batch
        self.source = pipeline.SOURCE + name + "/"
        self.destination = "ks3://test-bucket/publish/"
        self.target = self.destination + "l1_kitchen_pour_task_1920x1536_30fps_6views/" + name + "/"
        batch_csv = root / "batch.csv"
        with batch_csv.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows([("目标路径",), (self.source,)])
        self.arguments = ["--batch-id", "1", "--batch-csv", str(batch_csv), "--destination", self.destination,
                          "--raw-root", str(root / "raw"), "--output-root", str(root / "converted"),
                          "--report-root", str(root / "report")]

    def download(self, source):
        self.assertEqual(source, self.source)
        self.raw.mkdir(parents=True)
        (self.raw / "source").write_bytes(b"payload")
        (self.raw / pipeline.RECEIPT).write_text(json.dumps({"source": source, "files": {"source": 7}}))

    def run_stage(self, command, log, *, cwd):
        if log.name.endswith("_convert.log"):
            metadata = self.converted / "meta/info.json"
            metadata.parent.mkdir(parents=True)
            cameras = ("observation.images.left_chest_video_rectified",
                       "observation.images.right_chest_video_rectified",
                       "observation.images.left_wrist_camera_ldl_video", "observation.images.left_wrist_camera_ldr_video",
                       "observation.images.right_wrist_camera_rdl_video", "observation.images.right_wrist_camera_rdr_video")
            features = {key: {"dtype": "video", "shape": [1536, 1920, 3], "fps": 30.0} for key in cameras}
            metadata.write_text(json.dumps({"features": features}))
        elif log.name.endswith("_annotate.log"):
            video = command[command.index("--data") + 1]
            self.assertIn("/observation.images.left_chest_video_rectified/", video)
            annotation = self.converted / "annotation/episode_000000_structured.json"
            annotation.parent.mkdir()
            annotation.write_text(json.dumps({"scene_classification": {"area": "kitchen"},
                                              "common_task_name": "pour_task"}))

    def test_local_csv_preview_does_not_process_samples(self):
        with patch.object(pipeline, "KS3") as client, patch.object(pipeline, "process_sample") as process, \
             redirect_stdout(io.StringIO()) as output:
            self.assertEqual(pipeline.main([*self.arguments, "--dry-run", "--delete-local"]), 0)
            self.assertIn(self.source, output.getvalue())
            process.assert_not_called()
            self.assertEqual(client.return_value.mock_calls, [])
            self.assertFalse(self.report.exists())

    def test_range_includes_both_ends_and_continues_after_failed_batch(self):
        visited = []

        def sources(args, client):
            visited.append((args.batch_id, args.workers, args.jobs))
            if args.batch_id == "batch_0000006":
                raise RuntimeError("missing first CSV")
            return [self.source]

        with patch.object(pipeline, "batch_sources", side_effect=sources), \
             redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()):
            status = pipeline.main(["--start-batch", "6", "--end-batch", "8", "--destination", self.destination,
                                    "--workers", "4", "--jobs", "16", "--dry-run"])
            self.assertEqual(status, 1)
            self.assertEqual(visited, [(f"batch_{i:07d}", 4, 16) for i in range(6, 9)])
            self.assertIn("Batches with errors: ['batch_0000006']", output.getvalue())

    def test_workers_process_two_samples_concurrently(self):
        sources = [self.source, pipeline.SOURCE + "worldcode_second/"]
        barrier = Barrier(2, timeout=5)

        def process(source, args, client, report):
            barrier.wait()
            return {"identity": {"source": source}, "upload": {"destination_uri": self.destination + source.split('/')[-2]}}

        with patch.object(pipeline, "batch_sources", return_value=sources), \
             patch.object(pipeline, "process_sample", side_effect=process), patch.object(pipeline, "publish") as publish, \
             redirect_stdout(io.StringIO()):
            self.assertEqual(pipeline.main([*self.arguments, "--workers", "2"]), 0)
            self.assertCountEqual([source for source, _ in publish.call_args.args[0]], sources)

    def test_resume_reuses_upload_and_deletes_only_after_verification(self):
        with patch.object(pipeline, "KS3") as ks3, patch.object(pipeline, "KS3Downloader") as downloader, \
             patch.object(pipeline, "run_logged_command", side_effect=self.run_stage) as stage, \
             patch.object(pipeline, "publish") as publish, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            client = ks3.return_value
            downloader.return_value.download.side_effect = self.download
            client.upload_directory.side_effect = lambda dataset, destination, **kwargs: {
                "destination_uri": destination, "file_sizes": pipeline.file_sizes(dataset)}
            self.assertEqual(pipeline.main([*self.arguments, "--keep-local"]), 0)
            self.assertTrue(self.raw.is_dir() and self.converted.is_dir())

            publish.side_effect = RuntimeError("batch CSV could not be verified")
            self.assertEqual(pipeline.main([*self.arguments, "--delete-local"]), 1)
            client.objects.assert_not_called()
            self.assertTrue(self.raw.is_dir() and self.converted.is_dir())

            publish.side_effect = None
            client.objects.return_value = []
            self.assertEqual(pipeline.main([*self.arguments, "--delete-local"]), 1)
            self.assertTrue(self.raw.is_dir() and self.converted.is_dir())

            client.objects.return_value = [{"uri": self.target + key, "size": size}
                                           for key, size in pipeline.file_sizes(self.converted).items()]
            self.assertEqual(pipeline.main([*self.arguments, "--delete-local"]), 0)
            self.assertFalse(self.raw.exists() or self.converted.exists())
            self.assertEqual(stage.call_count, 3)
            client.upload_directory.assert_called_once_with(self.converted, self.target, recursive_copy=True)
            self.assertEqual(publish.call_args.args[0], [(self.source, self.target)])


if __name__ == "__main__":
    unittest.main()
