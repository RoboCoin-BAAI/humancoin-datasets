# Hand estimation

## Orion-S from rectified stereo

From the repository root, after restoring the two Orion-S weights, run

```bash
/opt/orion/bin/python -m humancoin_datasets.lerobot_hand_pose.base.run_orion \
  --source "$HOME/data/jingdong_gpu/batch_0000001" --device cuda:0
```

Use a session or batch directory. The default weights live in
`third_party/orion/weights`. Override with `--weights DIR` or
`ORION_WEIGHTS_DIR`. Use `--dry-run` to check paths, calibration and paired
timestamp tables without decoding videos or loading weights.

Both rectified videos must match the paired timestamp rows. Orion uses the
two camera matrices and baseline in meters from the dataset manifest.
It fits the stereo tracks internally without reading depth maps or applying
wrist-depth translation. Each window keeps 64 center frames and uses up to
8 context frames on either side. Reduce `--window` to lower host memory use.
Temporal state restarts per window, so results can differ from full-clip fitting.

The runner writes `observation.hand_left_points.parquet` and
`observation.hand_right_points.parquet` in each episode and registers
them in `meta/info.json`. Each row holds 21 XYZ joints in rectified left-camera
meters, with nulls for invalid hands. These are the standard hand features.
Single-device runs replace existing hand point files by default. Batch runs
with `--gpus` reuse stereo outputs after checking both files, their schema,
camera, timestamps and episode indices. Pass `--overwrite` directly to
`run_orion` after changing calibration, videos or weights. Use `--no-overwrite`
to reject conflicts. Raw features are untouched.

The default is one worker per GPU. Each worker sizes PyTorch and FFmpeg
thread pools using CPU affinity and the container quota. Progress logs
report completed frames, cumulative stereo FPS and process thread count.

## Calibrated hand estimation and depth anchoring

Run with the hand model's Python environment:

```bash
python -m humancoin_datasets.lerobot_hand_pose.base.run \
  --source "$HOME/data/jingdong_gpu/batch_0000001" \
  --model-root third_party/ego_hands_pose/video_reconstruction \
  --device cuda:0 --window-batch-size 1 --ffmpeg /opt/ego/bin/ffmpeg
```

`--dry-run` validates inputs without loading the model. Defaults use
`head_left_rectified` and `head_right_rectified`; other camera names can be
specified using `--camera` and `--right-camera`.

The model is loaded once per invocation. Original-video intrinsics from the
rectified manifest are passed as `geometry_intrinsics`, not visualization-only
intrinsics. The model handles canvas resize/padding. Published metadata must
confirm use of the same calibration. Depth must cover every source frame.

The wrist is projected using the rectified intrinsics. The median valid depth
in an 11x11 neighbourhood anchors a translation of all 21 joints; it does not
rescale the hand or alter joint articulation. Current gates require depth
0.15–2 m, at least 25 samples, 10th-to-90th percentile spread <= 0.06 m and
wrist depth disagreement <= 0.25 m. Absent hands or rejected anchors produce
null coordinates. These are heuristic gates, not a verified accuracy guarantee.

Raw predictions and model metadata are temporary by default. Add `--keep-raw`
to retain them in `hand/chunk-XXX/episode_XXXXXX/` for debugging.
Corrected points are published as
`observation.hand_left_points.parquet` and `observation.hand_right_points.parquet`
under the episode's data directory. Coordinates are rectified-left-camera
OpenCV axes in metres. `meta/info.json` is updated after feature publication.
Provider `observation.raw_hand_*` features are preserved.

Outputs are staged and published together with rollback on publication errors.
Run a single writer per dataset. Existing outputs are recomputed; no reuse is
performed by this entry. No KS3 upload or world-coordinate transform is included.
