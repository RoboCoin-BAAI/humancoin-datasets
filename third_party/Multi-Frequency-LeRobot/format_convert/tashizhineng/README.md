# tashizhineng 数据转换

`convert_tashizhineng.py` 将已下载的 `worldcode_*` 样例转换为 HumanCOIN 多频 LeRobot 格式。每条样例生成一个独立的数据集目录，支持单条和整批转换。

## 运行批次转换

在开发机的 `~/humancoin-datasets` 仓库根目录运行。转换环境需要 NumPy、PyArrow、OpenCV、FFmpeg（含 `libx264`）和 ffprobe。

```bash
/opt/ego/bin/python third_party/Multi-Frequency-LeRobot/format_convert/tashizhineng/convert_tashizhineng.py \
  --source "$HOME/data/tashizhineng/batch_0000001" \
  --output-dir "$HOME/data/tashizhineng_humancoin/batch_0000001" \
  --ffmpeg /opt/ego/bin/ffmpeg
```

- `--source` 指向已下载的批次目录，脚本读取直属的 `worldcode_*` 子目录。测试已下载的三条样例时，将它换成 `$HOME/data/tashizhineng/samples`。
- `--output-dir` 指定输出批次目录，每条结果写到其下的同名子目录。也可以把 `--source` 指向单条原始样例，此时 `--output-dir` 就是这条样例的最终目录。
- `--ffmpeg` 指定编码器路径。脚本优先使用同目录的 `ffprobe`，其次从 `PATH` 查找。
- `--translation-unit` 可选 `m` 或 `mm`。省略时沿用测试样例的米制假设，并写入日志和标定来源说明。正式批量转换前确认供应商的外参方向和平移单位。

当前脚本适用于本次验证的单 episode、30 FPS、1920×1536 六路鱼眼数据。输入样例应包含 `meta/info.json`、`meta/camera_calibration.json`、源 Parquet 和六路 MP4。

## 转换结果

| 输出 | 内容 |
| --- | --- |
| `videos/` | 前视左右目去畸变并做立体校正，生成 `head_left_rectified`、`head_right_rectified`。四路腕部鱼眼原样保留，命名为 `wrist_left`、`wrist_left_secondary`、`wrist_right`、`wrist_right_secondary`。 |
| `data/` | `master_index.parquet`、各路视频时间戳，以及独立的 `observation.state`、`action`、`timestamp_unix_ns` 和左右手点 Parquet。 |
| `meta/` | `info.json`、episode 和任务元数据，以及左右手点的全局和单 episode 统计。索引类型与京东参考样例一致。 |
| `calibrations/` | 京东结构的 `dataset_manifest.json` 和包含 `R1/R2/P1/P2/Q` 的 `rectify_params.yaml`，外加源相机标定与 `source_geometry.json`。 |

每条样例在 `data/chunk-000/episode_000000/` 下分别生成 `observation.raw_hand_left_points.parquet` 和 `observation.raw_hand_right_points.parquet`。每行先写 `timestamp`、`episode_index`，再写每点的 `x, y, z`，共 66 个坐标值。点序为 `base`、`palm`，然后是拇指、食指、中指、无名指、小指，每指依次保留 3 个源关节点和 1 个指尖点。坐标沿用供应商的手部局部参考系。维度、点序、来源及单位的确认状态记录在 `meta/info.json`。

运行日志自动写到 `~/logs/tashizhineng-convert-*.log`，开发机以 `root` 运行时实际路径为 `/root/logs/`。单条失败后继续处理其他样例，日志末尾给出成功和失败数。已有样例输出会被拒绝覆盖。如果要重跑失败项，可以单独指定该条输入和对应的输出目录。

## 读回检查

转换后用共用脚本检查单条结果。把 `--dataset` 换成实际包含 `meta/info.json` 的输出目录。

```bash
/opt/ego/bin/python -m humancoin_datasets.upload_data.readme_upload.check_load \
  --dataset "$HOME/data/tashizhineng_humancoin/batch_0000001/worldcode_Hsuit-Z-013512E5_2026-08-21-18-23-29_0_vlta_reorg_sample_1-0"
```

通过时显示 `HumanCOIN load check passed`。这一步验证能否读取首、中、末帧。模型标注、深度推理和手部点投影精度由各自的步骤验收。