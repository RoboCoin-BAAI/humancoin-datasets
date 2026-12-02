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

当前脚本适用于本次验证的单 episode、30 FPS、1920×1536 胸部双目鱼眼数据。输入样例应包含 `meta/info.json`、`meta/camera_calibration.json`、源 Parquet 和胸部左右目的 MP4。

## 转换结果

| 输出 | 内容 |
| --- | --- |
| `videos/` | 胸部左右目去畸变并做立体校正，输出 `observation.images.chest_left_rectified` 和 `observation.images.chest_right_rectified` 两路视频。 |
| `data/` | `master_index.parquet`、各路视频时间戳，以及独立的 `observation.state`、`action`、胸部位姿、`timestamp_unix_ns` 和左右手点 Parquet。 |
| `meta/` | `info.json` 的 `robot_type` 为 `gloves`。包含 episode 和任务元数据，以及胸部位姿和左右手点的全局和单 episode 统计。 |
| `calibrations/` | 京东结构的 `dataset_manifest.json` 和包含 `R1/R2/P1/P2/Q` 的 `rectify_params.yaml`，外加源相机标定与 `source_geometry.json`。 |

每条样例输出一个空任务。`tasks.jsonl` 中的 `task` 是空字符串，`episodes.jsonl` 中的 `tasks` 是 `[""]`，每帧的 `task_index` 都是 `0`。

胸部左右目位姿分别从 `observation.state` 和 `action` 中拆出，生成 `observation.camera_pose_left`、`observation.camera_pose_right`、`action.camera_pose_left` 和 `action.camera_pose_right`。每个特征有 7 维，顺序为 `x, y, z, qx, qy, qz, qw`。位姿沿用供应商坐标约定。拆分后的样例 `observation.state` 为 174 维，`action` 为 170 维。

每条样例在 `data/chunk-000/episode_000000/` 下分别生成 `observation.raw_hand_left_points.parquet` 和 `observation.raw_hand_right_points.parquet`。每行先写 `timestamp`、`episode_index`，再写每点的 `x, y, z`，共 66 个坐标值。点序为 `base`、`palm`，然后是拇指、食指、中指、无名指、小指，每指依次保留 3 个源关节点和 1 个指尖点。坐标沿用供应商的手部局部参考系。维度、点序、来源及单位的确认状态记录在 `meta/info.json`。

运行日志自动写到 `~/logs/tashizhineng-convert-*.log`，开发机以 `root` 运行时实际路径为 `/root/logs/`。单条失败后继续处理其他样例，日志末尾给出成功和失败数。已有样例输出会被拒绝覆盖。如果要重跑失败项，可以单独指定该条输入和对应的输出目录。

## 读回检查

转换后用共用脚本检查单条结果。把 `--dataset` 换成实际包含 `meta/info.json` 的输出目录。

```bash
/opt/ego/bin/python -m humancoin_datasets.upload_data.readme_upload.check_load \
  --dataset "$HOME/data/tashizhineng_humancoin/batch_0000001/worldcode_Hsuit-Z-013512E5_2026-08-21-18-23-29_0_vlta_reorg_sample_1-0"
```

通过时显示 `HumanCOIN load check passed`。这一步验证能否读取首、中、末帧。模型标注、深度推理和手部点投影精度由各自的步骤验收。

## KS3 上传

`--batch-dir` 接受已转换的单条 `worldcode_*` 目录或包含这些目录的批次。目标路径为 `发布前缀/l1_{area}_{common_task_name}_{宽}x{高}_{fps}fps_{views}views/worldcode_*/`。

```bash
python -m humancoin_datasets.upload_data.tashizhineng.run \
  --batch-dir "$HOME/data/tashizhineng_humancoin/batch_0000001" \
  --destination "$TASHIZHINENG_KS3_DESTINATION" \
  --dry-run
```

将 `TASHIZHINENG_KS3_DESTINATION` 设为它石的 `ks3://桶名/发布前缀/`。发布分组使用标注里的 `scene_classification.area` 和 `common_task_name`，标注缺失时用 `--area` 和 `--common-task-name` 提供。分辨率和帧率来自左目视频特征，视角数统计彩色视频。

`--dry-run` 在本地检查转换元数据并打印目标目录。正式上传时去掉 `--dry-run`，可用 `--ks3-tool` 和 `--ks3-config` 指定本机的 KS3 客户端及配置。入口会先做 HumanCOIN 读回，再上传并逐个核对对象大小。

## 批次流水线

设置 `TASHIZHINENG_KS3_DESTINATION` 为实际发布前缀，并在配置好 Qwen 凭据的终端中任选一条运行。

```bash
python scripts/tashizhineng/pipeline.py --batch-id 1 --keep-local
python scripts/tashizhineng/pipeline.py --batch-id 1 --delete-local
```

流水线从它石的 `batch_csv/batch_0000001.csv` 读取原始路径，也接受 `--batch-csv /path/to/batch_0000001.csv`。每条样例依次下载、转换、用胸部左目标注、读回并分组上传。阶段日志、上传回执和汇总写到 `~/data/tashizhineng_pipeline/`。同一批次重跑时复用转换和已经验证的上传结果。

`--delete-local` 在样例上传和 `final_batch_csv` 均核验通过后删除对应的本地原始数据和转换产物。`--keep-local` 是默认行为。可加 `--dry-run` 只读取批次 CSV 和查看计划，使用本地 CSV 时整个预演在本地完成。正式标注沿用 Argus 的 `--cap 0`，即不设费用上限。

### 后台运行批次范围

```bash
bash scripts/tashizhineng/run_background.sh \
  --start-batch 6 --end-batch 200 \
  --workers 4 --jobs 16 --delete-local
```

批次按顺序运行，包含首尾。`--workers` 控制同批次并发样例数，`--jobs` 控制每条样例的 KS3 下载并发数。后台脚本打印 PID 和 `~/logs/tashizhineng/` 下的日志路径。Python 优先使用 `TASHIZHINENG_PYTHON` 指定的解释器，其次使用当前激活的虚拟环境、`/opt/ego/bin/python` 或 `python3`。可用 `--dry-run` 预览整个批次范围。
