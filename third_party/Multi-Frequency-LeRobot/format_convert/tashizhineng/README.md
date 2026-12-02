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

- `--source` 指向已下载的批次目录，脚本读取直属的 `worldcode_*` 子目录。
- `--output-dir` 指定输出批次目录，每条结果写到其下的同名子目录。也可以把 `--source` 指向单条原始样例，此时 `--output-dir` 就是这条样例的最终目录。
- `--ffmpeg` 指定编码器路径。脚本优先使用同目录的 `ffprobe`，其次从 `PATH` 查找。
- `--translation-unit` 可选 `m` 或 `mm`。省略时沿用测试样例的米制假设，并写入日志和标定来源说明。正式批量转换前确认供应商的外参方向和平移单位。

当前脚本适用于单 episode、30 FPS、1920×1536 胸部双目鱼眼数据。输入样例应包含 `meta/info.json`、`meta/episodes.jsonl`、`meta/camera_calibration.json`、源 Parquet，以及胸部两路和腕部四路的 MP4。

## 样例目录

`worldcode_Hsuit-Z-013512E5_2026-08-21-18-23-29_0_vlta_reorg_sample_1-0` 转换后有一个 episode、2,408 帧，六路视频均为 1920×1536、30 FPS。完成 Argus 标注后的目录如下。

```text
worldcode_Hsuit-Z-013512E5_2026-08-21-18-23-29_0_vlta_reorg_sample_1-0/
├── annotation/
│   └── episode_000000_structured.json
├── calibrations/
│   ├── dataset_manifest.json
│   ├── rectify_params.yaml
│   └── source_camera_calibration.json
├── data/chunk-000/episode_000000/
│   ├── master_index.parquet
│   ├── observation.images.left_chest_video_rectified.parquet
│   ├── observation.images.right_chest_video_rectified.parquet
│   ├── observation.images.left_wrist_camera_ldl_video.parquet
│   ├── observation.images.left_wrist_camera_ldr_video.parquet
│   ├── observation.images.right_wrist_camera_rdl_video.parquet
│   ├── observation.images.right_wrist_camera_rdr_video.parquet
│   ├── observation.left_chest_camera_pose.parquet
│   ├── observation.right_chest_camera_pose.parquet
│   ├── observation.left_wrist_camera_ldl_pose.parquet
│   ├── observation.left_wrist_camera_ldr_pose.parquet
│   ├── observation.right_wrist_camera_rdl_pose.parquet
│   ├── observation.right_wrist_camera_rdr_pose.parquet
│   ├── observation.left_hand_points.parquet
│   └── observation.right_hand_points.parquet
├── meta/
│   ├── episodes.jsonl
│   ├── episodes_stats.jsonl
│   ├── info.json
│   └── tasks.jsonl
└── videos/chunk-000/
    ├── observation.images.left_chest_video_rectified/episode_000000.mp4
    ├── observation.images.right_chest_video_rectified/episode_000000.mp4
    ├── observation.images.left_wrist_camera_ldl_video/episode_000000.mp4
    ├── observation.images.left_wrist_camera_ldr_video/episode_000000.mp4
    ├── observation.images.right_wrist_camera_rdl_video/episode_000000.mp4
    └── observation.images.right_wrist_camera_rdr_video/episode_000000.mp4
```

`data/` 下的 15 个 Parquet 包含主索引、六路视频时间索引、六路观测相机位姿和左右手点。每路视频的目录名、时间索引 Parquet 的文件名（去掉扩展名）和 `info.json` 的 `features` 键一致。胸部左右目去畸变并做立体校正，四路腕部 MP4 原样复制。

`meta/info.json` 声明左胸校正视频为主视频，`meta/episodes_stats.jsonl` 记录位姿和手点的单 episode 统计。`calibrations/rectify_params.yaml` 保存 `R1/R2/P1/P2/Q`。`source_camera_calibration.json` 保存源相机标定，转换器在 `dataset_manifest.json` 记录源外参约定与平移单位。

六路相机位姿从原始 `observation.state` 提取。每组位姿有 7 维，顺序为 `x, y, z, qx, qy, qz, qw`，沿用供应商的坐标系和值。

| 原始相机 | 视频字段 | 观测位姿字段 |
| --- | --- | --- |
| `lf_chest_fisheye` | `observation.images.left_chest_video_rectified` | `observation.left_chest_camera_pose` |
| `rf_chest_fisheye` | `observation.images.right_chest_video_rectified` | `observation.right_chest_camera_pose` |
| `ldl_hand_fisheye` | `observation.images.left_wrist_camera_ldl_video` | `observation.left_wrist_camera_ldl_pose` |
| `ldr_hand_fisheye` | `observation.images.left_wrist_camera_ldr_video` | `observation.left_wrist_camera_ldr_pose` |
| `rdl_hand_fisheye` | `observation.images.right_wrist_camera_rdl_video` | `observation.right_wrist_camera_rdl_pose` |
| `rdr_hand_fisheye` | `observation.images.right_wrist_camera_rdr_video` | `observation.right_wrist_camera_rdr_pose` |

每条样例在 `data/chunk-000/episode_000000/` 下分别生成 `observation.left_hand_points.parquet` 和 `observation.right_hand_points.parquet`。每行先写 `timestamp`、`episode_index`，再写 21 个点的 `x, y, z`，共 63 个坐标值。点序和维度名沿用 `format_convert/field_naming.py` 的 `HAND_LANDMARK_NAMES`：`wrist, thumbCMC, thumbMCP, thumbIP, thumbTip, indexMCP, ...`，坐标为按点排列的 `wrist_x, wrist_y, wrist_z, thumbCMC_x, ...`。源数据的 `base/thumb1..3/thumb_tip` 等骨架点位依次映射到上述规范名称，多余的 `palm` 点丢弃。`meta/info.json` 记录点序、数据来源、手部局部参考系及单位确认状态。

运行日志自动写到 `~/logs/tashizhineng-convert-*.log`，开发机以 `root` 运行时实际路径为 `/root/logs/`。单条失败后继续处理其他样例，日志末尾给出成功和失败数。已有样例输出会被拒绝覆盖。如果要重跑失败项，可以单独指定该条输入和对应的输出目录。

## 样例标注和读回检查

从仓库根目录运行，将 `dataset_dir` 设为实际包含 `meta/info.json` 的样例目录。配置环境变量 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL` 后，用左胸校正视频生成标注。

```bash
dataset_dir="$HOME/Documents/tashizhineng_humancoin/worldcode_Hsuit-Z-013512E5_2026-08-21-18-23-29_0_vlta_reorg_sample_1-0"

python3 third_party/argus/review/base/run.py \
  --data "$dataset_dir/videos/chunk-000/observation.images.left_chest_video_rectified/episode_000000.mp4" \
  --output "$dataset_dir/annotation/episode_000000_structured.json" \
  --model qwen3.7-plus \
  --sample-fps 1 \
  --cap 0
```

转换时任务名初始化为空，每帧的 `task_index` 为 `0`。Argus 校验标注后，将 `task_name` 写入 `meta/tasks.jsonl` 和 `meta/episodes.jsonl`。本样例的任务名为 `pour liquid`，任务类别为 `pour_task`，场景为 `household / kitchen`。

在安装了 `humancoin` 的环境里检查标注后的样例。

```bash
python3 -m humancoin_datasets.upload_data.readme_upload.check_load --dataset "$dataset_dir"
```

本样例通过 HumanCOIN 读回检查，成功读取第 0、1204、2407 帧。读回检查验证数据加载，动作语义和时间边界结合原视频抽查。

## KS3 上传

`--batch-dir` 接受已转换的单条 `worldcode_*` 目录或包含这些目录的批次。目标路径为 `发布前缀/l1_{area}_{common_task_name}_{宽}x{高}_{fps}fps_{views}views/worldcode_*/`。

```bash
python3 -m humancoin_datasets.upload_data.tashizhineng.run \
  --batch-dir "$dataset_dir" \
  --destination "$TASHIZHINENG_KS3_DESTINATION" \
  --dry-run
```

将 `TASHIZHINENG_KS3_DESTINATION` 设为它石的 `ks3://桶名/发布前缀/`。发布分组使用标注里的 `scene_classification.area` 和 `common_task_name`，标注缺失时用 `--area` 和 `--common-task-name` 提供。分辨率和帧率来自左胸校正视频，本样例的分组为 `l1_kitchen_pour_task_1920x1536_30fps_6views`。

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
