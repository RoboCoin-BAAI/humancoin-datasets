# 智域基石 MCAP 转换

在 `humancoin-datasets` 仓库根目录执行。默认从供应商标注生成结构化结果，转换无需 API 凭据。

```bash
/opt/ego/bin/python third_party/Multi-Frequency-LeRobot/format_convert/zhiyujishi/convert_zhiyujishi.py \
  --source "$HOME/data/zhiyujishi/batch_0000001" \
  --output-dir "$HOME/data/zhiyujishi_humancoin/batch_0000001" \
  --ffmpeg /opt/ego/bin/ffmpeg
```

批次目录下每条录制包含 `data.mcap` 和 `annotation.json`，输出为 `--output-dir` 下的同名 HumanCOIN 多频数据集。`meta/info.json` 的 `codebase_version` 沿用京东发布约定，填写 `v2.1`，`robot_type` 填写 `ego`。`--source` 也可直接指向一条录制或其 `data.mcap`，此时 `--output-dir` 为该条数据集的最终路径。已有数据集会拒绝覆盖。批次中某条失败后继续处理其他录制，最终返回非零状态。

`--ffmpeg` 指定支持 `libx264` 的编码器，默认从 `PATH` 查找 `ffmpeg`。Python 依赖见 `requirements.txt`。`--task` 可覆盖任务名，`--fps` 默认为 30，仅指定 MP4 播放帧率。采集时间相对于左目首帧写入 Parquet。

从 MCAP 的 `calibration.json` 取 `cam0 → cam1` 外参，并与左右 `CameraInfo` 核对鱼眼内参。左右目在同一次重映射中完成去畸变和立体矫正，再从共同有效区域居中裁切到 **1600×900**，保留原像素比例。视频目录、时间索引 Parquet 和 `meta/info.json` 统一使用 `observation.images.head_left_rectified` 和 `observation.images.head_right_rectified`，以左目为主流。

`calibrations/rectify_params.yaml` 保存 `R1/R2/P1/P2/Q`、裁切区域和输出分辨率。`calibrations/dataset_manifest.json` 保存左右目校正内参 `fx/fy/cx/cy`、以米为单位的基线、源外参方向、视频路径及字段名。`calibrations/source_camera_calibration.json` 保存 MCAP 原始标定附件。

源标定含 IMU 到左目的外参时，转换生成 `calibrations/camera_imu-camchain-imucam.yaml`。`cam0` 和 `cam1` 的 `T_cam_imu` 将 IMU 坐标变换到各自校正后的光学坐标，下游可直接使用。`cam1.T_cn_cnm1` 将校正左目坐标变换到校正右目坐标。内参与分辨率对应裁切后的双目视频。两路视频使用同一帧时间，源标定提供的 `cam0` 到 `imu0` 时间偏移写到两路的 `timeshift_cam_imu`。

双手 3D 点在校正前通过源左图的 2D 点验证坐标约定。`observation.raw_hand_left_points` 和 `observation.raw_hand_right_points` 的 `raw_` 标识供应商手点，两者均使用矫正左目坐标，2D 点可用 `P1` 得到。原始 `/ab/slam/pose` 保存为 `observation.head_left_camera_pose.parquet`，记录供应商校正左目在 SLAM 世界坐标系中的位姿。IMU 和位姿均保留原始采样时间与坐标系。

与京东的文件布局一致，供应商标注整理后写入 `annotation/raw_episode_000000_structured.json`。文件保留有效片段的动作描述、物品名、手别和原始动作词，并记录源 `annotation.json` 的路径和 SHA256。完整原文件保存在源录制目录。有效时间区间与视频时间范围取交集。任务描述来自源标注或 `--task`，缺失时留空，同时写入 `meta/tasks.jsonl` 和 `meta/episodes.jsonl`。

如另行运行 Argus 视频标注，可将结果写入 `annotation/episode_000000_structured.json`。

需要英文版时，可显式添加 `--translation-model qwen3.7-plus` 并设置 `XMSXB_API_KEY`（可选 `XMSXB_BASE_URL`），或 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`。Qwen API 接收待译文本，并可根据有效片段补齐缺失的任务描述。

当前转换器要求固定的 equidistant 双目标定、左右帧采集时间逐帧一致，以及可对应源采集顺序的 H.264 码流。验证失败时退出，保留临时产物供排查。

## KS3 分组预览

`--batch-dir` 可指定单条转换结果或整批目录。上传需要 Argus 正式标注。外层分组使用 `l1_{area}_{common_task_name}_{宽}x{高}_{fps}fps_{views}views`，组内使用 `l1_{area}_{task_name}-{原录制ID}`。`area`、`common_task_name` 和 `task_name` 来自 `annotation/episode_000000_structured.json`，任务名中的空格转为下划线。`--dry-run` 只在本地打印目标路径。

```bash
.venv/bin/python -m humancoin_datasets.upload_data.zhiyujishi.run \
  --batch-dir "$HOME/Documents/智域基石/zhiyujishi_humancoin/l1_study_room_pack_box-186463" \
  --destination ks3://baai-eai-pwm/archebase_1000/zhiyujishi_humancoin/ \
  --dry-run
```

暂停批次流水线后，可在仓库根目录运行 `/opt/ego/bin/python -m scripts.zhiyujishi.migrate_upload_names` 预览已上传录制的改名。带 `--apply` 时，先在 KS3 内复制并核对对象大小和 ETag，再更新已有的 `final_batch_csv`，最后移除旧键。续跑会将已迁移录制的上传回执更新到新路径。

已上传的录制可在开发机用 `/opt/ego/bin/python -m scripts.zhiyujishi.backfill_imucam --recording-id 186463` 验证单条标定。加 `--apply` 后，读取每条录制已有的两份标定文件，只上传缺失的 `camera_imu-camchain-imucam.yaml` 并回读校验。省略 `--recording-id` 处理整个发布前缀。

旧版转换结果可以直接裁切，并保留现有标注、时间索引和 3D 数据。以下命令使用居中的同一窗口处理双目，也会同步更新视频元数据、投影矩阵和校正后的相机内参。原本地数据集保存在同目录的隐藏备份中。

```bash
/opt/ego/bin/python -m scripts.zhiyujishi.crop_existing /path/to/converted/186463 --ffmpeg /opt/ego/bin/ffmpeg
```

暂停写入该 KS3 前缀的批处理后，用以下命令查看旧版数据的迁移目标。加 `--apply` 会上传并验证新数据，成功项可续跑复用。全量运行加 `--apply --cutover` 会在复核所有新路径后更新批次 CSV，再移除旧对象。新分组示例为 `l1_study_room_pack_task_1600x900_30fps_2views/l1_study_room_pack_box-186463/`。流水线续跑时使用已验证的新路径和上传回执。

```bash
/opt/ego/bin/python -m scripts.zhiyujishi.migrate_resolution --ffmpeg /opt/ego/bin/ffmpeg
```

## 批次流水线

批次流水线默认在 `~/data/zhiyujishi/batches/` 查找清单，`--csv-root` 可指定其他缓存目录。正式运行时，缺失的清单会从 `ks3://baai-eai-pwm/archebase_1000/batch_csv/` 下载，校验后存入缓存目录。可用 `--batch-csv` 指定已有的本地清单，或使用 `--start-batch` 和 `--end-batch` 处理包含首尾的连续批次。下面的 `--dry-run` 只读取本地清单。

```bash
.venv/bin/python scripts/zhiyujishi/pipeline.py --batch-id 1 --keep-local --dry-run
```

正式运行环境需要智域基石转换依赖、HumanCOIN 加载器、Argus 依赖、FFmpeg 和 KS3 客户端，并沿用终端里的 Argus API 环境变量。批次流水线默认发布到 `ks3://baai-eai-pwm/archebase_1000/zhiyujishi_humancoin/`。可用 `ZHIYUJISHI_KS3_DESTINATION` 覆盖默认路径，显式传入 `--destination` 的优先级最高。

```bash
ZHIYUJISHI_PYTHON=/opt/ego/bin/python \
  bash scripts/zhiyujishi/run_background.sh \
    --start-batch 2 --end-batch 184 \
    --workers 6 --jobs 16 \
    --ffmpeg /opt/ego/bin/ffmpeg --delete-local
```

每条录制依次下载、转换、抽样读回、对校正左目执行 Argus 标注、分类上传。成功条目先写入 `final_batch_csv`，续跑时将新成功的条目补入同一份清单。阶段日志和上传回执在 `~/data/zhiyujishi_pipeline/`，后台脚本打印 PID 和 `~/logs/zhiyujishi/` 中的日志路径。

批次按顺序处理。`--workers` 控制单批同时处理的录制数，默认 1。`--jobs` 控制每条录制下载时的 KS3 并发数。`--end-batch` 按实际清单范围填写。

默认保留本地数据。指定 `--delete-local` 后，成功条目仅在最终 CSV 回读及远端文件大小验证通过后清理。批次流水线调用 Argus 时传入 `--retry-once`，单次标注失败且返回码为 1 时会自动重试一次。续跑时，先前 Argus 请求缺少最终结果的录制仍需加 `--retry-annotation` 才会重新发起标注。Argus 使用 `--cap 0` 关闭脚本费用上限，提供方按调用计费。
