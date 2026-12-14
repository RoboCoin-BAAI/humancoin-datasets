# PRT chunk 转换

在仓库根目录执行。依赖使用现有的 NumPy、PyArrow、PyAV、OpenCV、PyYAML，以及支持 `libx264` 的 FFmpeg。

```bash
/opt/ego/bin/python third_party/Multi-Frequency-LeRobot/format_convert/prt/convert_prt.py \
  --source "$HOME/data/prt/raw/batch_0000001" \
  --output-dir "$HOME/data/prt_humancoin/batch_0000001" \
  --ffmpeg /opt/ego/bin/ffmpeg
```

一个原始 chunk 对应一个独立 HumanCOIN 数据集、一个 episode。批次转换保留 `日期/设备编号/会话/chunk_编号/` 层级，避免不同会话的 `chunk_000` 相互覆盖。`--source` 也接受单条 chunk 或会话目录；单条模式下 `--output-dir` 是该条数据集的最终目录。已有输出拒绝覆盖，单条失败后继续转换其他条目，最终返回非零状态。失败产物保存在输出父目录的 `.名称.partial-*` 下。

## 先生成样例

当前本地样例的前 90 帧约为 3 秒。`--max-frames` 仅用于预览，正式转换去掉该参数。样例已生成左右各 90 帧、2328×1738 的校正视频，基线约 5.99 厘米；HumanCOIN 已成功读取第 0、45、89 帧及全部声明的观测字段。

```bash
.venv/bin/python third_party/Multi-Frequency-LeRobot/format_convert/prt/convert_prt.py \
  --source "$HOME/Documents/prt/20260702_230621_JWRZSL/chunk_000" \
  --output-dir "$HOME/Documents/prt_humancoin_preview/20260702_230621_JWRZSL/chunk_000" \
  --ffmpeg /usr/bin/ffmpeg \
  --max-frames 90
```

## 输入与校正

默认把裁剪中心下移 180 像素，保持原始宽高比和水平居中。左右路共用一个裁剪框，裁剪受双目共同有效区域限制，输出标定同步更新。加 `--crop-shift-y 0` 可以对比居中裁剪。

每条 chunk 需要两路 `vst_left/vst_left_video.mp4`、`vst_right/vst_right_video.mp4`，以及 `chunk_timestamps.json`、`imu/imu_data.jsonl`、`slam/poses.jsonl`、`hand_tracking/hand_keypoints.jsonl`。转换器按 `calibrations/source.json` 中的设备编号和 SHA-256 读取共享标定库中的 XML，并检查文件哈希。旧版下载仍从 chunk 自带的同名设备 XML 读取。

- `vst_left` 对应 XML 的 `rgb-left`，`vst_right` 对应 `rgb-right`。实际视频尺寸必须与 XML 一致，不自动缩放或猜测裁剪。
- 使用 `FISHEYE_4_PARAMETERS` 的前四个径向系数，通过 OpenCV fisheye 在一次重映射中完成去畸变和立体矫正。结合 XML 的 `undistortion_limit` 和源视频中持续贴边的黑色遮挡，选择两路共同有效的裁剪区域，并更新左右投影矩阵与 `Q`。预览与正式转换从完整源视频抽取相同的遮挡检测帧。
- XML `Rig` 按 `p_camera = R_rig @ p_reference + t_rig` 解释，得到 `R_right_left = R_right @ R_left.T` 和 `t_right_left = t_right - R_right_left @ t_left`。该解释通过本地样例图像匹配验证，属于数据验证得到的约定。每条转换前再抽查首、中、末帧的匹配点，纵向误差或视差方向不符时报错。平移以米记录，与 XML 中的基线说明一致。
- 从 MP4 的 8 字节大端元数据读取纳秒采集时间。样例导出器额外写入一个相差不到 1 微秒的起始时间，只有匹配该模式时跳过首个元数据条目。左右采集时间必须逐帧一致，无法建立对应关系时报错。
- 传感器 `t` 按微秒读取并检查严格递增。传感器记录允许早于或晚于 chunk 的 XR 时钟范围，输出只保留左目首末帧之间的样本。所有 Parquet 时间相对于左目首帧。`--fps` 默认 30，仅控制视频播放速度，不替换采集时间。

## 输出

```text
chunk_000/
├── videos/chunk-000/
│   ├── observation.images.head_left_rectified/episode_000000.mp4
│   └── observation.images.head_right_rectified/episode_000000.mp4
├── audios/chunk-000/observation.headband_microphone/episode_000000.aac
├── data/chunk-000/episode_000000/
│   ├── master_index.parquet
│   ├── observation.images.head_left_rectified.parquet
│   ├── observation.images.head_right_rectified.parquet
│   ├── observation.imu.parquet
│   ├── observation.head_pose.parquet
│   └── observation.raw_hand_{left,right}_detected.parquet  # 仅在有检测或关键点时输出
├── meta/{info.json,episodes.jsonl,tasks.jsonl,episodes_stats.jsonl}
└── calibrations/
    ├── camera-camchain.yaml
    ├── camera_imu-camchain-imucam.yaml  # 有匹配的联合标定时输出
    └── rectify_params.yaml
```

双目沿用京东的 `observation.images.head_left_rectified`、`observation.images.head_right_rectified` 命名。视频目录、时间索引 Parquet 和 `meta/info.json` 使用同一个字段名。`info.json` 以校正左目为主视频，视频维度名为 `height`、`width`、`channel`，`calibration_path` 指向本集的相机标定。`codebase_version` 为 `v2.1`，`robot_type` 为 `ego`。

- `camera-camchain.yaml` 使用 Kalibr 的 `cam0` / `cam1` 结构描述输出视频，内参包含共同裁剪的调整，畸变系数为零。`cam1.T_cn_cnm1` 将校正左目坐标变换到校正右目坐标，平移单位为米。
- `rectify_params.yaml` 保存 `R1/R2/P1/P2/Q`、源尺寸、共同裁剪区域、输出尺寸，以及原始标定的设备编号和 SHA-256。
- `camera_imu-camchain-imucam.yaml` 需要与设备 XML 同目录、同文件名前缀的已确认联合标定输入。归档布局用 `calibration_archive/<设备编号>/<SHA-256>.imucam.yaml`，旧版内嵌 XML 用 `calibrations/<设备编号>.imucam.yaml`。输入使用 Kalibr 的 `cam0` / `cam1`，分别对应原始 `rgb-left` / `rgb-right`，各自提供 IMU 到原始相机的 `T_cam_imu`（平移以米计）和 `timeshift_cam_imu`（秒，`t_imu = t_camera + timeshift_cam_imu`）。转换器将外参变换至校正相机坐标系、核对双目几何，并保留时间偏移。PRT XML 中对应字段的语义仍待确认。

IMU 和 SLAM 以各自采样频率输出，保留供应商原值。`observation.head_pose` 保存源 SLAM 位姿，四元数列序为 `xyzw`，参考系和变换方向仍待确认。整条记录没有检测且没有关键点时，不输出对应的手部检测标志；存在手部数据时仍输出标志。

源 `audio/audio.aac` 逐字节复制到 `audios/chunk-000/observation.headband_microphone/episode_000000.aac`，不转码，也不声明为 `dtype: audio`：当前 HumanCOIN 加载器固定读取 PCM16 WAV。AAC 作为归档音频随数据集上传；原始手部记录和 chunk 时间文件仍保留在下载的 PRT chunk 中。

任务名默认空，可用 `--task` 指定；转换不自动生成动作标注。后续用校正左目做标注。预览只截取视频及传感器输出。
