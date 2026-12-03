# aiouszhineng 数据转换

一个源 `episode_*/` 转为一个独立的 HumanCoin 数据集，目录和京东转换相同。
支持单个 episode 目录，或包含多个 episode 的 batch 目录。

```bash
/opt/ego/bin/python third_party/Multi-Frequency-LeRobot/format_convert/aiou/convert_aiou.py \
  --source "$HOME/data/aiouzhineng/batch_0000001" \
  --output-dir "$HOME/data/aiouzhineng_humancoin/batch_0000001" \
  --ffmpeg /opt/ego/bin/ffmpeg
```

- 先把头相机 `EgoCentric_Camera_0`、`EgoCentric_Camera_1` 封装成视频，再做去畸变和立体校正。校正时按左目时间切段：每段 120 秒，末段短于 30 秒并入上一段，达到或超过 30 秒则单独成段。同一条源视频的各段写在 `{output}/{源 episode 名}/` 下面，段目录名是源 episode 名加 `_1`、`_2`、`_3`。校正视频仍是 `observation.images.head_left_rectified` 和 `observation.images.head_right_rectified`。内参、四维等距畸变和外参来自该 episode 的 `device_meta.json`。两路各自保持源帧顺序，不按时间戳丢帧。
- 当 OpenCV 给出的校正焦距不大于 1 像素，或主点落在画面外时，保留校正旋转，投影改用标定焦距、两目主点的平均值，以及平移向量的长度作为基线。有效区域按 L1 裁黑边。
- 视频字段必须正好是上述两个校正相机名。`calibrations/dataset_manifest.json` 写入左右目 `fx`、`fy`、`cx`、`cy` 和以米为单位的 `baseline_m`。`calibrations/rectify_params.yaml` 写入 `R1`、`R2`、`P1`、`P2`、`Q`，以及无畸变针孔相机参数。
- `meta/info.json` 的 `robot_type` 写成 `ego`。以左目时间戳为母时钟，按特征输出 Parquet，并构建 master index。子任务按时间戳覆盖每一帧，转换成逐帧 task index。头部 `/sensor/Head_IMU/imu` 按同一分段边界切开，保留原始采样时间，写入 `observation.imu`，列顺序是 `ax, ay, az, gx, gy, gz`。姿态四元数不写入。
- 左右夹爪关节放到 `observation.source.Left_Gripper_IntegratedPose` 和 `observation.source.Right_Gripper_IntegratedPose`，对齐到母时钟。源数据没有手部关键点和相机位姿，不生成这两类字段。
- 标定写成 `calibrations/dataset_manifest.json`、`rectify_params.yaml` 和 `source_geometry.json`。外参平移单位是毫米，写成米后再校正。原始 `device_meta.json` 和 episode 标注只在转换时读取，不复制进结果目录。
- 先在相邻临时目录转换，成功后发布。已有输出会报错，请为再次转换指定新目录。

依赖 NumPy、PyArrow、OpenCV 和 ffmpeg。无需 GPU 推理。
