# Gaze Pipeline

从第一视角视频预测注视轨迹。基于 [EgoM2P](https://github.com/ligengen/EgoM2P) 的 rgb2gaze 裁剪，只保留推理。模型只看画面，不读眼部图像，也不用 EEG/IMU。

```
2 秒窗口 → 16 帧 → Cosmos 编码 → EgoM2P → 60 点注视轨迹 @30fps
不足整窗的尾帧 → 再跑一次对齐视频末尾的 2s 窗 → 只保留非重合段
```

权重在 `ckpt/`（`encoder.jit`、`checkpoint-main.pth`、`checkpoint-gaze.pth`）。推理用本仓库环境，不要用系统 Python：

```bash
/share/project/qmh/gaze_pipeline/envs/bin/python scripts/predict.py --video input.mp4 --out pred.npz
```

单条视频还可以 `scripts/render.py`、`scripts/evaluate.py`、`scripts/discover.py`。环境由 uv 管，Python 3.12，PyTorch 2.7（CUDA），解释器在 `envs/base-python`。

## 输出

默认 npz，坐标归一化到 `[0, 1]`，原点在中心裁剪方形的左上角。像素 = 归一化坐标 × crop + crop_offset，`crop = min(宽, 高)`。写出的像素限制在画面内，超出画面的点收到最近边缘。`--out_parquet` 写出 `timestamp`、`episode_index`、`x`、`y`（SNAPPY）。像素落在输入视频自己的裁剪平面上。批量写出的 parquet **行数等于输入视频帧数**，时间戳按视频 fps 对齐。

## 模型契约

这些数字由结构锁定。窗口按时长切：30fps 取 60 帧，60fps 取 120 帧，都是 2 秒。源帧率低于 8fps 会重复采样。模型窗内固定输出 60 点（等效 30fps）；非 30fps 源会重采样到该窗的实际帧数。整段轨迹按视频 fps 写出。

| 项 | 值 |
|---|---|
| 窗口 | 2 秒，不重叠；末尾不足 2 秒时再跑一次对齐视频末尾的窗，只保留非重合段 |
| 输入 | 16 帧（等效 8fps），中心裁剪后 256×256 |
| 输出 | 行数 = 视频帧数；窗内 60 点 / 30fps（再对齐到源帧率） |
| 默认 | `steps=5`，`cfg=2.0` |

## 批量预测

`scripts/predict_l1.py` 按 L1_lerobot / L2_lerobot / guanglun_depth 等 batch 预测。输入是各 session 的 `videos/<chunk>/<video_key>/episode_*.mp4`。L1 和 guanglun 的 `video_key` 是 `observation.images.head_left_rectified`；L2 是 `observation.images.headband_left_rgb_rectified`。同一 chunk 两者都在时用前者。L2 的 session 目录名是 `L2-<设备号>-YYYY-MM-DD-HH-MM-SS`。结果写到该 session 的 `data/<chunk>/episode_<id>/eye_gaze_predict.parquet`，并在 `meta/info.json` 登记特征 `eye_gaze_predict`（`float32`，`x`/`y` 为这路画面上的像素）。LeRobot 用特征名当文件名，不登记就对不上格式。已有结果、本次跳过的 episode 也会补登记。缺少 `meta/info.json` 时该 episode 记为失败。

按磁盘现状自动选模式（无需额外开关）：

| 已有 parquet | 行为 |
|---|---|
| 无 / 损坏 / 行数异常 | `full`：不重叠整窗 + 末窗补齐 |
| 行数 = 整窗覆盖帧数，仍缺尾帧 | `fill_tail`：只跑最后 2s，像素域拼接，重合段保留 |
| 行数 = 视频帧数 | 跳过 |
| `--overwrite` | 一律 `full` |

每个 batch 写 `_batch_logs/gaze_out.json`。`sessions` 是预测完成的 session 名，如 `cp_0002_session_20261009_173323`。`fill_tail` 进行中的 session 不会提前写入 `sessions`。

```bash
PY=/share/project/qmh/gaze_pipeline/envs/bin/python

$PY scripts/predict_l1.py --batch batch_0000001 --gpus 4
$PY scripts/predict_l1.py --batch batch_0000001 batch_0000002 --gpus 8
$PY scripts/predict_l1.py --batch 1,2 --gpu-ids 0,1,2,3
```

`--root` 默认 `/share/project/liuyou/humancoin/data/L1_lerobot`。`--batch` 可写目录名、逗号分隔，或只写序号（`1` 即 `batch_0000001`）。`--gpus` 按空闲显存从高到低选卡；`--gpu-ids` 指定编号，两者只写一个。已设置的 `CUDA_VISIBLE_DEVICES` 会先缩小范围。

进程数按资源吃满：单进程约 15.84 GiB 显存、31 GiB 内存、4 核，每张卡最多 4 个进程。`--workers N` 设上限。`--overwrite` 强制全量重算，`--dry-run` 只打印计划。同一 batch 同时只能跑一个预测，锁在 `_batch_logs/.gaze_predict.lock`。

`gaze_out.json` 的 `sessions` 只列入结果已对齐且不在 pending 的 session。没有矫正视频的在 `skipped`。本次失败的 episode 在 `failed`；旧文件还在时，session 仍留在 `sessions`。重跑按磁盘现状重写这份清单。

## 质检

`scripts/check_gaze.py` 只读 parquet 和 `info.json`，不加载模型。报告写到 `<batch>/_batch_logs/gaze_qc.json`。有失败项时退出码为 1。

`scripts/check_gaze_align.py` 核对 `eye_gaze_predict.fps`、视频帧率/帧数与 parquet 行数、时间戳间隔是否一致。默认要求行数 = 视频帧数。

```bash
PY=/share/project/qmh/gaze_pipeline/envs/bin/python
$PY scripts/check_gaze.py --batch batch_0000001
$PY scripts/check_gaze.py --session /path/to/cp_0001_session_...
$PY scripts/check_gaze_align.py --session /path/to/session
$PY scripts/check_gaze_align.py --batch 100 --root /path/to/guanglun_depth
```

`check_gaze.py` 失败项：文件缺失或 0 行、列不对、NaN/Inf、时间戳不递增、中间间隔超过 1.5 帧、开头缺帧、末尾相对视频仍有缺口、连续 `--still-sec`（默认 2）内 x/y 极差小于 `--still-px`（默认 3）、超出画面的点数超过 `--oob-max`（默认 50）、`info.json` 未登记 `eye_gaze_predict`。相邻帧位移超过 `--jump-px`（默认 400）只记警告，不参与通过判定。

`check_gaze_align.py`：默认要求行数等于视频帧数；仅有整窗、缺尾的旧结果可用 `--allow-body-only`。

## 结构

```
gazepipe/     推理库。predict_traj.py 负责整窗+末窗；egom2p/ 与 cosmos_tokenizer/ 为上游模型
scripts/      predict.py、predict_l1.py、check_gaze.py、check_gaze_align.py、render.py、evaluate.py、discover.py
envs/         uv 环境，解释器在 envs/base-python
ckpt/         权重，不进仓库
```

`discover.py` 按文件名配对左右目（`left/right`、`bleft/bright`、`cam0/cam1`），并按 inode 去掉软链接重复。`bleft/bright` 不一定是同一场景。

## 许可

权重与 `gazepipe/egom2p`、`gazepipe/cosmos_tokenizer` 沿用上游许可。

## 引用

```bibtex
@inproceedings{li2025egom2p,
  title={EgoM2P: Egocentric Multimodal Multitask Pretraining},
  author={Li, Gen and Chen, Yutong and Wu, Yiqian and Zhao, Kaifeng and Pollefeys, Marc and Tang, Siyu},
  booktitle={ICCV},
  year={2025}
}
```
