# 艾欧（aiouzhineng）Basalt 配置与接入流程

Basalt **已经接进** 本机艾欧流水线的 VIO 阶段，不是另开一条链路。  
入口：`scripts/aiouzhineng/pipeline.py` → 每段级联  
`basalt-imu` → `basalt-vo` → `openvins`。

总览仍见 `艾欧智能处理链路.md`。本文只写 **Basalt 安装、环境变量、验收与排障**。

---

## 1. 在流水线里的位置

每条 episode：`download → convert → load → vio → annotate → upload`。

`vio` 阶段对每个 segment：

| 顺序 | 方法 | 代码入口 | 二进制参数 |
|---|---|---|---|
| 1 | Basalt 双目+IMU | `humancoin_datasets.lerobot_basalt_vio.run_segment` | `--use-imu 1` |
| 2 | Basalt 纯视觉 | `humancoin_datasets.lerobot_basalt_vio.run_segment_vo` | `--use-imu 0` |
| 3 | OpenVINS | `humancoin_datasets.lerobot_vio.L1.run` | （兜底） |

任一级写出稳定轨迹（`done`）就停。  
若某 episode 的 `_1` 三段全失败 → **整条 episode SKIP**，后面段不再跑。

流水线相关参数：

```bash
--basalt-threads 8          # 传给 basalt_vio / run_segment 的线程数
--vio-max-frames 0          # 0=整段；>0 仅冒烟截断
--python /path/to/ego/python
```

工作目录默认：`~/data/aiouzhineng_pipeline/basalt_work/<batch_id>/`。  
上传时排除 `vio/` 等调试目录；pose 写在 segment 的 `data/` 里并随数据上传。

---

## 2. 本机依赖布局（当前约定）

| 项 | 默认路径 | 环境变量覆盖 |
|---|---|---|
| 二进制 | `~/software/basalt/bin/basalt_vio` | `BASALT_BIN` |
| 动态库 | `~/software/basalt/lib` | `BASALT_LIB` |
| IMU 配置 | `~/software/basalt/etc/basalt/euroc_config.json` | `BASALT_CONFIG` |
| VO 配置 | `~/software/basalt/etc/basalt/euroc_config_vo.json` | `BASALT_VO_CONFIG` |
| 原始数据根 | `~/data/aiouzhineng` | `AIOU_RAW_ROOT` |

运行时会把 `BASALT_LIB` 拼进 `LD_LIBRARY_PATH` 再调 `basalt_vio`。

### 验收二进制

```bash
test -x "$HOME/software/basalt/bin/basalt_vio"
test -d "$HOME/software/basalt/lib"
test -f "$HOME/software/basalt/etc/basalt/euroc_config.json"
test -f "$HOME/software/basalt/etc/basalt/euroc_config_vo.json"
"$HOME/software/basalt/bin/basalt_vio" --help | head
```

若装在别的前缀：

```bash
export BASALT_BIN=/path/to/basalt_vio
export BASALT_LIB=/path/to/lib
export BASALT_CONFIG=/path/to/euroc_config.json
export BASALT_VO_CONFIG=/path/to/euroc_config_vo.json
```

可写进 `~/.config/aiouzhineng/basalt.env`，启动前 `set -a; source ...; set +a`（**不要把密钥写进仓库**）。

---

## 3. Python / OpenCV（必做）

Basalt 前处理走 OpenCV fisheye / `findEssentialMat`。  
**必须**用钉住的 OpenCV **5.0.0.x**；5.1 会让整段 VIO 直接挂。

```bash
source /home/zy/anaconda3/etc/profile.d/conda.sh
conda activate ego
bash scripts/aiouzhineng/pin_opencv.sh
python -c "import cv2; print(cv2.__version__)"   # 期望 5.0.0.93
```

推荐解释器：`/home/zy/anaconda3/envs/ego/bin/python`。

---

## 4. 新机器接入清单

1. 编译/安装 Basalt，保证上表四个路径可用（或设好环境变量）。
2. 配好 conda `ego` + `pin_opencv.sh`。
3. 确认仓库含：
   - `humancoin_datasets/lerobot_basalt_vio/run_segment.py`
   - `humancoin_datasets/lerobot_basalt_vio/run_segment_vo.py`
   - `scripts/aiouzhineng/pipeline.py`（`VIO_METHODS` 含 basalt）
4. 冒烟单段（见下）通过后再开批量。
5. 批量时带上 `--basalt-threads`（本机常用 8；桌面卡顿可降到 2–4）。

---

## 5. 冒烟：单段 Basalt+IMU

需要：已 convert 的 segment + 对应原始 `dataset.mcap` 仍在。

```bash
EGO=/home/zy/anaconda3/envs/ego/bin/python
SEG=~/data/aiouzhineng_humancoin/batch_0000001/<episode>/<episode>_1
RAW_MCAP=~/data/aiouzhineng/batch_0000001/<episode>/dataset.mcap
OUT=~/data/aiouzhineng_pipeline/basalt_work/smoke/<episode>_1_imu

$EGO -m humancoin_datasets.lerobot_basalt_vio.run_segment \
  --segment "$SEG" \
  --out "$OUT" \
  --publish-segment "$SEG" \
  --raw-mcap "$RAW_MCAP" \
  --threads 8
```

期望日志末尾类似：`RESULT <seg>: STABLE (basalt-imu)`，且 segment 内出现：

- `data/.../observation.relative_head_pose.parquet`
- `vio/chunk-000/episode_000000/fallback_selection.json`（级联时由流水线写）

纯视觉兜底：

```bash
$EGO -m humancoin_datasets.lerobot_basalt_vio.run_segment_vo \
  --segment "$SEG" \
  --out "${OUT%_imu}_vo" \
  --publish-segment "$SEG" \
  --raw-mcap "$RAW_MCAP" \
  --threads 8
```

---

## 6. 走完整流水线（含 Basalt）

```bash
cd ~/humancoin-datasets
source /home/zy/anaconda3/etc/profile.d/conda.sh
conda activate ego

# 前台单条
$EGO -u scripts/aiouzhineng/pipeline.py \
  --batch-id 1 --limit 1 \
  --python $EGO \
  --basalt-threads 8 \
  --delete-local

# 后台多 batch
bash scripts/aiouzhineng/run_background.sh \
  --start-batch 2 --end-batch 7 \
  --python $EGO \
  --basalt-threads 8 \
  --workers 3 \
  --cpu-threads 10 \
  --delete-local
```

看 VIO：

```bash
tail -f ~/data/aiouzhineng_pipeline/batch_0000002/*_vio.log
# 正常会刷：try basalt-imu → vio selected basalt-imu
```

---

## 7. 产出与上传约定

- 轨迹字段：`observation.relative_head_pose` / `observation.relative_head_pose_status`
- 标定 `calibrations/` **要上传**
- 调试目录 `vio/`、`annotation/argus` **不上传**
- Basalt 中间图在 `basalt_work/`；失败清理见 `watch_failures`（VIO 全失败会删 raw + convert + basalt_work）

---

## 8. 常见问题

| 现象 | 处理 |
|---|---|
| `basalt_vio not found` | 检查 `BASALT_BIN` / `~/software/basalt/bin/basalt_vio` |
| `findEssentialMat` / OpenCV 崩 | `pin_opencv.sh`，确认不是 5.1 |
| 长时间停在 `try basalt-imu` | 单段十几分钟常见；看对应 `*_vio.log` |
| 复用了旧坏轨迹 | 删该段 pose parquet 与 `vio/` 后再跑 |
| 三种方法都失败 | episode SKIP；看 `errors.jsonl` / `failed_episodes.jsonl` |
| `lerobot` 又装回 headless 5.1 | 再跑一次 `pin_opencv.sh` |

---

## 9. 相关文件

```
scripts/aiouzhineng/pipeline.py          # 级联调度
humancoin_datasets/lerobot_basalt_vio/
  run_segment.py                         # Basalt+IMU
  run_segment_vo.py                      # Basalt VO
humancoin_datasets/lerobot_vio/L1/run.py # OpenVINS 兜底
scripts/aiouzhineng/pin_opencv.sh
scripts/aiouzhineng/watch_failures.py
艾欧智能处理链路.md                       # 全链路说明
```
