# 无界动力数据转换

转换器先在输出目录下的临时工作区运行 NVIDIA 的 LeRobot v3.0 → v2.1 转换，再把中间的逐 episode Parquet 导出为现有的 HumanCOIN 多频率结构。视频、独立深度、IMU、原始任务标签、统计和源标定仍从原始任务目录读取。中间工作区在转换结束后自动清理。

## NVIDIA 运行环境

`nvidia/` 随仓库分发的转换脚本及依赖声明取自 [NVIDIA Isaac-GR00T 的固定版本](https://github.com/NVIDIA/Isaac-GR00T/tree/83485ee431d67abd90f3d7032e917df368bef05f/scripts/lerobot_conversion)。NVIDIA 步骤使用 Python 3.10 或 3.11，以及 `PATH` 上的 `ffmpeg`。

在本目录为 NVIDIA 工具准备独立环境：

```bash
uv venv --python 3.10 nvidia/.venv
uv pip install --python nvidia/.venv/bin/python -r nvidia/pyproject.toml
```

也可以通过环境变量 `WUJIEDONGLI_NVIDIA_PYTHON` 指向已安装 NVIDIA 依赖的 Python。批处理入口继承该变量。转换器优先使用该变量，其次使用 `nvidia/.venv`，最后使用调用转换器的 Python。

## 本地转换

从仓库根目录运行：

```bash
python third_party/Multi-Frequency-LeRobot/format_convert/wujiedongli/convert_wujiedongli.py \
  --source "$HOME/data/wujiedongli/batch_0000001/task-1000" \
  --output-dir "$HOME/data/wujiedongli_humancoin/batch_0000001" \
  --resume
```

源任务须已完整下载。`--resume` 会复用已完成且与源任务匹配的 `task-*-episode_XXXXXX` 目录。

## 批次流水线

在仓库根目录运行，需配置 KS3、HumanCOIN 加载器、Argus API 和上述 NVIDIA 环境。默认保留本地文件。

```bash
bash scripts/wujiedongli/run_background.sh --batch-id 1 --delete-local
```

后台脚本会打印进程 PID、日志和 PID 文件路径。可用 `tail -f <日志路径>` 查看进度。

批处理先下载 task 共用的元数据和 episode 索引。每个 worker 每次只下载当前 episode 引用的 Parquet、双目视频、深度和 IMU 对象。如果多条 episode 引用同一个 KS3 对象，只下载一次。该条完成转换、HumanCOIN 加载检查、Argus 标注和 KS3 上传校验后，再下载下一条。有成功条目时发布 `final_batch_csv`，同一任务的每条成功 episode 各占一行。指定 `--delete-local` 时，整批成功且清单回读校验通过后删除本次下载和转换的数据。
