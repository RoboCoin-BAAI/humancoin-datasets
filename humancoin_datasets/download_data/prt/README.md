# PRT KS3 批次下载

从 `ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/prt/` 列举 `日期/22 位设备编号/会话/chunk_编号/`。每个 chunk 是一条数据。按完整 KS3 URI 排序，每 100 条生成一份 CSV，末批可以少于 100 条。`(2)` 会话副本的相对文件路径、大小和 ETag 与原会话一致时跳过，存在差异时停止生成清单。

## 1. 生成批次 CSV

在配置好 KS3 权限的机器上，从仓库根目录执行。

```bash
/opt/ego/bin/python -m humancoin_datasets.download_data.prt.inventory \
  --output-dir "$HOME/data/prt/chunk_batches"
```

- `batch_0000001.csv`、`batch_0000002.csv` 等为 UTF-8 BOM 编码，单列表头为 `目标路径`，每行一个完整 chunk URI。
- `inventory.json` 中的 `total_chunks` 是总条数，`batches` 记录各批条数，`chunks` 存放路径列表。已有清单时请使用新输出目录。
- 若 KS3 工具或配置安装在别处，可以传 `--ks3-tool` 和 `--ks3-config`。

## 2. 上传批次 CSV

将 `--destination` 设为 PRT 的 KS3 根前缀。通用上传脚本会自动追加 `batch_csv/`，将本地 CSV 上传到 `prt/batch_csv/`。

```bash
/opt/ego/bin/python -m humancoin_datasets.upload_data.base.upload_batches \
  --csv-dir "$HOME/data/prt/chunk_batches" \
  --destination ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/prt/
```

同名 CSV 会被覆盖。加 `--dry-run` 可先预览上传路径。

## 3. 按批次运行完整处理流程

在开发机的仓库根目录运行。使用已配置的 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`。每条 chunk 独立完成下载、转换、抽样加载、标注及结构化、分类上传；使用 `--delete-local` 时，上传核验通过后立即删除该条的原始和转换数据。批次收尾时，只要有上传核验成功的 chunk，就为这些条目发布 GPU 下载用的 `final_batch_csv`。标注沿用 `--retry-once`。

单批运行并保留本地文件。

```bash
/opt/ego/bin/python scripts/prt/pipeline.py --batch-id 1 --keep-local
```

每条上传核验通过后立即清理本地 chunk。

```bash
/opt/ego/bin/python scripts/prt/pipeline.py --batch-id 1 --delete-local
```

按批次范围运行，含起止批次。各批依次处理，每批可并发处理多条 chunk。

```bash
bash scripts/prt/run_background.sh \
  --start-batch 6 \
  --end-batch 10 \
  --workers 4 \
  --jobs 16 \
  --delete-local
```

后台脚本会打印进程 PID、日志和 PID 文件路径。可用 `tail -f <日志路径>` 查看进度。

- 原始数据落在 `$HOME/data/prt/batch_0000001/`，转换结果在 `$HOME/data/prt_humancoin/batch_0000001/`。分阶段日志和上传回执在 `$HOME/data/prt_humancoin/pipeline/`。
- `--workers` 控制批内同时处理的 chunk 数，`--jobs` 控制下载单条 chunk 时的 KS3 文件传输并发数。
- 单条转换失败或分类标签无效（如 `task_name` 为空）时，记录失败、保留该条本地原始数据和 `convert.log`，继续处理同批剩余条目和后续批次。部分失败时，`final_batch_csv` 仅包含已核验的成功条目。没有成功条目时不会覆盖已有清单。所选批次跑完后，只要有失败，进程就返回非零状态。下载、加载校验、标注、上传或清理等环节报错时，仍停止提交新条目，等正在处理的条目收尾后退出。
- 每条上传成功后先保存 `published.json`，再核对本地文件与下载、上传回执并清理。重跑时，已发布的 chunk 只补做未完成的清理，不重新下载、转换、标注或上传。
- 转换结果在 `audios/chunk-000/observation.headband_microphone/episode_000000.aac` 原样保存源 `audio/audio.aac`，不转码。该 AAC 是归档音频，不声明为 HumanCOIN 的 `dtype: audio` 特征；当前加载器只读取 WAV。缺少或为空的音频会阻止转换结果被复用、标注和上传。
- 共享标定归档、阶段日志和批次映射会保留。
