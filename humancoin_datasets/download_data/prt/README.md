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
- 2026-12-07 核对的 10,929 个 chunk 分为 110 批，前 109 批各 100 条，末批 29 条。
- 若 KS3 工具或配置安装在别处，可以传 `--ks3-tool` 和 `--ks3-config`。

## 2. 上传批次 CSV

将 `--destination` 设为 PRT 的 KS3 根前缀。通用上传脚本会自动追加 `batch_csv/`，将本地 CSV 上传到 `prt/batch_csv/`。

```bash
/opt/ego/bin/python -m humancoin_datasets.upload_data.base.upload_batches \
  --csv-dir "$HOME/data/prt/chunk_batches" \
  --destination ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/prt/
```

同名 CSV 会被覆盖。加 `--dry-run` 可先预览上传路径。

## 3. 下载 chunk 和对应内外参

使用 PRT 下载入口，从 KS3 读取批次 CSV，同时按源路径中的 22 位设备编号下载对应 XML。

视频下载 `vst_left` 和 `vst_right` 两路彩色双目，样例规格为 2328×1748、30 FPS。`cv_lower_camera.mp4` 和 `cv_upper_camera.mp4` 在传输时过滤。音频、IMU、SLAM、手部记录和时间戳等文件一并下载。每条数据在来源记录中用 `selected_video_streams` 标明选用的两路视频。

已有完整四路视频的缓存可以通过 PRT 入口复用，后续转换按 `selected_video_streams` 选择彩色双目。PRT 使用 `.prt_download.json` 记录已下载文件和视频排除规则。

```bash
/opt/ego/bin/python -m humancoin_datasets.download_data.prt.run \
  --batch-id 1 \
  --output-dir "$HOME/data/prt" \
  --jobs 32
```

也可以读取第一步生成的本地 CSV。以下命令和上面的命令写入同一批次目录。

```bash
/opt/ego/bin/python -m humancoin_datasets.download_data.prt.run \
  --batch-csv "$HOME/data/prt/chunk_batches/batch_0000001.csv" \
  --output-dir "$HOME/data/prt" \
  --jobs 32
```

每批保留日期、设备、会话和 chunk 层级，各批共用 `prt/calibration_archive/`。

```text
prt/
├── calibration_archive/1150065703226042300106/<SHA-256>.xml
└── batch_0000001/
    ├── download_manifest.json
    └── 20261030/1150065703226042300106/20260702_230621_JWRZSL/chunk_000/
        ├── calibrations/source.json
        ├── chunk_timestamps.json
        ├── vst_left/
        ├── vst_right/
        └── …
```

- 下载器在三个标定目录中查找 `<设备编号>.xml`。同名文件的大小和 ETag 一致时采用该标定。同名文件有差异或缺失时，对应 chunk 记为失败，并继续处理其他数据。
- XML 下载后检查大小和结构，再按设备编号与 SHA-256 归档。同一设备的同一份 XML 跨批次只落盘一次；重跑不会把已绑定的 chunk 改到不同版本。
- 每个 chunk 的 `calibrations/source.json` 保存 `source_uri`、`device_id`、`calibration_sha256`、`calibration_source_uris` 和 `selected_video_streams`。批次的 `download_manifest.json` 里，成功条目的 `relative_path` 和 `calibration_path` 均相对于批次目录。
- `--output-dir` 目录名为 `raw` 时，归档和 `raw/` 同级；其他情况下，归档在指定输出目录内，与各批次同级。复制原始数据去另一台机器重新转换时，需要带上归档并保留相对目录结构。
- 下载成功后保存回执并检查两路彩色视频。重跑时核对并复用已完成的文件，既有的内嵌 XML 会保留。视频下载中断或失败时，临时数据保留在对应会话的 `.downloads/` 下。
- 使用 `--ks3-tool` 和 `--ks3-config` 可指定本机工具和配置路径。

## 4. 转换、去畸变与立体矫正

先用 `--max-frames 90` 生成样例确认，再执行整批转换。转换说明见 [PRT 转换 README](../../../third_party/Multi-Frequency-LeRobot/format_convert/prt/README.md)。每个 chunk 单独输出，保留源目录层级。

```bash
/opt/ego/bin/python third_party/Multi-Frequency-LeRobot/format_convert/prt/convert_prt.py \
  --source "$HOME/data/prt/batch_0000001" \
  --output-dir "$HOME/data/prt_humancoin/batch_0000001" \
  --ffmpeg /opt/ego/bin/ffmpeg
```

## 5. 标注数据

在仓库根目录执行，将 `dataset` 设为单条转换结果目录，用矫正后的左目视频生成结构化标注。

```bash
dataset="$HOME/data/prt_humancoin/batch_0000001/20261030/1150065703226042300106/20260702_230621_JWRZSL/chunk_000"
/opt/ego/bin/python third_party/argus/review/base/run.py \
  --data "$dataset/videos/chunk-000/observation.images.head_left_rectified/episode_000000.mp4" \
  --output "$dataset/annotation/episode_000000_structured.json" \
  --retry-once
```

`--retry-once` 会在付费标注返回失败状态码 1 时重新尝试一次，可能产生额外模型费用。已有的有效标注会直接复用。

## 6. 上传已标注的转换结果

在仓库根目录执行。命令与其他厂家的上传入口一致。

```bash
/opt/ego/bin/python -m humancoin_datasets.upload_data.prt.run \
  --batch-dir "$HOME/data/prt_humancoin/batch_0000001" \
  --destination ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/prt/prt_humancoin/ \
  --dry-run
```

上传前，每条 chunk 需要 `annotation/episode_000000_structured.json`，其中包含 `scene_classification.area`、`common_task_name` 和 `task_name`。分组从标注和视频元数据生成，格式为 `l1_{area}_{common_task_name}_{宽}x{高}_{fps}fps_{views}views`。组内名称包含具体任务名和原始 chunk 的日期、设备、会话、chunk 编号。

例如，标注为 `study_room / assemble_task / assemble paper craft`，视频为 1846×1386、30 FPS、双目时，生成以下相对路径。

```text
l1_study_room_assemble_task_1846x1386_30fps_2views/
└── l1_study_room_assemble_paper_craft_20261030_1150065703226042300106_20260702_230621_JWRZSL_chunk_000/
```

确认预览路径后去掉 `--dry-run` 才会上传。上传前抽样检查 HumanCOIN 能否读回数据，上传后核对 KS3 对象大小。批次内至少一条通过核对后，仅将已核验的原始 chunk URI 到成品 URI 的映射写入并上传到 `final_batch_csv/batch_0000001.csv`，供 GPU 下载入口使用。传入 `session-…-episode_000000` 单条目录时，可预览或上传该条成品，批次映射只在标准批次目录模式下生成。

## 7. 按批次运行完整处理流程

在开发机的仓库根目录运行。使用已配置的 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL`。每条 chunk 独立完成下载、转换、抽样加载、标注及结构化、分类上传；使用 `--delete-local` 时，上传核验通过后立即删除该条的原始和转换数据。批次收尾时，只要有上传核验成功的 chunk，就为这些条目发布 GPU 下载用的 `final_batch_csv`。标注沿用 `--retry-once`。

单批运行并保留本地文件。

```bash
/opt/ego/bin/python scripts/prt/pipeline.py --batch-id 1 --keep-local
```

每条上传核验通过后立即清理本地 chunk。

```bash
/opt/ego/bin/python scripts/prt/pipeline.py --batch-id 1 --delete-local
```

后台按批次范围运行，含起止批次。各批依次处理，每批可并发处理多条 chunk。

```bash
bash scripts/prt/run_background.sh \
  --start-batch 6 \
  --end-batch 10 \
  --workers 4 \
  --jobs 16 \
  --delete-local
```

- 原始数据落在 `$HOME/data/prt/batch_0000001/`，转换结果在 `$HOME/data/prt_humancoin/batch_0000001/`。后台日志默认在 `$HOME/logs/prt/`，分阶段日志和上传回执在 `$HOME/data/prt_humancoin/pipeline/`。
- `--workers` 控制批内同时处理的 chunk 数，`--jobs` 控制下载单条 chunk 时的 KS3 文件传输并发数。
- 单条转换程序报错时，记录失败、保留该条本地原始数据和 `convert.log`，继续处理同批剩余条目和后续批次。部分失败时，`final_batch_csv` 仅包含已核验的成功条目。没有成功条目时不会覆盖已有清单。所选批次跑完后，只要有失败，进程就返回非零状态。下载、加载校验、标注、上传或清理等环节报错时，仍停止提交新条目，等正在处理的条目收尾后退出。
- 每条上传成功后先保存 `published.json`，再核对本地文件与下载、上传回执并清理。重跑时，已发布的 chunk 只补做未完成的清理，不重新下载、转换、标注或上传。
- 转换结果在 `audios/chunk-000/observation.headband_microphone/episode_000000.aac` 原样保存源 `audio/audio.aac`，不转码。该 AAC 是归档音频，不声明为 HumanCOIN 的 `dtype: audio` 特征；当前加载器只读取 WAV。缺少或为空的音频会阻止转换结果被复用、标注和上传。
- 共享标定归档、阶段日志和批次映射会保留。

## 下载配套清单和标定

PRT 下载入口自动取得本批需要的 XML。若还需要三份 Excel 和全部源标定，可以执行下面的归档命令，保留源目录名。后续按会话名查 Excel，按设备编号查 XML。

```bash
prt_dir="$HOME/data/prt"
ks3_tool=/opt/ks3/ks3util-2.18
ks3_config=/opt/ks3/ks3util-config-team
source=ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/prt
(
  mkdir -p "$prt_dir/refs" || exit 1
  for file in 清单.xlsx 280小时清单.xlsx 373小时清单.xlsx; do
    "$ks3_tool" -c "$ks3_config" cp "$source/$file" "$prt_dir/refs/$file" || exit 1
  done
  for directory in 内外参 280小时内外参 373小时内外参; do
    mkdir -p "$prt_dir/refs/$directory" || exit 1
    "$ks3_tool" -c "$ks3_config" -r cp "$source/$directory/" "$prt_dir/refs/$directory/" || exit 1
  done
)
```
