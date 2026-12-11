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
  --output-dir "$HOME/data/prt/raw" \
  --jobs 32
```

也可以读取第一步生成的本地 CSV。以下命令和上面的命令写入同一批次目录。

```bash
/opt/ego/bin/python -m humancoin_datasets.download_data.prt.run \
  --batch-csv "$HOME/data/prt/chunk_batches/batch_0000001.csv" \
  --output-dir "$HOME/data/prt/raw" \
  --jobs 32
```

每批保留日期、设备、会话和 chunk 层级。以 `--output-dir "$HOME/data/prt/raw"` 为例，各批共用 `prt/calibration_archive/`。

```text
prt/
├── calibration_archive/1150065703226042300106/<SHA-256>.xml
└── raw/batch_0000001/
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
  --source "$HOME/data/prt/raw/batch_0000001" \
  --output-dir "$HOME/data/prt_humancoin/batch_0000001" \
  --ffmpeg /opt/ego/bin/ffmpeg
```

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
