# PRT KS3 批次下载

从 `ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/prt/` 列举 `日期/22 位设备编号/会话/`。每个完整会话是一条数据，包含其所有 `chunk_*`。按完整 KS3 URI 排序，每 100 条生成一份 CSV，末批可以少于 100 条。`(2)` 副本的相对文件路径、大小和 ETag 与原会话一致时跳过，存在差异时停止生成清单。

## 生成清单

在配置好 KS3 权限的机器上，从仓库根目录执行。按实际安装位置设置工具和配置路径。

```bash
prt_dir="$HOME/data/prt"
ks3_tool=/opt/ks3/ks3util-2.18
ks3_config=/opt/ks3/ks3util-config-team

python3 -m humancoin_datasets.download_data.prt.inventory \
  --ks3-tool "$ks3_tool" \
  --ks3-config "$ks3_config" \
  --output-dir "$prt_dir/batches"
```

- `batch_0000001.csv`、`batch_0000002.csv` 等为 UTF-8 BOM 编码，单列表头为 `目标路径`，每行一个完整会话 URI。
- `inventory.json` 记录源路径、各批条数、会话列表和已核对的副本路径。已有清单时请使用新输出目录。
- 2026-12-07 核对的 186 个会话分为 100 条和 86 条两批，原始数据分别约为 8.34 TiB 和 5.70 TiB。

## 下载一批

沿用仓库的通用下载入口，每个会话下载到 `raw/<批次>/<会话名>/`。下载失败时可以使用相同批次和输出目录重跑。

```bash
batch=batch_0000001
python3 -m humancoin_datasets.download_data.base.run \
  --ks3-tool "$ks3_tool" \
  --ks3-config "$ks3_config" \
  --batch-csv "$prt_dir/batches/$batch.csv" \
  --output-dir "$prt_dir/raw/$batch" \
  --jobs 32
```

## 下载配套清单和标定

Excel 和标定在会话目录之外。整批处理前下载一次并保留标定的源目录名。后续按会话名查 Excel，按源 URI 中的设备编号查 XML。

```bash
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
