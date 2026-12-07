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

通用下载入口以 URI 的末级目录名作为本地名称。同批的 `chunk_000/` 可能来自多个会话，批量下载这些清单需要保留源目录层级。

## 下载配套清单和标定

Excel 和标定在会话目录之外。整批处理前下载一次并保留标定的源目录名。后续按会话名查 Excel，按源 URI 中的设备编号查 XML。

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
