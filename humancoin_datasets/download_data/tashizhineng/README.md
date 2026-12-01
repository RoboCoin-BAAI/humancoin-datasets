# tashizhineng KS3 下载清单

从 ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/tashizhineng/ 列举以 worldcode_ 开头的直属目录。每个目录是一条数据。目录按完整 KS3 URI 去重、排序，每 100 条生成一份 CSV，最后一批可以少于 100 条。

## 生成清单

在安装了 KS3 工具并配置好权限的开发机上，从仓库根目录执行：

cd ~/humancoin-datasets
/opt/ego/bin/python -m humancoin_datasets.download_data.tashizhineng.inventory \
  --output-dir "$HOME/data/tashizhineng/batches"

--output-dir 必填。把示例路径换成任意可写的本地目录。目录不存在时会创建。如果目录已有 batch_*.csv 或 inventory.json，请指定一个新目录。

## 查看输出

- batch_0000001.csv、batch_0000002.csv 等批次清单。表头为 目标路径，每行是一个完整的 KS3 源目录 URI。
- inventory.json 记录来源、总目录数、各批次条数及目录列表。

head -n 5 "$HOME/data/tashizhineng/batches/batch_0000001.csv"

命令只列举 KS3 目录并写本地清单。.Trash-1000 和嵌套目录不会进入清单，下载和上传由后续命令执行