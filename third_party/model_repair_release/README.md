# HumanCOIN v12 手部骨架修复

使用第 105 轮推理权重修复手部骨架中的跳变、抖动和冻结等异常。输入为 HumanCOIN 录制目录或 100 Hz NumPy 骨架网格，模型在 NVIDIA GPU 上运行。

## GPU 环境

| 组件 | 要求 |
| --- | --- |
| GPU | 支持 CUDA 12.8 的 NVIDIA GPU。服务器实测为 A100-SXM4 40 GB |
| NVIDIA 驱动 | Linux 原生 CUDA 12.8 环境使用 570.26 或更新版本，或使用平台提供的 CUDA 12.8 驱动兼容层 |
| Python | 3.12，服务器验证版本为 3.12.11 |
| PyTorch | `2.7.0+cu128`，对应 CUDA 12.8 |
| NumPy、PyArrow | `numpy>=1.26,<3`、`pyarrow>=18` |

PyTorch 的 CUDA wheel 自带推理所需的 CUDA 用户态运行库。安装依赖后可先确认 PyTorch 能识别 GPU。

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

## 运行修复

在本目录执行。`--device 0` 表示第一个可见的 CUDA GPU。指定 `--episodes 0 3` 只处理第 0 和第 3 段，省略时修复录制目录里的全部段。

```bash
python -B repair.py /path/to/recording /path/to/repaired --device 0
```

输入目录中，每段录制的骨架位于 `data/chunk-*/episode_NNNNNN/observation.hand_skeleton.parquet`。表内需要 `timestamp` 秒级时间戳，以及从 `node00_x` 到 `node49_yaw` 的 300 个 `float32` 骨架列。每个节点的属性顺序为 `x, y, z, roll, pitch, yaw`。前 25 个节点为左手，后 25 个为右手，每手第 0 个节点为腕。位置单位为米，旋转为外旋 XYZ 欧拉角，单位为度。可选的同目录 `observation.marker.parquet` 含 `timestamp`、`code` 两列，用于在指令和想象阶段抑制冻结检测。

脚本在独立输出目录中生成修复骨架和 `observation.hand_skeleton.v12_detection.npz`，并复制已有的阶段标记。骨架保持原始行数、时间戳、腕节点及写回掩码外的观测值。检测文件记录 100 Hz 时间戳、逐指检出和弃修掩码、实际写回的节点掩码及静止阶段。输出目录须位于输入目录之外，且所选录制段的输出目录必须尚不存在。

也可以直接修复 100 Hz 网格，输入形状为 `[T,2,25,6]`，至少 101 帧，手序和单位与 Parquet 相同。

```bash
python -B repair.py grid.npy repaired.npz --grid --device 0
```

## 目录

```text
model_repair_release/
├── README.md
├── requirements.txt
├── repair.py                   # GPU 修复入口
├── recording.py                # 录制读取、网格化与原始行写回
├── config/model.json           # 网络结构、修复窗口和检测阈值
├── checkpoints/v12_epoch105.pt # 第 105 轮推理权重
└── models/
    ├── model.py                # 跨指注意力与时序残差网络
    ├── detector.py             # 规则检测与整指写回范围
    └── geometry.py             # 旋转、插值与骨长投影
```

## 模型与验证

规则检测器先确定整指写回区和弃修区。模型清除这些区域内的原始观测，由可见锚点做线性或限斜率 Hermite 插值。每帧的 450 维姿态与 150 维掩码特征投影到 192 维，再与同帧跨指特征、学习式时间位置编码相加。时序编码器为 4 层 Pre-LN Transformer，每层 8 个注意力头，前馈宽度为 768。输出头预测 450 维残差，叠加到插值基线后正交化旋转并投影骨长，最终只把批准的区域写回原始录制。模型总计 2,410,146 个参数，窗口最多 1,100 帧，写回段最长 1,000 帧，两侧各需 50 帧上下文。

在全量 S1 的 25,626 个配对验证窗上，第 105 轮权重的平均位置误差为 4.662 mm，平均旋转误差为 7.673°。向量跳变由 19,605 次降到 2,163 次，正常近端改动率为 27.63%。
