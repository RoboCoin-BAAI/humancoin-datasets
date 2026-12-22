# HumanCOIN pose_from_skeleton

将 HumanCOIN EGOL3 的 MANUS 骨架逐行转换成双手关节角。输出与原始 MANUS hand_pose 的角度通道顺序一致，每只手 20 路，共 40 路，单位为度。脚本使用节点的相对旋转计算近端关节投影和局部屈曲角。

## 安装

解压后在本目录打开终端。建议使用 Python 3.10 或更新版本。

~~~shell
python -m pip install -r requirements.txt
~~~

本包在 Python 3.13.5、NumPy 2.1.3、PyArrow 26.0.1 上完成运行验证。

## 准备数据

- 输入文件名为 observation.hand_skeleton.parquet。数据应使用 EGOL3 MANUS 的 0–24 和 25–49 两个节点块，包含 timestamp、episode_index、节点位置列和 roll/pitch/yaw 旋转列。旋转使用 xyz 外旋，单位为度。
- 脚本用掌部几何确定左右手。如果掌部几何无法区分，可读取同目录下与骨架逐行对齐的 observation.hand_pose.parquet 来判定节点块顺序。这个文件是可选的，角度输出由骨架计算。
- 清单是 UTF-8 文本，每行一个相对于数据根目录的骨架文件路径。例如 data/chunk-000/episode_000000/observation.hand_skeleton.parquet。

## 运行

将下面两条命令中的 /path/to/dataset 都改成你的数据根目录。Windows 可写成 "D:/datasets/session"。第一条命令自动生成清单，第二条先试跑一个文件。

~~~shell
python -c "import sys; from pathlib import Path; root=Path(sys.argv[1]); Path('skeletons.txt').write_text(''.join(p.relative_to(root).as_posix()+'\n' for p in sorted(root.rglob('observation.hand_skeleton.parquet')) if p.is_file()), encoding='utf-8')" "/path/to/dataset"
python convert_skeleton_parquet.py --root "/path/to/dataset" --manifest skeletons.txt --log smoke.jsonl --workers 1 --limit 1
~~~

试跑成功后，执行批量转换。

~~~shell
python convert_skeleton_parquet.py --root "/path/to/dataset" --manifest skeletons.txt --log conversion.jsonl --workers 4
~~~

转换结果写在各输入骨架的同目录，文件名为 pose_from_skeleton.parquet，因此需要对这些目录有写权限。它保留骨架的行数、timestamp 和 episode_index，输出角度是 float32，无法计算的角度写为 null。原始骨架和原始角度文件保持原样。再次运行时，脚本校验并跳过符合格式和时间戳的已有输出。如需基于更新后的骨架重新计算，请先移走旧输出。

JSONL 日志按文件记录 written、verified_existing 或 error。批量运行结束后可查看其中的错误原因和 null_angles 计数。

## 验证范围

在 31 条 HumanCOIN 汉堡任务录制上，逐条取末尾 40% 的帧，将固定几何算法的输出与原始 MANUS 角度逐行对比。约 1,621 万个角度值中，99.835% 的绝对误差在 2° 以内，绝对误差 p99 为 0.156°。
