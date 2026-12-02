"""模型契约与默认参数。

WINDOW_SEC / N_INPUT_FRAMES / N_OUTPUT_POINTS 三者由模型结构锁定,改动会破坏推理:
  · 输入: 2 秒窗口均匀取 16 帧 (等效 8fps)、中心裁剪为方形后缩放到 256x256
  · Cosmos 做 4 倍时间压缩、8 倍空间压缩 -> tok_rgb 为 5x32x32 = 5120 tokens
  · 输出: gaze tokenizer 的 num_frames=60、stride=2 -> 固定 30 个 token -> 60 个点
  · 60 点 / 2 秒 = 30fps,与输入的 8fps 不同,模型在时间维做了上采样
"""

WINDOW_SEC = 2.0          # 窗口时间跨度(秒),须按时长而非帧数定义以兼容 60fps 源
N_INPUT_FRAMES = 16       # 送入模型的帧数(等效 8fps)
N_OUTPUT_POINTS = 60      # 模型固定输出的注视点数
OUTPUT_FPS = 30.0         # N_OUTPUT_POINTS / WINDOW_SEC
INPUT_RES = 256           # 模型输入边长
RGB_TOKENS = 5120         # tok_rgb 展平长度,主模型 mask 依赖此值
GAZE_TOKENS = 30          # tok_gaze 长度

# 采样默认值。steps=5 为官方默认;L3 上 steps=3 未变差且更快,steps=1/8 更差。
DEFAULT_STEPS = 5
DEFAULT_CFG = 2.0
DEFAULT_TEMP = 0.01
TOP_P = 0.8
TOP_K = 0.0
