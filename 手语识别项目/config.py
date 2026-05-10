"""
全局配置文件 — 所有可调超参数集中管理
"""

from pathlib import Path

# ========================
# 路径配置
# ========================
PROJECT_ROOT = Path(__file__).parent

DATA_DIR = PROJECT_ROOT / "data" / "raw"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
LOG_DIR = PROJECT_ROOT / "logs"

# 自动创建目录
for d in [DATA_DIR, CHECKPOINT_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ========================
# 摄像头 & 画面参数
# ========================
CAMERA_ID = 0               # 默认摄像头
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
DISPLAY_FPS = 30            # 摄像头采集帧率
INFERENCE_INTERVAL = 3      # 每 N 帧推理一次（≈10fps at 30fps capture）

# ========================
# 关键点提取 (MediaPipe)
# ========================
MP_MAX_NUM_HANDS = 2        # 最多检测双手
MP_MIN_DETECTION_CONFIDENCE = 0.7
MP_MIN_TRACKING_CONFIDENCE = 0.5

# ========================
# 时序模型参数
# ========================
WINDOW_SIZE = 30            # 滑动窗口帧数（≈1 秒窗口）
HAND_LANDMARKS = 21         # MediaPipe 每只手 21 个关键点
COORDS_PER_POINT = 3        # x, y, z
NUM_HANDS = 2               # 双手

# 输入特征维度: 21点 × 2手 × 3坐标 = 126
INPUT_FEATURES = HAND_LANDMARKS * NUM_HANDS * COORDS_PER_POINT  # 126

# Bi-LSTM 参数
LSTM_HIDDEN_SIZE = 256
LSTM_NUM_LAYERS = 2
LSTM_DROPOUT = 0.3
LSTM_BIDIRECTIONAL = True

# Attention 参数
ATTENTION_SIZE = 128

# 分类头
NUM_CLASSES = 250           # 词汇量（常见手语词汇 + 手指字母）

# ========================
# 训练超参数
# ========================
BATCH_SIZE = 64
EPOCHS = 200
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
SCHEDULER_STEP_SIZE = 30
SCHEDULER_GAMMA = 0.5

# 训练验证集划分
TRAIN_SPLIT = 0.8
VALID_SPLIT = 0.1
TEST_SPLIT = 0.1

# ========================
# 推理 & 后处理
# ========================
CONFIDENCE_THRESHOLD = 0.85  # 置信度阈值
SMOOTHING_WINDOW = 3         # 时序平滑帧数
DEBOUNCE_FRAMES = 5          # 同一手势连续帧数（去重）

# ========================
# 数据增强
# ========================
AUGMENTATION = {
    "rotation_range": 15,       # 度
    "scale_range": 0.1,         # ±10%
    "time_warp_range": 3,       # 时间扭曲最大偏移帧数
    "gaussian_noise_std": 0.01, # 关键点噪声标准差
}

# ========================
# 输出配置
# ========================
ENABLE_TTS = False          # 是否开启语音朗读
OUTPUT_LANGUAGE = "zh-CN"   # 输出语言
