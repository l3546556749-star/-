# 手语识别系统

基于 MediaPipe + Bi-LSTM + Attention 的实时手语识别项目，通过摄像头捕捉手部关键点序列，将手语动作实时翻译为文本。

---

## 1. 核心痛点

**沟通壁垒**：全球超 7000 万听障人士以手语为第一语言，但健听人普遍不会手语，传统靠文字输入或翻译员的方式效率低成本高。

**时空复杂性**：手语同时包含空间特征（手形、位置）和时间特征（运动轨迹），是典型的时空序列建模问题，简单帧级分类无法捕获动作间时序依赖。

**环境鲁棒性**：光照、背景、肤色、拍摄角度等因素影响端到端视频识别的泛化能力。

**实时性矛盾**：手语交流需系统在 200ms 内完成捕捉到翻译的完整链路，高精度 3D-CNN 计算量大，难以实时。项目采用关键点序列 + 轻量时序模型路线，平衡了精度与速度。

---

## 2. 核心逻辑流

```
摄像头帧 → MediaPipe(21点×2手×3轴) → 滑动窗口[30帧,126维]
    → 1×1 Conv(空间融合) → Bi-LSTM×2(时序建模)
    → Attention(关键帧聚焦) → FC+Softmax(分类) → 后处理输出
```

**长链推理**：是。Bi-LSTM 跨 30 帧（约 1 秒）维护隐状态传递，形成对"起手→运动→收手"完整动作序列的上下文理解；Attention 机制自动给动作峰值帧分配高权重。窗口可扩展至 3 秒以支持连续句子识别。

**多 Agent 协作**：当前为单模型串行架构。扩展方案可将任务拆分为 4 个 Agent——手形识别、运动轨迹分析、LLM 语义理解（纠错）、融合输出（冲突消解 + TTS），Agent 间通过消息队列通信。

### 关键设计

| 决策 | 选择 | 理由 |
|------|------|------|
| 输入 | 关键点序列 | 计算量降 10 倍，鲁棒性提升 |
| 时序模型 | Bi-LSTM + Attention | 双向理解，比单向精度高 5-8% |
| 推理帧率 | 10fps | 手语动作 3-5Hz，足够捕获 |
| 预处理 | MediaPipe | 开箱即用，跨平台 |

---

## 3. 项目结构

```
├── config.py           # 全局配置（窗口大小、模型维度等）
├── data/dataset.py     # 数据加载、预处理、数据增强
├── models/
│   ├── keypoint_extractor.py  # MediaPipe 关键点提取
│   └── slr_model.py           # Bi-LSTM + Attention 时序模型
├── training/train.py   # 训练循环、验证、Checkpoint
├── inference/realtime_demo.py # 摄像头实时推理 Demo
└── utils/visualization.py     # 关键点轨迹 & 注意力可视化
```

## 4. 快速开始

```bash
pip install -r requirements.txt
python inference/realtime_demo.py          # 摄像头实时识别
python training/train.py --data <数据路径>  # 训练模型
```

## 5. 技术栈

MediaPipe → PyTorch → ONNX Runtime → OpenCV

MIT License
