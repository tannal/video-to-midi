# Video-to-MIDI + Piano Roll 技术方案设计

## 1. 核心判断：先分清输入视频类型

“视频转 MIDI” 实际上有两条截然不同的技术路线，取决于输入视频的形态：

| 场景 | 视频特征 | 最优方案 | 精度 / 成本 |
| :--- | :--- | :--- | :--- |
| **A. 通用音乐/演奏视频**（真钢琴演奏、MV、翻弹等） | 有清晰音频轨，画面角度/光照/手部遮挡复杂 | **音频转 MIDI（AMT 神经网络）**，完全忽略视频帧 | 极高；仅需解码音频轨，计算量远低于视觉模型 |
| **B. Synthesia / 瀑布流教学视频**（底部固定 88 键 + 下落音符条） | 键盘位置固定、按键高亮与下落条颜色规则 | **轻量传统 CV（无 OpenCV，无神经网络）**，直接采样 88 个键位 ROI 像素 | 接近 100% 精确（含左右手分轨）；CPU 毫秒级/秒 |
| **C. 混合/兜底（推荐产品形态）** | 用户可能上传任意视频或 YouTube 链接 | **Audio-first + Synthesia Vision 可选/自动检测**（或双轨交叉校验） | 兼顾通用性与瀑布流场景的极致准确度 |

---

## 2. 对几个关键技术假设的纠偏与澄清

### 2.1 “OpenCV 太重，换简单视觉模型？”
实际上这个成本关系是**反过来的**：
- **OpenCV 的“重”**在于它是一个庞大的通用库（几百 MB 依赖、编译慢），但做 88 键 ROI 采样根本**不需要 OpenCV**。
- 只需要 `ffmpeg`（或 `libav`）把视频流解码成原始 RGB/YUV 帧，或者只裁切底部键盘区域（例如 `1280x120`），用纯 Rust/C++ 读取 88 个固定坐标的像素亮度/色相变化即可——**零 CV 库依赖、零模型权重、单二进制 < 5 MB**。
- 相比之下，哪怕最轻量的视觉神经网络（如 MobileNet / ViT）在推理部署、训练数据工程和显存占用上都比纯像素采样重得多。

### 2.2 “1.5s–3s 离散化与采样”
需要明确区分两个概念：**采样步长（Temporal Resolution）** vs **滑动窗口（Chunk / Window Size）**：
- **不能按 1.5s–3s 间隔抽帧**：音乐中 120 BPM 下的十六分音符只有 **125 ms**，快速琶音/装饰音甚至只有 **30–50 ms**。按 1.5s–3s 抽帧会漏掉绝大多数音符。
- **1.5s–3s 非常适合作为“分段/滑动窗口长度”**：
  - **音频方案（如 Spotify Basic Pitch）**：原生输入就是 **~2.0 秒重叠滑动窗口**（`22,050 Hz` 下 `43,844` 采样点，内部时间分辨率约 `11.6 ms/帧`），窗口间重叠拼接以保留跨边界音符的上下文。
  - **视觉方案（Synthesia）**：必须按视频原生帧率（`30–60 fps`，即 `16–33 ms/帧`）扫描键盘触发线，但可以按 `2s` 切片做并行解码与流式推送。

### 2.3 避免 Python / PyTorch 生态 & CUDA / Tenstorrent 技术栈
完全不需要从零造轮子或自己写底层训练算子：
- **开源现成模型 + 原生推理（Zero Python / Zero PyTorch）**：
  - **Spotify Basic Pitch（Apache-2.0）**：开源且官方提供 **ONNX** 权重（约 20 MB，支持多音轨/复调/弯音）。社区已有纯 C++20 参考实现 [`basicpitch.cpp`](https://github.com/sevagh/basicpitch.cpp)（ONNX Runtime + Eigen + libremidi）。
  - **钢琴专用高精度**：ByteDance `piano_transcription`（CRNN，可一次性导出 ONNX 后脱离 Python，只保留 C++/Rust 推理）。
- **硬件加速后端统一收口到 ONNX / IR**：
  - **CPU / 跨平台**：`ONNX Runtime`（C++ API 或 Rust `ort` crate），几秒即可转录一首 3 分钟曲子。
  - **NVIDIA CUDA**：`ONNX Runtime CUDA / TensorRT Execution Provider`（无需手写 CUDA kernel；若有极低延迟需求，再用 TensorRT C++ API）。
  - **Tenstorrent**：通过 **`TT-Forge-ONNX`**（基于 TT-MLIR）直接将导出的 ONNX 图编译降低到 **`TT-NN` / `TT-Metalium`**（C++ 运行时），无需手写底层 TT kernel，也无需引入 PyTorch 训练栈。

---

## 3. 端到端系统架构

```text
[Web Frontend]
  上传视频 / 粘贴 YouTube URL
        │
        ▼
[API Server (Rust Axum 或 Go)]
  1. Ingest: yt-dlp (仅拉音频流或低清视频流) / 本地上传校验
  2. Probe:  ffprobe 检测音频轨、帧率、分辨率
  3. Router:
     ├── Audio Track (默认通用) ──► ffmpeg 解码 22.05kHz mono PCM
     │                                  │
     │                                  ▼
     │                         2.0s 重叠滑窗分块
     │                                  │
     │                                  ▼
     │                    ONNX Inference (Basic Pitch)
     │                    [CPU | CUDA/TRT | TT-Forge]
     │                                  │
     │                                  ▼
     │                    后处理: Onset/Frame 阈值解码 + 节拍量化
     │
     └── Vision Track (Synthesia 模式) ──► ffmpeg 仅裁切键盘带 (raw RGB)
                                               │
                                               ▼
                                    88 键自动定位 + HSV/亮度差分状态机
                                    (颜色聚类区分左/右手 Track)
                                               │
                                               ▼
  4. MIDI Serializer (midly / libremidi) ──► 输出 .mid + 轻量 Note JSON
        │
        ▼
[Web Piano Roll Preview]
  - Canvas/WebGL 钢琴卷帘 (缩放、拖拽、音符高亮、节拍网格)
  - WebAudio API + SoundFont/合成器 实时同步播放
  - 一键下载 .mid
```

---

## 4. 分阶段落地计划（MVP -> 进阶）

1. **Phase 1（MVP，最快可用）**：
   - Rust/C++ CLI + 本地 Web 服务：`yt-dlp` + `ffmpeg` 提取音频 -> Basic Pitch ONNX 推理 -> 生成 `.mid` 与 Note JSON。
   - 前端单页：上传/URL 输入 + Canvas 钢琴卷帘 + WebAudio 播放 + 下载 MIDI。
2. **Phase 2（Synthesia 零模型视觉引擎）**：
   - 纯 Rust/C++ 键盘自动检测（利用白键周期性 + 黑键 2-3 组分布自动标定 88 键坐标）。
   - `ffmpeg` crop 管道 + 逐帧像素差分状态机 + 左右手颜色分轨。
3. **Phase 3（硬件加速与流式化）**：
   - 接入 CUDA / TensorRT EP 与 Tenstorrent `TT-Forge-ONNX` 后端。
   - WebSocket 分块（2s window）流式返回音符，实现“边解析边预览”。
