# videokit — OpenAI GPT-6.3 Astra 视频 + 音频联合编码的低配版（非官方）

**Astra 两项特色的乞丐版——一个复合插件**：① **视频关键帧去重**（dHash 抽帧 + 跟踪 + OCR）；② **低配 audio tokens**（50ms DSP 特征 + onset 峰值 + 每个画面事件的音频标注）。

**设计理念**：模仿人类怎么看、怎么听——人眼不会把每一帧都原样塞给大脑，而是先忽略重复的画面、盯住关键的变化，由视网膜 / 外周神经把「变化、对象、文字、声音」这些少量重要信息送给大脑（大模型）。

这个项目用 Python 和现成的 OpenCV / RapidOCR 等轮子，把这套思路用代码拼出来：**抽帧 → 感知哈希去重 → 对象跟踪 / OCR → 50ms 音频特征 → 事件与图文报告**。不调用模型 API、不训练，只做本地预处理。

> OpenAI 的 GPT-6.3 Astra 在模型内部对多个视频帧做联合编码，比逐帧处理用的 token 更少，也能直接把声音当 token。我们做不了模型内部那层，就在**喂给模型之前**先把冗余帧筛掉、把对象/文字/关键事件压成更少的输入，再用几条 onset 峰值概括音轨。——低配，但本地、免费、可改。
>
> 早期原型（2026-12-18 起）。公开出来是想找人一起用、一起挑毛病。

[![declauded](https://raw.githubusercontent.com/delip/declauded/main/declauded.svg)](https://github.com/delip/declauded)
[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)

**No Claude** — videokit 是给 DeepSeek Harness 做的本地工具：不集成 Claude、不调用 Anthropic API，也不依赖 Claude Code。

## 能干什么

- `probe(video)`：时长 / 分辨率 / fps
- `scan(video, fps=1, threshold=8)`：按 fps 抽帧；64-bit dHash 与**上一张留下的关键帧**比，汉明距离 ≥ 阈值才留下 → 返回 `events`（t / dh / mad）和 token 估算
- `scan_adaptive(video, budget_frames=12, candidate_fps=4)`：**0.1.2 新增，预算感知两级抽帧**——先用更高 fps 做廉价的低清密探，按局部变化能量（`dh + mad`）给候选帧打分，再用「能量加权分层分位数」保留至多 `budget_frames` 张代表帧；变化密集处多留，少量均匀底噪保证安静段不被完全丢掉，第 0 帧必留。`kept_tokens` 由帧预算封顶
- `revisit(video, t0, t1, fps=8)` 或 `scan(..., start=, duration=)`：对某段视频高帧率回看（时间戳仍是全片的）
- `track_object(video, bbox_norm, fps=10)`：OpenCV `TrackerMIL` + HSV 颜色直方图 + bbox 位移/速度；`motion_tags()` 给粗的 moving/still
- `crop_around(video, t, bbox_norm, pad=1.5)`：按对象附近裁一小块（留给 OCR / 给模型看）
- `ocr_image(image)` / `ocr_around(...)`：RapidOCR 本地中文 OCR
- `analyze(...)` / `digest(...)`：把 `scan` 事件和 `track` 状态合成几行文字摘要
- `build_report(...)`：产出 Markdown/HTML 图文报告（图片用 data URI 内嵌）
- `audio_tokens(video)` / `audio_highlights(...)`：低配 audio tokens——每 50ms 一块的 DSP 特征 + 基于频谱通量的声音峰值

**Token 估算**：用公开锚点 768×432 约 404 image tokens/帧（不是某个 tokenizer 的精确值，只是前后比较的尺子）。

## 安装

Python 3.9+。

```bash
pip install git+https://github.com/222Cube/videokit.git
# 或，在 clone 里：
pip install -e .
```

`imageio-ffmpeg` 自带 ffmpeg；如果 PATH 上已有 ffmpeg 也会用。

> 代码里会先找同级的 `工具库/pylibs`、`工具库/pylib_img`（作者本地放依赖的目录），没有就回退到普通的 import / PATH 上的 ffmpeg。公开克隆时正常 pip 安装即可。

## 快速开始

```python
import videokit

r = videokit.scan("video.mp4", fps=1.0, threshold=8)
print(r["sampled_frames"], "->", r["kept_frames"], "frames; saved", r["saved_pct"], "%")
print([e["t"] for e in r["events"]])

# 0.1.2：最多保留 12 帧，变化越密的地方分到越多预算
rb = videokit.scan_adaptive("video.mp4", budget_frames=12, candidate_fps=4.0)
print(rb["sampled_frames"], "cheap candidates ->", rb["kept_frames"], "frames;", rb["kept_tokens"], "tokens")

# 高帧率回看某一段
r2 = videokit.revisit("video.mp4", 72, 80, fps=4.0, threshold=8)

# 第一帧框住的归一化 bbox: (x0, y0, x1, y1) ∈ [0,1]
tr = videokit.track_object("video.mp4", (0.30, 0.40, 0.50, 0.65), fps=10.0)

# 从截图读字（本地 OCR）
print(videokit.ocr_image("frame.jpg")[:3])

# scan + track → 文字摘要
p = videokit.analyze("video.mp4", bbox_norm=(0.30, 0.40, 0.50, 0.65))
print(videokit.digest(p))
```

## CLI

`pip install` 后 `videokit` 命令可用（也可以用 `python -m videokit`）：

```bash
videokit scan video.mp4 --fps 1 --threshold 8
videokit scan video.mp4 --budget-frames 12 --candidate-fps 4
videokit scan video.mp4 --sheet sheet.png
videokit revisit video.mp4 72 80 --fps 4
videokit analyze video.mp4
videokit analyze video.mp4 --bbox 0.30 0.40 0.50 0.65
videokit audio video.mp4
videokit ocr frame.jpg
videokit ocr video.mp4 77 --bbox 0.30 0.40 0.50 0.65
videokit report video.mp4 out_dir
```

加 `--json` 输出结构化结果。`videokit --help` 列出所有命令。

## 预算感知抽帧（0.1.2，2026-12-21）

`scan_adaptive` / `videokit scan --budget-frames N` 是**不训练、不依赖问题 query 的本地前端启发式**，想法来自最近的长视频效率论文：

- *Rethinking Long-Video Efficiency: A Joint Allocation Perspective on Frames, Pixels, and Front-End Latency*（NeurIPS 2026）：帧数、单帧分辨率、前端延迟应该一起分预算，不是死抽 fps。
- *GMM-EVA: Gaussian Mixture Modeling for Event-Aware Visual Allocation in Long Video Understanding*（arXiv:2607.12557）：事件密集段多分关键帧预算，次要区域留轻量上下文。
- *FOCUS: Efficient Keyframe Selection for Long Video Understanding*（arXiv:2510.27280）、*K-frames*（arXiv:2510.13891）和综述 *When Tokens Talk Too Much*（arXiv:2507.20198）也是相关方向（无需训练的关键帧预算分配 / token 压缩）。

这个仓库实际实现的只是**小汐的轻量近似，不是复现论文**：按 `candidate_fps` 抽低清灰度候选帧；每帧能量 = 与前一候选帧的 dHash 汉明距离 + 像素平均绝对差；3 帧滑动平均；加一个「均值 5%」的均匀底噪做保底；然后取累计能量的 `budget_frames-1` 个加权分位点（加第 0 帧）。全程本地，不调模型、不训练，也还没有语义相关性打分。

本机小测（2026-12-21）：

| 片段 | 廉价候选 | `budget_frames` | 留下 | 图像 token 估算 |
| --- | ---: | ---: | ---: | ---: |
| `seg.ts`（4 秒，2560×1440，几乎不动） | 8 帧 @2fps | 3 | 3 | 1,212（全网 3,232，省 62.5%） |
| `q37.mp4`（12.5 秒，1080×1920） | 25 帧 @2fps | 4 / 8 / 12 | 4 / 8 / 12 | 1,616 / 3,232 / 4,848 |
| `q37.mp4` | 50 帧 @4fps | 12 | 12 | 4,848（全网 20,200，省 76.0%） |

同段 `q37.mp4` 的旧 dHash 基线（1/2/4 fps）留 3/4/4 帧（1,212/1,616/1,616 tokens）。预算模式是「你来定输出最多保留几帧」，用更密的廉价探查换事件感知分配——**不是每个片段都一定比 dHash 更少**。上面只是 token/覆盖代理指标。

**VLM 答案质量小样（2026-12-22，规模很小，结论不确定）**：两条现成片段，固定 dHash@4fps 对 `scan_adaptive`（同样帧数：2 / 4 帧），每段 2 题，每个条件各用一次 `deepseek-flash` 盲答（不知道条件、看不到别组的回答）。两个总览题两边都答对。`seg.ts` 上 adaptive 的最后一帧只到 1.50s（倒计时 `00:03`），没看到最后状态（3.75s 已是 `00:01`，dHash 组有）；`q37.mp4` 的细节题一次答对、一次说字太小看不清，但两组的第一帧是同一张图（SHA-256 相同），整张图的信息都在里面，所以这差异不能归因于抽帧。**样本只有 2 段 / 4 题、共享第 0 帧，内容又近乎静止，不能拿来证明答案质量没变，也不能给两种方法排名**；只暴露出纯能量选择器可能漏掉片尾状态。详见 [A_B_pilot_2026-12-22.md](A_B_pilot_2026-12-22.md)。

## 这是从哪来的（实测 / 坑）

- 对**几乎不动的录屏**：4 秒 60fps → 1fps 抽 4 帧，留 1 帧（tokens 1616 → 404，省 75%）
- 对**一直在动的游戏画面**：183 秒 → 1fps 抽 182 帧，留 85 帧（省 53.3%）
- 去重只省「重复」；真正省的是**只给模型看挑出来的关键帧**。还没有做「去重前后答案质量」的 A/B 评测——这是下一步。
- TrackerMIL 对每步位移敏感：合成测试里 5fps 跟丢、10–15fps 跟住。初始 bbox 要人给；遮挡后重认还没做。
- OCR 用的是 RapidOCR（rapidocr_onnxruntime）自带的中文 ONNX 模型；第一次跑要加载几秒。
- 图文报告的图片用 base64 嵌在 md/html 里，不依赖相对路径；某些 Markdown 预览器会不显示 data URI，用浏览器开 `report.html` 最稳。
- 轨迹/语义动作（「在发射」「在挨打」）还没做，现在只有位移、颜色相关度和粗的 moving/still。

## 相关工具（不是我们发明的）

- [PySceneDetect](https://github.com/Breakthrough/PySceneDetect) — 场景切换检测
- [ImageHash](https://github.com/JohannesBuchner/imagehash) — aHash/pHash/dHash/wHash
- [videohash](https://github.com/akamhy/videohash) — 视频级近重复检测
- [Video_Page_Extractor](https://github.com/davidhc1230/Video_Page_Extractor) — PHash + SSIM 选稳定帧

去重/关键帧不是新点子；这个仓库只是想给「给大模型省 token 的主动看视频」搭一套能自己调参的小工具。

## 声音（低配 audio tokens）

`audio_tokens(video)` 用 ffmpeg 抽 16 kHz 单声道音轨，每 50 ms 一块特征（20 token/秒，和 Astra 的音频 token 锚点一致）：RMS 响度 `db`、频谱质心 `cen`、频谱平坦度 `flat`、正向频谱通量 `flux`、低频/高频占比。

`audio_highlights(tokens)` 挑出通量的局部峰值当作声音起音事件。`analyze(..., with_audio=True)`（默认）会把每个画面事件配上最近的 audio token，digest 里追加几条 `audio onset` 行（每 2 秒最多 1 条，最多 12 条）。

这是 DSP 启发式，不是神经音频编码器，也听不懂说话或音乐——只看声音变响、频谱变化。

## DeepSeek Harness 插件

这个仓库同时是一个 DeepSeek Harness bundle（`dsh-videokit`，`engines.dsh: ^0.3.0-rc.3`）。它注册**一个工具 `videokit`**，六个本地 action：

| action | 干什么 |
| --- | --- |
| `scan` | 视频 + fps + 阈值 → 抽样/保留帧数、token 估算、变化事件 |
| `revisit` | 视频 + t0 + t1 + fps → 只对这个时间窗高帧率重扫 |
| `track` | 视频 + 归一化 bbox → OpenCV MIL 跟踪摘要 |
| `ocr` | 图片路径，或视频 + t + bbox → 本地 RapidOCR 文字 |
| `analyze` | 视频（可带 bbox）→ 带声音标注的精简文本摘要 |
| `audio` | 低配 audio tokens（50ms DSP 特征）与通量峰值 |

需要 PATH 上有 Python 3.9+（或设 `VIDEOKIT_PYTHON`），并 `pip install -r requirements.txt`。插件只跑本地代码，不调用模型 API。可用 DSH 插件管理器（Plugins → Add plugin）或 DSH CLI 安装这个目录；npm 包名是 `dsh-videokit`。

## LICENSE

[MITNC-1.1](LICENSE) — MIT + No Capture；source-available，不是 OSI 开源。
