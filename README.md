# videokit — a low-fi, unofficial take on OpenAI GPT-6.3 Astra's joint video and audio encoding

**Two Astra signatures, rebuilt from spare parts.** A composite plugin that pairs (1) **video key-frame dedupe** — dHash sampling, tracking, OCR — with (2) **low-fi audio tokens** — 50 ms DSP features, onset highlights and per-event audio annotations.

**Design philosophy** — copy how humans watch and hear video. The eye does not shove every frame into the brain: it ignores repeated images, locks onto what changes, and lets retinal / peripheral nerves pass only a small amount of meaningful information — changes, objects, text, and sound — up to the brain (the LLM).

This project builds that idea in Python using off-the-shelf OpenCV / RapidOCR and friends: **sample frames → perceptual-hash dedupe → object tracking / OCR → 50 ms audio features → event timeline + illustrated report**. No model API calls, no training — just local preprocessing.

> OpenAI's GPT-6.3 Astra jointly encodes multiple video frames inside the model, using fewer tokens than frame-by-frame processing, and takes audio natively as tokens. We can't touch that inner layer, so we do the cheap part *before* the model: drop redundant frames, squeeze objects / text / key events into fewer inputs, and summarise the soundtrack as a few onset highlights. Low-fi, but local, free and hackable.
>
> Early prototype (since 2026-12-18). Published to find people to use it and poke holes in it.

中文版：[README.zh-CN.md](README.zh-CN.md)

[![declauded](https://raw.githubusercontent.com/delip/declauded/main/declauded.svg)](https://github.com/delip/declauded)
[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)

**No Claude** — videokit is built for DeepSeek Harness and runs locally: it does not integrate Claude, call Anthropic APIs, or depend on Claude Code.

## What it does

- `probe(video)` — duration / resolution / fps
- `scan(video, fps=1, threshold=8)` — sample at `fps`; compare a 64-bit dHash against the **last kept** key frame, keep the frame only if the Hamming distance is ≥ `threshold`; returns `events` (t / dh / mad) plus a token estimate
- `scan_adaptive(video, budget_frames=12, candidate_fps=4)` — **new in 0.1.2, budget-aware two-level scan**: probe densely and cheaply, score every candidate by local change energy (`dh + mad`), then keep at most `budget_frames` representatives with energy-weighted stratified quantiles. More frames land in busy stretches, a small uniform floor keeps quiet context covered, frame 0 is always kept. `kept_tokens` is bounded by the frame budget.
- `revisit(video, t0, t1, fps=8)` or `scan(..., start=, duration=)` — re-sample a time window at a higher fps (timestamps stay in the original timeline)
- `track_object(video, bbox_norm, fps=10)` — OpenCV `TrackerMIL` + HSV colour histogram + bbox motion / speed; `motion_tags()` gives a coarse moving/still tag
- `crop_around(video, t, bbox_norm, pad=1.5)` — crop a patch around the object (for OCR, or to show a model)
- `ocr_image(image)` / `ocr_around(...)` — RapidOCR, local Chinese OCR
- `analyze(...)` / `digest(...)` — fuse `scan` events with `track` state into a few lines of text
- `build_report(...)` — Markdown/HTML illustrated report (images embedded as data URIs)
- `audio_tokens(video)` / `audio_highlights(...)` — low-fi audio tokens: 50 ms DSP feature blocks + flux-based onset highlights

**Token estimate**: a public anchor of ~404 image tokens per 768×432 frame (not an exact count for any particular tokenizer — just a yardstick for before/after).

## Install

Python 3.9+.

```bash
pip install git+https://github.com/222Cube/videokit.git
# or, from a clone:
pip install -e .
```

`imageio-ffmpeg` ships its own ffmpeg; an ffmpeg on PATH is also used. The install pulls numpy, Pillow, opencv-python-headless and RapidOCR; OCR runs locally.

> The source also checks for an optional sibling `工具库` dependency folder used in the author's dev setup; a normal pip install does not need it.

## Quick start

```python
import videokit

r = videokit.scan("video.mp4", fps=1.0, threshold=8)
print(r["sampled_frames"], "->", r["kept_frames"], "frames; saved", r["saved_pct"], "%")
print([e["t"] for e in r["events"]])

# 0.1.2: keep at most 12 frames, spending them where the visual change is dense
rb = videokit.scan_adaptive("video.mp4", budget_frames=12, candidate_fps=4.0)
print(rb["sampled_frames"], "cheap candidates ->", rb["kept_frames"], "frames;", rb["kept_tokens"], "tokens")

# revisit a segment at a higher frame rate
r2 = videokit.revisit("video.mp4", 72, 80, fps=4.0, threshold=8)

# normalized bbox in the first frame: (x0, y0, x1, y1) in [0, 1]
tr = videokit.track_object("video.mp4", (0.30, 0.40, 0.50, 0.65), fps=10.0)

# read text from a screenshot (local OCR)
print(videokit.ocr_image("frame.jpg")[:3])

# scan + track → a short text digest
p = videokit.analyze("video.mp4", bbox_norm=(0.30, 0.40, 0.50, 0.65))
print(videokit.digest(p))
```

## CLI

After `pip install`, the `videokit` command is available (or use `python -m videokit`):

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

Add `--json` for structured output. `videokit --help` lists every command.

## Budget-aware scan (0.1.2, 2026-12-21)

`scan_adaptive` / `videokit scan --budget-frames N` is a **training-free, query-free
front-end heuristic** motivated by recent long-video efficiency work:

- *Rethinking Long-Video Efficiency: A Joint Allocation Perspective on Frames, Pixels, and Front-End Latency* (NeurIPS 2026) argues for allocating a token budget jointly across frames/resolution/front-end latency rather than fixed-fps selection.
- *GMM-EVA: Gaussian Mixture Modeling for Event-Aware Visual Allocation in Long Video Understanding* (arXiv:2607.12557) allocates more key-frame budget to event-dense regions and keeps lighter context elsewhere.
- *FOCUS: Efficient Keyframe Selection for Long Video Understanding* (arXiv:2510.27280), *K-frames* (arXiv:2510.13891) and the survey *When Tokens Talk Too Much* (arXiv:2507.20198) survey related training-free budget allocation / token compression.

What this repo actually implements is **our own lightweight approximation, not a reproduction of those papers**:
dense low-res probing at `candidate_fps`; per-candidate energy = dHash Hamming distance + mean absolute pixel difference from the previous candidate; a 3-sample moving average; a 5%-of-mean uniform floor; then `budget_frames - 1` weighted quantiles of the cumulative energy plus frame 0. Output stays local (no model call, no training, no semantic relevance scorer yet).

Local sanity checks (same machine, 2026-12-21):

| clip | dense cheap candidates | `budget_frames` | kept | kept image-token estimate |
| --- | ---: | ---: | ---: | ---: |
| `seg.ts` (4 s, 2560×1440, nearly static) | 8 @2 fps | 3 | 3 | 1,212 (from 3,232 dense; −62.5%) |
| `q37.mp4` (12.5 s, 1080×1920) | 25 @2 fps | 4 / 8 / 12 | 4 / 8 / 12 | 1,616 / 3,232 / 4,848 |
| `q37.mp4` | 50 @4 fps | 12 | 12 | 4,848 (from 20,200 dense; −76.0%) |

Baseline on `q37.mp4`: fixed dHash at 1/2/4 fps kept 3/4/4 frames (1,212/1,616/1,616 tokens). The budget mode trades a **user-chosen fixed output budget** for denser probing and event-aware allocation; it does not magically dominate dHash on every clip. The numbers above are token/coverage proxies only.

**VLM answer-quality check (tiny pilot, 2026-12-22) — inconclusive.** We ran a blind micro-pilot on these two clips: fixed dHash at 4 fps vs `scan_adaptive` at the same frame count (2 and 4 frames), two questions per clip, one `deepseek-flash` answerer call per cell. Both conditions answered the two global questions correctly. On `seg.ts`, the adaptive set's last frame was at 1.50 s (countdown `00:03`) and missed the final state (`00:01` at 3.75 s, which the dHash set had); on a fine-detail question about `q37.mp4` one call succeeded and another said the text was too blurry even though both sets contain the same t=0 frame. With n=2 clips / 4 questions, shared first frames and barely moving content, this is **not** evidence that one method preserves answer quality better — it only surfaces an end-of-clip coverage risk for the energy-only selector. Details: [A_B_pilot_2026-12-22.md](A_B_pilot_2026-12-22.md).

## Where this came from (measurements / caveats)

- **Nearly static screen recording**: 4 s at 60 fps → sampled 4 frames at 1 fps, kept 1 (tokens 1616 → 404, 75% saved).
- **Fast-moving game footage**: 183 s → sampled 182 frames at 1 fps, kept 85 (53.3% saved).
- Dedupe only removes duplicates. The real saving is **showing the model only the chosen key frames**. We have not done an A/B on answer quality before/after dedupe yet — that is the next step.
- TrackerMIL is sensitive to per-step displacement: in a synthetic test 5 fps lost the object, 10–15 fps tracked it. The initial bbox must be supplied manually; occlusion re-identification is not implemented.
- OCR uses RapidOCR's (rapidocr_onnxruntime) bundled Chinese ONNX models; the first call takes a few seconds to load.
- Report images are base64 data URIs embedded in md/html — no relative paths. Some Markdown previewers will not render data URIs; open `report.html` in a browser.
- Semantic actions ("shooting", "getting hit") are not implemented yet; currently only displacement, colour correlation and a coarse moving/still tag.

## Related tools (not invented here)

- [PySceneDetect](https://github.com/Breakthrough/PySceneDetect) — scene-cut detection
- [ImageHash](https://github.com/JohannesBuchner/imagehash) — aHash/pHash/dHash/wHash
- [videohash](https://github.com/akamhy/videohash) — near-duplicate video detection
- [Video_Page_Extractor](https://github.com/davidhc1230/Video_Page_Extractor) — PHash + SSIM stable-frame selection

Dedupe/keyframes are not a new idea; this repo is just a small, tunable kit for "active video reading under a token budget".

## Audio (low-fi audio tokens)

`audio_tokens(video)` extracts 16 kHz mono audio with ffmpeg and turns every 50 ms into a feature block (20/s — the same anchor Astra uses for audio tokens): RMS loudness `db`, spectral centroid `cen`, spectral flatness `flat`, positive spectral flux `flux`, and low/high band energy ratios.

`audio_highlights(tokens)` picks local flux peaks as onset events. With `analyze(..., with_audio=True)` (the default) each visual event gets the nearest audio token, and the digest adds a few `audio onset` lines (at most 1 per 2 s, max 12).

This is a DSP heuristic, not a neural audio codec, and it does not understand speech or music — it only shows when sound gets louder or its spectrum changes.

## DeepSeek Harness plugin

This repository is also a DeepSeek Harness bundle (`dsh-videokit`, `engines.dsh: ^0.3.0-rc.3`). It registers **one tool, `videokit`**, which exposes six local actions:

| action | what it does |
| --- | --- |
| `scan` | video + fps + threshold → sampled/kept frame counts, token estimate, change events |
| `revisit` | video + t0 + t1 + fps → scan only that time window at a higher fps |
| `track` | video + normalized bbox → OpenCV MIL tracker summary |
| `ocr` | image path, or video + t + bbox → local RapidOCR text |
| `analyze` | video (+ optional bbox) → compact text digest with audio annotations |
| `audio` | low-fi audio tokens (50 ms DSP features) and flux highlights |

It needs Python 3.9+ on PATH (or set `VIDEOKIT_PYTHON`) and `pip install -r requirements.txt`. The plugin only runs local code; it does not call any model API. Install the directory with the DSH plugin manager (Plugins → Add plugin) or the DSH CLI; the npm package name is `dsh-videokit`.

## LICENSE

[MITNC-1.1](LICENSE) — MIT + No Capture; source-available, not OSI open source.
