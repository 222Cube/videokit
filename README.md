# videokit — a low-fi, unofficial take on OpenAI GPT-6.3 Astra's joint video encoding

**Design philosophy** — copy how humans watch video. The eye does not shove every frame into the brain: it ignores repeated images, locks onto what changes, and lets retinal / peripheral nerves pass only a small amount of meaningful information — changes, objects, text — up to the brain (the LLM).

This project builds that idea in Python using off-the-shelf OpenCV / RapidOCR and friends: **sample frames → perceptual-hash dedupe → object tracking / OCR → event timeline + illustrated report**. No model API calls, no training — just local preprocessing.

> OpenAI's GPT-6.3 Astra jointly encodes multiple video frames inside the model, using fewer tokens than frame-by-frame processing. We can't touch that inner layer, so we do the cheap part *before* the model: drop redundant frames and squeeze objects / text / key events into fewer inputs. Low-fi, but local, free and hackable.
>
> Early prototype (since 2026-12-18). Published to find people to use it and poke holes in it.

中文版：[README.zh-CN.md](README.zh-CN.md)

## What it does

- `probe(video)` — duration / resolution / fps
- `scan(video, fps=1, threshold=8)` — sample at `fps`; compare a 64-bit dHash against the **last kept** key frame, keep the frame only if the Hamming distance is ≥ `threshold`; returns `events` (t / dh / mad) plus a token estimate
- `revisit(video, t0, t1, fps=8)` or `scan(..., start=, duration=)` — re-sample a time window at a higher fps (timestamps stay in the original timeline)
- `track_object(video, bbox_norm, fps=10)` — OpenCV `TrackerMIL` + HSV colour histogram + bbox motion / speed; `motion_tags()` gives a coarse moving/still tag
- `crop_around(video, t, bbox_norm, pad=1.5)` — crop a patch around the object (for OCR, or to show a model)
- `ocr_image(image)` / `ocr_around(...)` — RapidOCR, local Chinese OCR
- `analyze(...)` / `digest(...)` — fuse `scan` events with `track` state into a few lines of text
- `build_report(...)` — Markdown/HTML illustrated report (images embedded as data URIs)

**Token estimate**: a public anchor of ~404 image tokens per 768×432 frame (not an exact count for any particular tokenizer — just a yardstick for before/after).

## Install

Python 3.9+.

```bash
pip install -r requirements.txt
```

`imageio-ffmpeg` ships its own ffmpeg; an ffmpeg on PATH is also used.

> The code first looks for sibling `工具库/pylibs` and `工具库/pylib_img` folders (the author's local dependency directory), then falls back to normal imports / ffmpeg on PATH. A normal `pip install` is all a clone needs.

## Quick start

```python
import videokit

r = videokit.scan("video.mp4", fps=1.0, threshold=8)
print(r["sampled_frames"], "->", r["kept_frames"], "frames; saved", r["saved_pct"], "%")
print([e["t"] for e in r["events"]])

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

CLI:

```bash
python -m videokit video.mp4 --fps 1 --threshold 8 --sheet sheet.png
python -m videokit.report video.mp4 out_dir --max-frames 12
```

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

## DeepSeek Harness plugin

This repository is also a DeepSeek Harness bundle (`dsh-videokit`, `engines.dsh: ^0.3.0-rc.3`). It registers **one tool, `videokit`**, which exposes five local actions:

| action | what it does |
| --- | --- |
| `scan` | video + fps + threshold → sampled/kept frame counts, token estimate, change events |
| `revisit` | video + t0 + t1 + fps → scan only that time window at a higher fps |
| `track` | video + normalized bbox → OpenCV MIL tracker summary |
| `ocr` | image path, or video + t + bbox → local RapidOCR text |
| `analyze` | video (+ optional bbox) → compact text digest |

It needs Python 3.9+ on PATH (or set `VIDEOKIT_PYTHON`) and `pip install -r requirements.txt`. The plugin only runs local code; it does not call any model API. Install the directory with the DSH plugin manager (Plugins → Add plugin) or the DSH CLI; the npm package name is `dsh-videokit`.

## LICENSE

[MIT](LICENSE)
