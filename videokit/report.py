# -*- coding: utf-8 -*-
"""videokit.report — 图文报告（Markdown + HTML），像插了图的 Word。

版式：标题 → 图 → 说明 → 下一张图 → 说明。
图片用 **base64 data URI 直接嵌在文件里**，不依赖相对 img/ 路径，放到哪都不会裂。

用法：
  python -m videokit.report <video> <out_dir> [--fps 1] [--threshold 8] [--max-frames 12] [--width 960]
"""
from __future__ import annotations

import argparse
import base64
import html
from pathlib import Path

from .core import scan, probe

import cv2


def _grab(video: str, t: float, max_width: int = 960):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError("cannot open " + str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
    ok, fr = cap.read()
    cap.release()
    if not ok:
        return None
    h, w = fr.shape[:2]
    if w > max_width:
        fr = cv2.resize(fr, (max_width, int(h * max_width / w)))
    return fr


def choose_events(events, max_frames: int = 12):
    """第一个事件必留；其余按变化分（dh+mad）取最大的，再按时间排序。"""
    if len(events) <= max_frames:
        return list(events)
    must = [events[0]]
    rest = sorted(events[1:], key=lambda e: -(e.get("dh", 0) + e.get("mad", 0)))
    chosen = must + rest[:max_frames - 1]
    return sorted(chosen, key=lambda e: e["t"])


def _b64(data: bytes, mime: str = "image/jpeg") -> str:
    return "data:%s;base64,%s" % (mime, base64.b64encode(data).decode("ascii"))


def build_report(video: str, out_dir: str, fps: float = 1.0, threshold: int = 8,
                 max_frames: int = 12, max_width: int = 960,
                 captions: dict | None = None) -> dict:
    """生成 report.md / report.html。

    captions: 可选 {秒数: 这段文字}；没给就用自动的「变化分」说明。
    """
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    img = out / "img"; img.mkdir(exist_ok=True)
    r = scan(video, fps=fps, threshold=threshold)
    chosen = choose_events(r["events"], max_frames)
    p = probe(video)
    captions = captions or {}
    rows = []
    for i, e in enumerate(chosen):
        fr = _grab(video, e["t"], max_width)
        if fr is None:
            continue
        name = "f%02d_%06.2fs.jpg" % (i, e["t"])
        fp = img / name
        cv2.imwrite(str(fp), fr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        uri = _b64(fp.read_bytes())
        auto = ("第 %d 张关键帧（%.1fs）。与上一张留下的关键帧相比：dHash 汉明距离 %s（0–64，越大越不同），"
                "灰度平均绝对差 %s。" % (i + 1, e["t"], e["dh"], e["mad"]))
        text = captions.get(e["t"], captions.get(str(e["t"]), auto))
        rows.append({"t": e["t"], "dh": e["dh"], "mad": e["mad"], "img": "img/" + name,
                     "uri": uri, "text": text})

    title = Path(video).name
    header = [
        "# videokit 图文报告 · %s" % title, "",
        "> %.1fs ｜ %s×%s ｜ %s fps ｜ 抽 %.0f fps，阈值 %s" % (
            r.get("duration") or 0, p.get("width"), p.get("height"), p.get("fps"), r["fps"], r["threshold"]), ">",
        "> 抽 %d 帧 → 留 %d 帧（省 %.1f%%）｜ token 估算 %d → %d" % (
            r["sampled_frames"], r["kept_frames"], r["saved_pct"], r["naive_tokens"], r["kept_tokens"]), ">",
        "> 下面展示变化最大的 %d 帧（共 %d 个事件）" % (len(rows), r["kept_frames"]), "",
    ]
    md = list(header)
    for i, e in enumerate(rows):
        md += ["---", "", "## %02d｜%.1fs" % (i + 1, e["t"]), "",
               "![%s 第 %d 帧](%s)" % (title, i + 1, e["uri"]), "", e["text"], ""]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    esc = html.escape
    h = ["<!doctype html><meta charset='utf-8'><title>%s</title>" % esc(title),
         "<style>body{max-width:1080px;margin:24px auto;padding:0 16px;font-family:system-ui,'Microsoft YaHei',sans-serif;line-height:1.7}"
         "img{max-width:100%;border-radius:8px;border:1px solid #ddd}"
         "section{margin:28px 0;padding-top:8px;border-top:1px solid #eee}"
         ".k{color:#666;font-size:14px} h2{margin:8px 0} .cap{font-size:17px}</style>",
         "<h1>videokit 图文报告 · %s</h1>" % esc(title),
         "<p class='k'>%.1fs ｜ %s×%s ｜ %s fps ｜ 抽 %.0f fps，阈值 %s ｜ 抽 %d 帧 → 留 %d 帧（省 %.1f%%）｜ token %d → %d</p>" % (
             r.get("duration") or 0, p.get("width"), p.get("height"), p.get("fps"), r["fps"], r["threshold"],
             r["sampled_frames"], r["kept_frames"], r["saved_pct"], r["naive_tokens"], r["kept_tokens"])]
    for i, e in enumerate(rows):
        h.append("<section><h2>%02d｜%.1fs</h2><img alt='第 %d 帧' src='%s'><p class='cap'>%s</p></section>" % (
            i + 1, e["t"], i + 1, e["uri"], esc(e["text"])))
    (out / "report.html").write_text("\n".join(h), encoding="utf-8")
    return {"md": str(out / "report.md"), "html": str(out / "report.html"), "frames": len(rows),
            "sampled": r["sampled_frames"], "kept": r["kept_frames"], "saved_pct": r["saved_pct"],
            "md_bytes": (out / "report.md").stat().st_size}


def main():
    ap = argparse.ArgumentParser(prog="videokit.report")
    ap.add_argument("video")
    ap.add_argument("out_dir")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--threshold", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=12)
    ap.add_argument("--width", type=int, default=960)
    a = ap.parse_args()
    res = build_report(a.video, a.out_dir, fps=a.fps, threshold=a.threshold,
                       max_frames=a.max_frames, max_width=a.width)
    print(res)


if __name__ == "__main__":
    main()
