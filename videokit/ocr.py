# -*- coding: utf-8 -*-
"""videokit.ocr — 读屏幕上的字（RapidOCR / ONNX，本地，不花模型 token）。

用途：对象周围裁一小块 → OCR → 得到名字/数字 → 跟艾比名单对，知道「这是谁」。
依赖都在 工具库/pylibs（rapidocr_onnxruntime 1.4.4 + onnxruntime 1.19.2，见 工具库/注释.md）。
"""
from __future__ import annotations

from .core import *  # noqa: F401,F403  (确保 工具库 的 sys.path 已插入)
from .objects import crop_around

_OCR = None


def _engine():
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR = RapidOCR()
    return _OCR


def ocr_image(image):
    """image: 路径 或 numpy 数组。返回 [{text, score, box}]，按 OCR 引擎顺序。"""
    result, _elapse = _engine()(image)
    out = []
    for it in (result or []):
        box, text, score = it[0], it[1], float(it[2])
        out.append({"text": str(text), "score": round(score, 3), "box": box})
    return out


def ocr_around(video: str, t: float, bbox_norm, pad: float = 1.5, out_png: str = ".work/ocr_crop.png"):
    """在 t 秒，把 bbox 周围放大 pad 倍裁出来 → OCR。返回 crop 信息 + texts 列表。"""
    from pathlib import Path
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    c = crop_around(video, t, bbox_norm, pad=pad, out_png=out_png)
    c["texts"] = ocr_image(out_png)
    return c
