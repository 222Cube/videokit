# -*- coding: utf-8 -*-
"""videokit 的对象层：现成 OpenCV 跟踪器 + 颜色特征 (=「给一个东西建档，然后一直认它」)。

依赖：opencv-headless（在 工具库/pylibs，见 工具库/注释.md —— 别删；videokit 会自动加 sys.path）
  - cv2.TrackerMIL：从第一帧的框开始跟
  - HSV 2D 颜色直方图：比较外观变没变
  - 速度：中心位移 (px/s)

不训练、不调模型。语义动作（“在发射东西/在挨打”）需要后面再加规则或问模型。
"""
from __future__ import annotations

import math
from typing import Any


def _cv2():
    import cv2
    return cv2


def _to_px(bbox_norm, w: int, h: int):
    x0, y0, x1, y1 = bbox_norm
    x = max(0, min(w - 1, int(round(x0 * w))))
    y = max(0, min(h - 1, int(round(y0 * h))))
    x1p = max(x + 1, min(w, int(round(x1 * w))))
    y1p = max(y + 1, min(h, int(round(y1 * h))))
    return (x, y, x1p - x, y1p - y)


def _hist(frame, bbox):
    cv2 = _cv2()
    x, y, w, h = [int(v) for v in bbox]
    w = max(1, w); h = max(1, h)
    roi = frame[y:y + h, x:x + w]
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


def track_object(video: str, bbox_norm, fps: float = 2.0, width: int = 320) -> dict[str, Any]:
    """从第一帧的归一化框 bbox_norm=(x0,y0,x1,y1) 开始跟一个对象。

    返回 rows: [{t, bbox, hist_corr, dx, dy, speed, ok}, ...]
    hist_corr: 与第一帧的颜色直方图相关度 (1=像)；speed: px/s（在 width 缩放后的坐标）
    """
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError("cv2 could not open video: %s" % video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(src_fps / max(fps, 0.01))))
    tracker = cv2.TrackerMIL_create()
    inited = False
    base_hist = None
    last_center = None
    rows = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step != 0:
            idx += 1
            continue
        t = idx / src_fps
        h0, w0 = frame.shape[:2]
        sc = width / float(w0)
        frame = cv2.resize(frame, (width, int(h0 * sc)))
        if not inited:
            bbox = _to_px(bbox_norm, frame.shape[1], frame.shape[0])
            tracker.init(frame, bbox)
            base_hist = _hist(frame, bbox)
            cx, cy = bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2
            last_center = (cx, cy)
            inited = True
            rows.append({"t": round(t, 2), "ok": True, "bbox": [int(v) for v in bbox],
                         "hist_corr": 1.0, "dx": 0.0, "dy": 0.0, "speed": 0.0})
        else:
            ok2, bbox = tracker.update(frame)
            if not ok2:
                rows.append({"t": round(t, 2), "ok": False, "bbox": None,
                             "hist_corr": None, "dx": None, "dy": None, "speed": None})
            else:
                x, y, w, h = [int(v) for v in bbox]
                hh = _hist(frame, (x, y, w, h))
                corr = float(cv2.compareHist(base_hist, hh, cv2.HISTCMP_CORREL)) if hh is not None else -1.0
                cx, cy = x + w / 2, y + h / 2
                dx, dy = cx - last_center[0], cy - last_center[1]
                last_center = (cx, cy)
                rows.append({"t": round(t, 2), "ok": True, "bbox": [x, y, w, h],
                             "hist_corr": round(corr, 3), "dx": round(dx, 1), "dy": round(dy, 1),
                             "speed": round(math.hypot(dx, dy) * fps, 1)})
        idx += 1
    cap.release()
    good = [r for r in rows if r.get("ok")]
    corrs = [r["hist_corr"] for r in good if r.get("hist_corr") is not None]
    return {"video": str(video), "bbox_norm": list(bbox_norm), "fps_sample": fps,
            "frames": len(rows), "rows": rows,
            "hist_corr_min": min(corrs) if corrs else None,
            "hist_corr_mean": round(sum(corrs) / len(corrs), 3) if corrs else None}


def motion_tags(result: dict[str, Any], speed_thr: float = 8.0) -> list[str]:
    """很粗的动作提示：静止 / 移动（不是语义动作）。"""
    tags = []
    for r in result["rows"]:
        if r.get("ok") and r.get("speed") is not None:
            if r["speed"] >= speed_thr:
                tags.append("moving")
            elif r["t"] > 0:
                tags.append("still")
    return tags


def crop_around(video: str, t: float, bbox_norm, pad: float = 1.5,
                out_png: str | None = None) -> dict[str, Any]:
    """「截取附近的文字」的入口：在 t 秒，把 bbox 放大 pad 倍裁一小块（留给 OCR / 给模型看）。

    返回 {t, path, crop_path, bbox_norm_pad, bbox_px, size}
    """
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError("cv2 could not open video: %s" % video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = max(0, int(round(t * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("could not read frame at t=%s" % t)
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = bbox_norm
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    bw, bh = (x1 - x0) * pad, (y1 - y0) * pad
    nx0 = max(0, int((cx - bw / 2) * w))
    ny0 = max(0, int((cy - bh / 2) * h))
    nx1 = min(w, int((cx + bw / 2) * w))
    ny1 = min(h, int((cy + bh / 2) * h))
    nx1 = max(nx0 + 1, nx1); ny1 = max(ny0 + 1, ny1)
    crop = frame[ny0:ny1, nx0:nx1]
    if out_png:
        cv2.imwrite(str(out_png), crop)
    return {"t": t, "path": (str(out_png) if out_png else None),
            "bbox_norm_pad": [nx0 / w, ny0 / h, nx1 / w, ny1 / h],
            "bbox_px": [nx0, ny0, nx1 - nx0, ny1 - ny0],
            "size": [int(nx1 - nx0), int(ny1 - ny0)]}
