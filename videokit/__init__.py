# -*- coding: utf-8 -*-
# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""videokit — 视频外周神经原型：抽帧→去重→token 估算；对象跟踪；pipeline."""
from .core import ffmpeg_exe, probe, read_gray_frames, dhash64, hamming, scan, scan_adaptive, save_sheet, revisit
from .objects import track_object, motion_tags, crop_around
from .pipeline import analyze, digest
from .report import build_report, choose_events
from .ocr import ocr_image, ocr_around
from .audio import extract_audio, audio_tokens, audio_highlights

__all__ = ["ffmpeg_exe", "probe", "read_gray_frames", "dhash64", "hamming", "scan", "scan_adaptive", "save_sheet",
           "revisit", "track_object", "motion_tags", "crop_around", "analyze", "digest",
           "build_report", "choose_events", "ocr_image", "ocr_around",
           "extract_audio", "audio_tokens", "audio_highlights"]
__version__ = "0.1.3"
