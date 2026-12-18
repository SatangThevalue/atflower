"""
ATFlower Dual-Mode Gradio Inspection & API Dispatch UI (Google Colab, Local PC & RPi 5 7" DSI).

Modes:
  - `full_inspector` (default in Notebook 02 — 6 Tabs):
      1. Flower Inspection & Dispatch (Count + Class/% Breakdown + Focus Meter + Send to API)
      2. Image & Batch Counter (Single/Batch -> CSV + ROI + Calibrated Conf)
      3. Configurable Video & RTSP (Stride + ROI + ByteTrack + MP4/CSV)
      4. Live Camera (ZW LRCP FHD / Webcam + Real-Time Focus Meter + Hailo INT8 Sim + Send API)
      5. Compare 3 Versions (YOLOv8 vs YOLO11 vs YOLO26 + Offline Test Scoreboard)
      6. Settings (API URL, HTTP Method, Auth Header/Key, Timeout, Device ID, Save & Test API)
  - `kiosk_7inch` (Touch-first 800x480 layout for Official Raspberry Pi 7-inch DSI Touchscreen):
      Zero-scroll 4-Tab touch & LAN management interface:
      [ตรวจนับดอกไม้] + [รายละเอียด & ประวัติ] + [โมเดล & ตั้งค่า] + [ระบบ & ปิดเครื่อง].
"""

from __future__ import annotations

import html
import json
import tempfile
from pathlib import Path
from typing import Any, Literal

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from atflower.ui.api_client import (
    ApiSettings,
    append_dispatch_log,
    build_inspection_payload,
    load_api_settings,
    load_recent_dispatch_rows,
    save_api_settings,
    send_inspection_to_api,
)
from atflower.ui.bundle_installer import (
    delete_installed_bundle,
    get_device_lan_telemetry,
    install_model_bundle_zip,
    list_installed_bundles,
)
from atflower.ui.device_power import (
    exit_kiosk_browser,
    get_default_kiosk_pid_file,
    is_raspberry_pi_edge,
    reboot_device,
    shutdown_device,
)
from atflower.ui.engine import ATFlowerInferenceEngine, InferenceOutput
from atflower.ui.video_runner import VideoProcessConfig, process_video_source
from atflower.ui.visualizer import (
    FocusMetrics,
    ROIBox,
    compute_focus_sharpness,
    draw_detections_on_rgb,
)

_FORCE_DARK_JS = """
() => {
    const lockDark = () => {
        if (document.documentElement && !document.documentElement.classList.contains('dark')) {
            document.documentElement.classList.add('dark');
        }
        if (document.body && !document.body.classList.contains('dark')) {
            document.body.classList.add('dark');
        }
    };
    lockDark();
    if (!window.__atflowerDarkObserver) {
        const obs = new MutationObserver(lockDark);
        obs.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
        if (document.body) {
            obs.observe(document.body, { attributes: true, attributeFilter: ['class'] });
        }
        window.__atflowerDarkObserver = obs;
    }
}
"""

_FORCE_DARK_HEAD = """
<script>
(function () {
  function lockDark() {
    if (document.documentElement && !document.documentElement.classList.contains('dark')) {
      document.documentElement.classList.add('dark');
    }
    if (document.body && !document.body.classList.contains('dark')) {
      document.body.classList.add('dark');
    }
  }
  lockDark();
  document.addEventListener('DOMContentLoaded', function () {
    lockDark();
    var obs = new MutationObserver(lockDark);
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
    if (document.body) obs.observe(document.body, { attributes: true, attributeFilter: ['class'] });
  });
})();
</script>
"""

KIOSK_DARK_HEAD = _FORCE_DARK_HEAD

_SVG_PATHS: dict[str, str] = {
    "bolt": "<polygon points='13 2 3 14 12 14 11 22 21 10 12 10 13 2'/>",
    "flower": "<circle cx='12' cy='12' r='3'/><path d='M12 2a3 3 0 0 1 0 6 3 3 0 0 1 0-6Zm0 14a3 3 0 0 1 0 6 3 3 0 0 1 0-6ZM2 12a3 3 0 0 1 6 0 3 3 0 0 1-6 0Zm14 0a3 3 0 0 1 6 0 3 3 0 0 1-6 0Z'/>",
    "check": "<polyline points='20 6 9 17 4 12'/>",
    "x": "<line x1='18' y1='6' x2='6' y2='18'/><line x1='6' y1='6' x2='18' y2='18'/>",
    "warn": "<path d='M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0Z'/><line x1='12' y1='9' x2='12' y2='13'/><line x1='12' y1='17' x2='12.01' y2='17'/>",
    "send": "<line x1='22' y1='2' x2='11' y2='13'/><polygon points='22 2 15 22 11 13 2 9 22 2'/>",
    "globe": "<circle cx='12' cy='12' r='10'/><line x1='2' y1='12' x2='22' y2='12'/><path d='M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z'/>",
    "disk": "<ellipse cx='12' cy='5' rx='9' ry='3'/><path d='M21 12c0 1.66-4 3-9 3s-9-1.34-9-3'/><path d='M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5'/>",
    "temp": "<path d='M14 14.76V3.5a2.5 2.5 0 0 0-5 0v11.26a4.5 4.5 0 1 0 5 0z'/>",
    "cpu": "<rect x='4' y='4' width='16' height='16' rx='2'/><rect x='9' y='9' width='6' height='6'/><line x1='9' y1='1' x2='9' y2='4'/><line x1='15' y1='1' x2='15' y2='4'/><line x1='9' y1='20' x2='9' y2='23'/><line x1='15' y1='20' x2='15' y2='23'/>",
    "box": "<path d='M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z'/><polyline points='3.27 6.96 12 12.01 20.73 6.96'/><line x1='12' y1='22.08' x2='12' y2='12'/>",
    "folder": "<path d='M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z'/>",
    "power": "<path d='M18.36 6.64a9 9 0 1 1-12.73 0'/><line x1='12' y1='2' x2='12' y2='12'/>",
    "refresh": "<polyline points='23 4 23 10 17 10'/><path d='M20.49 15a9 9 0 1 1-2.12-9.36L23 10'/>",
    "logout": "<path d='M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4'/><polyline points='16 17 21 12 16 7'/><line x1='21' y1='12' x2='9' y2='12'/>",
}


def _svg_icon(name: str, color: str = "currentColor", size: int = 13) -> str:
    """Return a crisp self-contained inline SVG icon (100% immune to missing Pi OS emoji fonts)."""
    inner = _SVG_PATHS.get(name, _SVG_PATHS["flower"])
    return (
        f"<svg class='atflower-ico' style='display:inline-block !important;vertical-align:-2px !important;' "
        f"width='{size}' height='{size}' viewBox='0 0 24 24' "
        f"fill='none' stroke='{color}' stroke-width='2.3' stroke-linecap='round' "
        f"stroke-linejoin='round' aria-hidden='true'>{inner}</svg>"
    )


def _status_dot(kind: str) -> str:
    """Return a crisp CSS status indicator dot (`good` / `warn` / `bad` / `muted`)."""
    cls = {
        "good": "atflower-dot-good",
        "warn": "atflower-dot-warn",
        "bad": "atflower-dot-bad",
    }.get(kind, "atflower-dot-muted")
    return f"<span class='atflower-dot {cls}'></span>"

_KIOSK_800X480_STYLE = """
<style>
:root, html, body, .gradio-container, .dark {
    color-scheme: dark !important;
    --body-background-fill: #0b1120 !important;
    --background-fill-primary: #111827 !important;
    --background-fill-secondary: #1e293b !important;
    --block-background-fill: #111827 !important;
    --block-border-color: #334155 !important;
    --block-label-background-fill: #1e293b !important;
    --block-label-text-color: #e2e8f0 !important;
    --block-title-text-color: #e2e8f0 !important;
    --body-text-color: #f8fafc !important;
    --body-text-color-subdued: #cbd5e1 !important;
    --color-accent: #f97316 !important;
    --border-color-primary: #334155 !important;
    --border-color-accent: #60a5fa !important;
    --input-background-fill: #1e293b !important;
    --input-border-color: #475569 !important;
    --input-placeholder-color: #94a3b8 !important;
    --panel-background-fill: #0f172a !important;
    --table-even-background-fill: #111827 !important;
    --table-odd-background-fill: #1e293b !important;
    --button-secondary-background-fill: #1e293b !important;
    --button-secondary-background-fill-hover: #334155 !important;
    --button-secondary-text-color: #f8fafc !important;
    --button-secondary-border-color: #475569 !important;
    --button-primary-background-fill: #ea580c !important;
    --button-primary-background-fill-hover: #f97316 !important;
    --button-primary-text-color: #ffffff !important;
    --button-cancel-background-fill: #b91c1c !important;
    --button-cancel-text-color: #ffffff !important;
    --checkbox-background-color: #1e293b !important;
    --checkbox-border-color: #64748b !important;
    --checkbox-label-text-color: #f1f5f9 !important;
    --slider-color: #f97316 !important;
}
html, body { margin: 0 !important; padding: 0 !important; background: #0b1120 !important; color: #f8fafc !important; overflow-x: hidden !important; }
footer, .built-with { display: none !important; }
.gradio-container, .gradio-container .contain, .gradio-container main {
    --layout-gap: 6px !important;
    --block-padding: 4px !important;
    --panel-padding: 4px !important;
    background: #0b1120 !important;
    color: #f8fafc !important;
    max-width: 800px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding: 3px 6px !important;
    overflow-x: hidden !important;
}
.gradio-container .tabs, .gradio-container .tab-wrapper { gap: 4px !important; margin: 0 !important; padding: 0 !important; }
.gradio-container .tab-nav { margin-bottom: 4px !important; gap: 4px !important; padding: 0 !important; border-bottom-color: #334155 !important; }
.gradio-container .tab-nav button {
    padding: 4px 10px !important;
    font-size: 13px !important;
    font-weight: 700 !important;
    min-height: 30px !important;
    color: #cbd5e1 !important;
    background: transparent !important;
}
.gradio-container .tab-nav button.selected {
    color: #fb923c !important;
    border-bottom-color: #f97316 !important;
}
.gradio-container .tabitem { padding: 2px 0 0 0 !important; border: none !important; background: transparent !important; }
.gradio-container .html-container { padding: 0 !important; }
.gradio-container button.secondary {
    background: #1e293b !important;
    border: 1px solid #475569 !important;
    color: #f8fafc !important;
}
.gradio-container button.primary {
    background: #ea580c !important;
    border: 1px solid #f97316 !important;
    color: #ffffff !important;
}
.gradio-container button.stop {
    background: #b91c1c !important;
    border: 1px solid #ef4444 !important;
    color: #ffffff !important;
}
.atflower-kiosk-row { gap: 8px !important; align-items: stretch !important; }
.atflower-kiosk-col { gap: 5px !important; min-width: 0 !important; }
.atflower-status-strip {
    background: #132038 !important;
    border: 1px solid #3b5278 !important;
    color: #f8fafc !important;
    border-radius: 8px;
    padding: 4px 10px;
    font-size: 12.5px;
    font-weight: 700;
    display: flex;
    justify-content: space-between;
    align-items: center;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.atflower-status-strip * { color: #f8fafc !important; }
.atflower-kpi-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 6px;
}
.atflower-kpi-card {
    border-radius: 9px;
    padding: 5px 6px;
    text-align: center;
    line-height: 1.15;
    border: 2px solid #334155;
}
.atflower-kpi-total { background: #1e3a8a !important; color: #ffffff !important; border-color: #60a5fa !important; }
.atflower-kpi-total * { color: #ffffff !important; }
.atflower-kpi-good  { background: #14532d !important; color: #f0fdf4 !important; border-color: #4ade80 !important; }
.atflower-kpi-good * { color: #f0fdf4 !important; }
.atflower-kpi-bad   { background: #7f1d1d !important; color: #fef2f2 !important; border-color: #f87171 !important; }
.atflower-kpi-bad * { color: #fef2f2 !important; }
.atflower-kpi-label { font-size: 12px; opacity: 0.96; font-weight: 700; white-space: nowrap; }
.atflower-kpi-val   { font-size: 21px; font-weight: 900; margin-top: 1px; }
.atflower-kpi-sub   { font-size: 11.5px; opacity: 0.95; font-weight: 700; }
.atflower-cls-card {
    background: #111c30 !important;
    border: 1px solid #334155 !important;
    border-radius: 9px;
    padding: 6px 9px;
    height: 146px;
    overflow-y: auto;
    overflow-x: hidden;
    color: #f8fafc !important;
}
.atflower-cls-card span, .atflower-cls-card div, .atflower-cls-card b { color: #f8fafc !important; }
.atflower-cls-title {
    font-size: 12px;
    font-weight: 700;
    color: #cbd5e1 !important;
    margin-bottom: 5px;
    display: flex;
    justify-content: space-between;
}
.atflower-cls-title * { color: #cbd5e1 !important; }
.atflower-cls-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 4px 7px;
    margin-bottom: 4px;
    border-radius: 6px;
    background: #1b2a44 !important;
    border: 1px solid #2b3f63 !important;
    font-size: 13.5px;
    gap: 6px;
}
.atflower-cls-name {
    flex: 1 1 auto;
    min-width: 0;
    font-weight: 700;
    color: #ffffff !important;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.atflower-cls-nums {
    flex: 0 0 auto;
    white-space: nowrap;
    font-weight: 800;
    font-size: 13px;
}
.atflower-ico {
    display: inline-block !important;
    vertical-align: -2px !important;
    margin-right: 4px !important;
    flex-shrink: 0;
}
.atflower-dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    margin-right: 5px;
    vertical-align: middle;
    flex-shrink: 0;
}
.atflower-dot-good  { background: #4ade80 !important; box-shadow: 0 0 6px rgba(74, 222, 128, 0.75); }
.atflower-dot-warn  { background: #fbbf24 !important; box-shadow: 0 0 6px rgba(251, 191, 36, 0.75); }
.atflower-dot-bad   { background: #f87171 !important; box-shadow: 0 0 6px rgba(248, 113, 113, 0.75); }
.atflower-dot-muted { background: #94a3b8 !important; }
.atflower-cls-empty, .atflower-cls-empty * {
    color: #cbd5e1 !important;
    font-size: 13px;
    text-align: center;
    padding: 32px 6px;
    line-height: 1.45;
}
.atflower-cls-empty b, .atflower-cls-empty code { padding: 0; color: #f8fafc !important; }
.atflower-good, .atflower-cls-card .atflower-good, .atflower-table-card .atflower-good, #atflower-confirm-card .atflower-good {
    color: #4ade80 !important;
    font-weight: 800 !important;
}
.atflower-bad, .atflower-cls-card .atflower-bad, .atflower-table-card .atflower-bad, #atflower-confirm-card .atflower-bad {
    color: #fca5a5 !important;
    font-weight: 800 !important;
}
.atflower-api-bar {
    background: #132038 !important;
    border: 1px solid #3b5278 !important;
    border-radius: 8px;
    padding: 4px 9px;
    font-size: 12.5px;
    color: #f8fafc !important;
    min-height: 26px;
    display: flex;
    align-items: center;
}
.atflower-api-bar * { color: #f8fafc !important; }
.atflower-api-bar-ok {
    background: #14532d !important;
    border-color: #4ade80 !important;
    color: #dcfce7 !important;
}
.atflower-api-bar-ok * { color: #dcfce7 !important; }
.atflower-api-bar-err {
    background: #7f1d1d !important;
    border-color: #f87171 !important;
    color: #fee2e2 !important;
}
.atflower-api-bar-err * { color: #fee2e2 !important; }
#atflower-kiosk-actions button {
    min-height: 44px !important;
    font-size: 15px !important;
    font-weight: 800 !important;
    border-radius: 9px !important;
}
#atflower-kiosk-left-actions button {
    min-height: 38px !important;
    font-size: 13.5px !important;
    font-weight: 700 !important;
    border-radius: 9px !important;
}
#atflower-confirm-modal {
    position: fixed !important;
    inset: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    background: rgba(2, 6, 23, 0.86) !important;
    z-index: 9999 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    padding: 10px !important;
}
#atflower-confirm-card {
    flex: 0 0 auto !important;
    height: auto !important;
    width: 660px !important;
    max-width: 95vw !important;
    max-height: 452px !important;
    background: #0f172a !important;
    color: #f8fafc !important;
    border: 2px solid #38bdf8 !important;
    border-radius: 14px !important;
    padding: 14px 18px !important;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.75) !important;
    overflow-y: auto !important;
    scrollbar-width: thin;
    scrollbar-color: #475569 #0f172a;
}
.atflower-modal-title {
    font-size: 17px;
    font-weight: 900;
    margin-bottom: 8px;
    color: #38bdf8 !important;
    display: flex;
    align-items: center;
    gap: 6px;
}
.atflower-modal-warn {
    background: #451a03 !important;
    border: 1px solid #f59e0b !important;
    color: #fef08a !important;
    border-radius: 8px;
    padding: 6px 10px;
    margin-bottom: 8px;
    font-size: 13px;
    font-weight: 700;
}
.atflower-modal-warn * { color: #fef08a !important; }
.atflower-modal-err {
    background: #7f1d1d !important;
    border: 1px solid #f87171 !important;
    color: #fecaca !important;
    border-radius: 8px;
    padding: 6px 10px;
    margin-bottom: 8px;
    font-size: 13px;
    font-weight: 700;
}
.atflower-modal-err * { color: #fecaca !important; }
.atflower-modal-meta {
    font-size: 12.5px;
    color: #cbd5e1 !important;
    margin-bottom: 8px;
    line-height: 1.55;
}
.atflower-modal-meta b, .atflower-modal-meta strong { color: #f8fafc !important; font-weight: 700; }
.atflower-modal-meta code {
    background: #1e293b !important;
    color: #93c5fd !important;
    border: 1px solid #334155 !important;
    padding: 1px 6px;
    border-radius: 5px;
    font-size: 12px;
}
.atflower-modal-list {
    max-height: 148px;
    overflow-y: auto;
    overflow-x: hidden;
    padding-right: 2px;
    scrollbar-width: thin;
    scrollbar-color: #475569 #0f172a;
}
.atflower-modal-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 5px 9px;
    background: #1b2a44 !important;
    border: 1px solid #2b3f63 !important;
    border-radius: 6px;
    margin-bottom: 4px;
    font-size: 13.5px;
    gap: 8px;
}
.atflower-modal-name {
    flex: 1 1 auto;
    min-width: 0;
    color: #ffffff !important;
    font-weight: 700;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.atflower-modal-val {
    flex: 0 0 auto;
    white-space: nowrap;
    font-weight: 800;
}
.atflower-cls-card, .atflower-table-card, .atflower-modal-list, #atflower-confirm-card {
    scrollbar-width: thin;
    scrollbar-color: #475569 #0f172a;
}
.atflower-cls-card::-webkit-scrollbar,
.atflower-table-card::-webkit-scrollbar,
.atflower-modal-list::-webkit-scrollbar,
#atflower-confirm-card::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}
.atflower-cls-card::-webkit-scrollbar-track,
.atflower-table-card::-webkit-scrollbar-track,
.atflower-modal-list::-webkit-scrollbar-track,
#atflower-confirm-card::-webkit-scrollbar-track {
    background: #0f172a;
    border-radius: 4px;
}
.atflower-cls-card::-webkit-scrollbar-thumb,
.atflower-table-card::-webkit-scrollbar-thumb,
.atflower-modal-list::-webkit-scrollbar-thumb,
#atflower-confirm-card::-webkit-scrollbar-thumb {
    background: #475569;
    border-radius: 4px;
}
#atflower-confirm-btns button,
#atflower-power-btns button {
    min-height: 48px !important;
    font-size: 15px !important;
    font-weight: 800 !important;
    border-radius: 10px !important;
}
#atflower-power-actions {
    gap: 10px !important;
    margin-top: 6px !important;
    margin-bottom: 6px !important;
}
#atflower-power-actions button {
    min-height: 64px !important;
    font-size: 14.5px !important;
    font-weight: 800 !important;
    border-radius: 11px !important;
    line-height: 1.3 !important;
}
#atflower-power-modal {
    position: fixed !important;
    inset: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    background: rgba(2, 6, 23, 0.86) !important;
    z-index: 10000 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    padding: 10px !important;
}
#atflower-power-card {
    flex: 0 0 auto !important;
    height: auto !important;
    width: 600px !important;
    max-width: 95vw !important;
    background: #0f172a !important;
    color: #f8fafc !important;
    border: 2px solid #f59e0b !important;
    border-radius: 14px !important;
    padding: 16px 20px !important;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.78) !important;
}
.atflower-settings-topbar {
    align-items: center !important;
    gap: 6px !important;
    margin-bottom: 4px !important;
}
.atflower-settings-topbar > .form,
.atflower-settings-topbar input {
    min-height: 32px !important;
    padding-top: 4px !important;
    padding-bottom: 4px !important;
    font-size: 13px !important;
    background: #1e293b !important;
    color: #f8fafc !important;
    border-color: #475569 !important;
}
.atflower-mini-strip {
    background: #132038 !important;
    border: 1px solid #3b5278 !important;
    color: #f8fafc !important;
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 12px;
    font-weight: 600;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.atflower-mini-strip * { color: #f8fafc !important; }
.atflower-mini-strip code { color: #93c5fd !important; background: transparent !important; }
.atflower-subtabs > .tab-nav {
    background: #111c30 !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
    padding: 2px 4px !important;
    margin-bottom: 5px !important;
}
.atflower-subtabs > .tab-nav button {
    font-size: 12.5px !important;
    padding: 3px 10px !important;
    min-height: 26px !important;
    color: #cbd5e1 !important;
}
.atflower-subtabs > .tab-nav button.selected {
    color: #fb923c !important;
}
.atflower-compact-file {
    min-height: 68px !important;
    max-height: 76px !important;
    background: #111c30 !important;
    border-color: #475569 !important;
}
.atflower-compact-file .wrap,
.atflower-compact-file .file-preview-holder,
.atflower-compact-file [data-testid="file"],
.atflower-compact-file button.center {
    min-height: 58px !important;
    max-height: 72px !important;
    padding: 4px 10px !important;
    font-size: 12px !important;
    line-height: 1.2 !important;
    gap: 4px !important;
    color: #e2e8f0 !important;
}
.atflower-compact-file .or {
    display: none !important;
}
.atflower-compact-file svg {
    width: 16px !important;
    height: 16px !important;
}
.atflower-api-form input,
.atflower-api-form textarea {
    padding: 5px 8px !important;
    font-size: 12.5px !important;
    background: #1e293b !important;
    color: #f8fafc !important;
}
.atflower-api-form label > span {
    font-size: 11.5px !important;
    margin-bottom: 2px !important;
    color: #cbd5e1 !important;
}
.atflower-upload-row,
.atflower-delete-row,
.atflower-history-bar {
    align-items: center !important;
    gap: 8px !important;
}
.atflower-table-card {
    background: #111c30 !important;
    border: 1px solid #334155 !important;
    border-radius: 9px;
    padding: 8px 10px;
    overflow-y: auto;
    overflow-x: hidden;
    color: #f8fafc !important;
}
.atflower-table-card td, .atflower-table-card span, .atflower-table-card b, .atflower-table-card div {
    color: #f8fafc !important;
}
.atflower-list-table {
    width: 100%;
    border-collapse: collapse;
    table-layout: fixed;
    font-size: 12.5px;
}
.atflower-list-table th {
    text-align: left;
    color: #cbd5e1 !important;
    font-weight: 700;
    padding: 4px 6px;
    border-bottom: 1px solid #334155;
    white-space: nowrap;
}
.atflower-list-table td {
    padding: 6px 6px;
    border-bottom: 1px solid rgba(51, 65, 85, 0.7);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.atflower-pill-ok {
    display: inline-block;
    background: #14532d !important;
    color: #4ade80 !important;
    border: 1px solid #22c55e !important;
    border-radius: 999px;
    padding: 1px 7px;
    font-size: 11px;
    font-weight: 800;
}
.atflower-pill-err {
    display: inline-block;
    background: #7f1d1d !important;
    color: #fca5a5 !important;
    border: 1px solid #ef4444 !important;
    border-radius: 999px;
    padding: 1px 7px;
    font-size: 11px;
    font-weight: 800;
}
.atflower-pill-tag {
    display: inline-block;
    background: #1e3a8a !important;
    color: #bfdbfe !important;
    border: 1px solid #60a5fa !important;
    border-radius: 6px;
    padding: 1px 6px;
    font-size: 11px;
    font-weight: 700;
    margin-right: 4px;
}
.atflower-bar-track {
    width: 100%;
    height: 8px;
    background: #1e293b !important;
    border-radius: 999px;
    overflow: hidden;
    display: flex;
    margin-top: 4px;
}
.atflower-bar-good { background: #22c55e !important; height: 100%; }
.atflower-bar-bad  { background: #ef4444 !important; height: 100%; }
</style>
"""


def _short_model_badge(model_label: str | None) -> str:
    """Shorten a long discovered model label into a compact badge for the 800x480 status strip."""
    if not model_label:
        return "ยังไม่ได้เลือกโมเดล"
    low = model_label.lower()
    if "hailo" in low or ".hef" in low:
        fmt = "Hailo-10H"
    elif "ncnn" in low:
        fmt = "NCNN"
    elif "onnx" in low:
        fmt = "ONNX"
    elif ".pt" in low or "pytorch" in low:
        fmt = "PyTorch"
    else:
        fmt = "YOLO"
    for key, nice in (("yolov8", "YOLOv8"), ("yolo11", "YOLO11"), ("yolo26", "YOLO26")):
        if key in low:
            return f"{nice} ({fmt})"
    return f"{model_label[:22]} ({fmt})"


def render_kiosk_status_strip(
    model_label: str | None,
    focus: FocusMetrics | None = None,
    latency_ms: float | None = None,
) -> str:
    model_txt = html.escape(_short_model_badge(model_label))
    if focus is not None:
        dot_kind = {"SHARP": "good", "SOFT": "warn", "BLURRY": "bad"}.get(focus.status, "muted")
        th_lbl = {"SHARP": "คมชัด", "SOFT": "นุ่ม", "BLURRY": "เบลอ"}.get(focus.status, focus.status)
        right = f"{_status_dot(dot_kind)}โฟกัส{th_lbl} ({focus.score:.0f})"
        if latency_ms is not None:
            right += f" • {latency_ms:.0f}ms"
    else:
        right = f"{_status_dot('good')}พร้อมถ่ายภาพ/นับดอกไม้"
    return (
        f"<div class='atflower-status-strip'>"
        f"<span>{_svg_icon('bolt', '#fbbf24', 13)}{model_txt}</span>"
        f"<span>{right}</span>"
        f"</div>"
    )


def render_kiosk_kpi_cards(res: InferenceOutput | None) -> str:
    if res is None:
        total, good, bad, gpct, bpct = 0, 0, 0, 0.0, 0.0
    else:
        total, good, bad = res.total_count, res.good_count, res.bad_count
        gpct, bpct = res.good_pct, res.bad_pct
    return (
        "<div class='atflower-kpi-grid'>"
        f"<div class='atflower-kpi-card atflower-kpi-total'>"
        f"<div class='atflower-kpi-label'>{_svg_icon('flower', '#93c5fd', 12)}รวมทั้งหมด</div>"
        f"<div class='atflower-kpi-val'>{total}</div>"
        f"<div class='atflower-kpi-sub'>ดอก</div></div>"
        f"<div class='atflower-kpi-card atflower-kpi-good'>"
        f"<div class='atflower-kpi-label'>{_svg_icon('check', '#4ade80', 12)}ดอกดี</div>"
        f"<div class='atflower-kpi-val'>{good}</div>"
        f"<div class='atflower-kpi-sub'>{gpct:.1f}%</div></div>"
        f"<div class='atflower-kpi-card atflower-kpi-bad'>"
        f"<div class='atflower-kpi-label'>{_svg_icon('x', '#fca5a5', 12)}ดอกเสีย</div>"
        f"<div class='atflower-kpi-val'>{bad}</div>"
        f"<div class='atflower-kpi-sub'>{bpct:.1f}%</div></div>"
        "</div>"
    )


def render_kiosk_class_list_html(res: InferenceOutput | None, registry: Any) -> str:
    """Render 100%-width color-coded class count rows (zero horizontal scroll, excludes 0: background)."""
    if res is None:
        return (
            "<div class='atflower-cls-card'>"
            "<div class='atflower-cls-title'><span>รายการคลาสที่พบ (ID 1..10)</span><span>จำนวน / %</span></div>"
            "<div class='atflower-cls-empty'>1. ถ่ายหรืออัปโหลดภาพดอกไม้ฝั่งซ้าย<br/>2. แตะปุ่ม <b>1. นับดอกไม้</b> เพื่อตรวจนับ</div>"
            "</div>"
        )

    rows_html: list[str] = []
    for cid in registry.active_class_ids:
        cname = registry.id_to_name(cid)
        cnt = int(res.per_class_counts.get(cname, 0))
        if cnt <= 0:
            continue
        pct = float(res.per_class_percentages.get(cname, 0.0))
        is_good = registry.is_good_class(cid)
        dot = _status_dot("good" if is_good else "bad")
        cls_color = "atflower-good" if is_good else "atflower-bad"
        rows_html.append(
            f"<div class='atflower-cls-row'>"
            f"<span class='atflower-cls-name'>{dot}{html.escape(cname)}</span>"
            f"<span class='atflower-cls-nums {cls_color}'>{cnt} ดอก ({pct:.1f}%)</span>"
            f"</div>"
        )

    if not rows_html:
        body = "<div class='atflower-cls-empty'>ไม่พบดอกไม้ในภาพนี้ (0 ดอก) — ลองปรับแสงหรือโฟกัสแล้วนับใหม่</div>"
    else:
        body = "".join(rows_html)

    return (
        "<div class='atflower-cls-card'>"
        f"<div class='atflower-cls-title'><span>รายการคลาสที่พบ ({len(rows_html)} คลาส)</span>"
        f"<span>Avg Conf {res.avg_confidence:.2f}</span></div>"
        f"{body}</div>"
    )


def render_kiosk_confirm_modal_html(
    payload: dict[str, Any],
    settings: ApiSettings,
    already_sent: bool = False,
) -> str:
    """Build centered confirmation popup body shown before dispatching counts to the purchasing API."""
    summary = payload.get("summary") or {}
    total = int(summary.get("total_count", 0))
    good = int(summary.get("good_count", 0))
    bad = int(summary.get("bad_count", 0))
    gpct = float(summary.get("good_pct", 0.0))
    bpct = float(summary.get("bad_pct", 0.0))

    warn_html = ""
    if already_sent:
        warn_html = (
            f"<div class='atflower-modal-warn'>{_svg_icon('warn', '#fef08a', 14)}"
            "ถาดนี้เคยกดส่งไปที่ API สำเร็จแล้ว! ยืนยันว่าต้องการส่งซ้ำหรือไม่?</div>"
        )
    if not settings.api_url.strip():
        warn_html += (
            f"<div class='atflower-modal-err'>{_svg_icon('x', '#fecaca', 14)}"
            "ยังไม่ได้ตั้งค่า API URL — กรุณาไปตั้งค่าในแท็บ โมเดล & ตั้งค่า ก่อนส่ง</div>"
        )

    cls_items = [c for c in (payload.get("classes") or []) if int(c.get("count", 0)) > 0]
    cls_lines = "".join(
        f"<div class='atflower-modal-row'>"
        f"<span class='atflower-modal-name'>{_status_dot('good' if c.get('quality') == 'good' else 'bad')}"
        f"{html.escape(str(c.get('class_name')))}</span>"
        f"<b class='atflower-modal-val {'atflower-good' if c.get('quality') == 'good' else 'atflower-bad'}'>"
        f"{int(c.get('count', 0))} ดอก ({float(c.get('percentage', 0.0)):.1f}%)</b></div>"
        for c in cls_items
    ) or "<div class='atflower-cls-empty' style='padding:12px;'>ไม่พบคลาสดอกไม้ (0 ดอก)</div>"

    url_disp = html.escape(settings.api_url.strip() or "(ยังไม่ได้ตั้งค่า API URL)")
    dev_disp = html.escape(settings.device_id)
    mdl_disp = html.escape(_short_model_badge(str(payload.get("model_label", ""))))
    return (
        "<div>"
        f"<div class='atflower-modal-title'>{_svg_icon('send', '#38bdf8', 16)}"
        "ยืนยันการส่งข้อมูลรับซื้อไปที่ API</div>"
        f"{warn_html}"
        "<div class='atflower-modal-meta'>"
        f"<b>ปลายทาง ({html.escape(settings.http_method)}):</b> <code>{url_disp}</code><br/>"
        f"<b>เครื่อง:</b> {dev_disp} &nbsp;|&nbsp; <b>โมเดล:</b> {mdl_disp}</div>"
        "<div class='atflower-kpi-grid' style='margin-bottom:8px;'>"
        f"<div class='atflower-kpi-card atflower-kpi-total'><div class='atflower-kpi-label'>{_svg_icon('flower', '#93c5fd', 12)}รวม</div>"
        f"<div class='atflower-kpi-val'>{total}</div></div>"
        f"<div class='atflower-kpi-card atflower-kpi-good'><div class='atflower-kpi-label'>{_svg_icon('check', '#4ade80', 12)}ดี</div>"
        f"<div class='atflower-kpi-val'>{good} <span style='font-size:13px;'>({gpct:.1f}%)</span></div></div>"
        f"<div class='atflower-kpi-card atflower-kpi-bad'><div class='atflower-kpi-label'>{_svg_icon('x', '#fca5a5', 12)}เสีย</div>"
        f"<div class='atflower-kpi-val'>{bad} <span style='font-size:13px;'>({bpct:.1f}%)</span></div></div>"
        "</div>"
        f"<div class='atflower-modal-list'>{cls_lines}</div>"
        "</div>"
    )


def render_lan_telemetry_html(
    models_root: Path | None,
    server_port: int = 7860,
    model_count: int = 0,
) -> str:
    """Render LAN Management URL & Raspberry Pi 5 hardware health card for Settings."""
    info = get_device_lan_telemetry(models_root=models_root, port=server_port)
    lan_url = html.escape(str(info["lan_url"]))
    mdns_url = html.escape(str(info["mdns_url"]))
    free_gb = float(info["disk_free_gb"])
    total_gb = float(info["disk_total_gb"])
    disk_color = "#f87171" if free_gb < 1.0 else ("#fbbf24" if free_gb < 2.0 else "#4ade80")
    temp_c = info["cpu_temp_c"]
    temp_str = f"{temp_c:.1f} °C" if temp_c is not None else "N/A"
    throttle_str = html.escape(str(info["throttle"]))
    hailo_str = (
        f"{_status_dot('good')}Hailo-10H NPU (/dev/hailo0)"
        if info["has_hailo"]
        else f"{_svg_icon('cpu', '#93c5fd', 12)}CPU / NCNN Mode"
    )
    models_dir_str = html.escape(str(info["models_root"]))
    return (
        "<div class='atflower-table-card' style='padding:10px 14px;font-size:13px;line-height:1.6;'>"
        f"<div class='atflower-modal-title' style='font-size:14.5px;margin-bottom:4px;'>"
        f"{_svg_icon('globe', '#38bdf8', 15)}จัดการเครื่องผ่านวงแลน (LAN Management Console)</div>"
        f"<div class='atflower-modal-meta' style='margin-bottom:4px;'>"
        f"<b>เปิดจากคอม/มือถือในวงแลน:</b> <code>{lan_url}</code> "
        f"&nbsp;หรือ&nbsp; <code>{mdns_url}</code><br/>"
        f"<b>{_svg_icon('disk', '#93c5fd', 12)}พื้นที่ MicroSD:</b> "
        f"<span style='color:{disk_color} !important;font-weight:800;'>{free_gb:.1f} GB ว่าง</span> / {total_gb:.1f} GB"
        f" &nbsp;|&nbsp; <b>{_svg_icon('temp', '#fbbf24', 12)}CPU:</b> {temp_str}"
        f" &nbsp;|&nbsp; <b>{_svg_icon('bolt', '#fbbf24', 12)}PSU:</b> <code>{throttle_str}</code><br/>"
        f"<b>AI Runtime:</b> {hailo_str} &nbsp;|&nbsp; "
        f"<b>{_svg_icon('box', '#93c5fd', 12)}โมเดลพร้อมรัน:</b> {model_count} โมเดล<br/>"
        f"<span style='font-size:11.5px;color:#94a3b8 !important;'>"
        f"{_svg_icon('folder', '#94a3b8', 12)}โฟลเดอร์เก็บแพ็กเกจโมเดล: <code>{models_dir_str}</code></span>"
        "</div></div>"
    )


def render_lan_mini_strip_html(
    models_root: Path | None,
    server_port: int = 7860,
    model_count: int = 0,
) -> str:
    """Compact 1-line LAN URL + MicroSD + CPU temp badge for the Settings top bar."""
    info = get_device_lan_telemetry(models_root=models_root, port=server_port)
    lan_ip = html.escape(str(info["lan_ip"]))
    free_gb = float(info["disk_free_gb"])
    disk_color = "#f87171" if free_gb < 1.0 else ("#fbbf24" if free_gb < 2.0 else "#4ade80")
    temp_c = info["cpu_temp_c"]
    temp_part = f" • {_svg_icon('temp', '#fbbf24', 12)}{temp_c:.0f}°C" if temp_c is not None else ""
    npu_part = (
        f" • {_status_dot('good')}Hailo-10H"
        if info["has_hailo"]
        else f" • {_svg_icon('cpu', '#93c5fd', 12)}NCNN"
    )
    return (
        "<div class='atflower-mini-strip'>"
        f"{_svg_icon('globe', '#38bdf8', 12)}<code>{lan_ip}:{server_port}</code>"
        f" • {_svg_icon('disk', '#94a3b8', 12)}<span style='color:{disk_color} !important;font-weight:800;'>{free_gb:.1f}GB</span>"
        f"{temp_part}{npu_part} • {_svg_icon('box', '#cbd5e1', 12)}{model_count} โมเดล"
        "</div>"
    )


def render_installed_bundles_html(models_root: Path | None) -> str:
    """Render 100%-width installed model bundle cards (zero horizontal scroll on 800x480)."""
    bundles = list_installed_bundles(models_root)
    if not bundles:
        return (
            "<div class='atflower-table-card' style='min-height:84px;'>"
            "<div class='atflower-cls-empty' style='padding:18px 8px;'>"
            "ยังไม่มีแพ็กเกจโมเดลในโฟลเดอร์นี้ — อัปโหลดไฟล์ <code>atflower_rpi5_deploy_*.zip</code> ด้านบนได้เลย"
            "</div></div>"
        )

    rows_html: list[str] = []
    for b in bundles:
        badges: list[str] = []
        if b.hef_count:
            badges.append(f"<span class='atflower-pill-ok'>HEF ×{b.hef_count}</span>")
        if b.ncnn_count:
            badges.append(f"<span class='atflower-pill-tag'>NCNN ×{b.ncnn_count}</span>")
        if b.onnx_count:
            badges.append(f"<span class='atflower-pill-tag'>ONNX ×{b.onnx_count}</span>")
        if b.pt_count:
            badges.append(f"<span class='atflower-pill-tag'>PT ×{b.pt_count}</span>")
        rows_html.append(
            "<tr>"
            f"<td style='width:34%;font-weight:800;'>{_svg_icon('box', '#93c5fd', 12)}{html.escape(b.bundle_name)}</td>"
            f"<td style='width:20%;'>{b.size_mb:.1f} MB</td>"
            f"<td style='width:46%;'>{''.join(badges) or '-'}</td>"
            "</tr>"
        )
    return (
        "<div class='atflower-table-card' style='max-height:130px;'>"
        "<table class='atflower-list-table'>"
        "<thead><tr>"
        "<th style='width:34%;'>แพ็กเกจ (Bundle)</th>"
        "<th style='width:20%;'>ขนาด</th>"
        "<th style='width:46%;'>โมเดลภายใน</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )


def render_species_breakdown_html(payload: dict[str, Any] | None) -> str:
    """Render 100%-width visual Good/Bad species breakdown cards (replaces ugly empty 1|2|3 table)."""
    species_list = (payload or {}).get("species_summary") or []
    species_list = [s for s in species_list if int(s.get("total_count", 0)) > 0]
    if not species_list:
        return (
            "<div class='atflower-table-card' style='min-height:280px;'>"
            "<div class='atflower-cls-empty' style='padding:92px 12px;'>"
            "ยังไม่มีผลตรวจนับในรอบนี้<br/>"
            "กลับไปที่แท็บ <b>ตรวจนับดอกไม้</b> เพื่อถ่าย/อัปโหลดภาพแล้วกด <b>1. นับดอกไม้</b>"
            "</div></div>"
        )

    cards: list[str] = []
    for sp in species_list:
        name = html.escape(str(sp.get("species", "")).replace("_", " ").title())
        good = int(sp.get("good_count", 0))
        bad = int(sp.get("bad_count", 0))
        total = int(sp.get("total_count", 0))
        gpct = float(sp.get("good_pct", 0.0))
        bpct = float(sp.get("bad_pct", 0.0))
        cards.append(
            "<div class='atflower-modal-row' style='display:block;padding:8px 11px;margin-bottom:7px;'>"
            "<div style='display:flex;justify-content:space-between;align-items:center;font-size:13.5px;'>"
            f"<span style='font-weight:800;'>{_svg_icon('flower', '#93c5fd', 13)}{name}</span>"
            f"<span><span class='atflower-good'>ดี {good} ({gpct:.1f}%)</span>"
            f" &nbsp;|&nbsp; <span class='atflower-bad'>เสีย {bad} ({bpct:.1f}%)</span>"
            f" &nbsp;|&nbsp; <b>รวม {total} ดอก</b></span>"
            "</div>"
            "<div class='atflower-bar-track'>"
            f"<div class='atflower-bar-good' style='width:{gpct:.1f}%;'></div>"
            f"<div class='atflower-bar-bad' style='width:{bpct:.1f}%;'></div>"
            "</div></div>"
        )
    return (
        "<div class='atflower-table-card' style='max-height:336px;'>"
        f"{''.join(cards)}</div>"
    )


def render_dispatch_history_html(rows: list[dict[str, Any]]) -> str:
    """Render 100%-width recent API dispatch history table (zero horizontal scroll on 800x480)."""
    if not rows:
        return (
            "<div class='atflower-table-card' style='min-height:240px;'>"
            "<div class='atflower-cls-empty' style='padding:78px 12px;'>"
            "ยังไม่มีประวัติการส่ง API<br/>"
            "เมื่อกดส่งผลนับจากแท็บ <b>ตรวจนับดอกไม้</b> ประวัติล่าสุด 25 รายการจะแสดงที่นี่อัตโนมัติ"
            "</div></div>"
        )

    body_rows: list[str] = []
    for r in rows:
        ts_raw = str(r.get("timestamp", ""))
        ts_short = ts_raw[5:19].replace("T", " ") if len(ts_raw) >= 19 else ts_raw
        status_raw = str(r.get("status", ""))
        is_ok = status_raw.upper().startswith("SENT")
        pill_cls = "atflower-pill-ok" if is_ok else "atflower-pill-err"
        pill_ico = _svg_icon("check", "#4ade80", 11) if is_ok else _svg_icon("x", "#fca5a5", 11)
        tot = html.escape(str(r.get("total_count", "0")))
        good = html.escape(str(r.get("good_count", "0")))
        bad = html.escape(str(r.get("bad_count", "0")))
        mkey = html.escape(str(r.get("model_key", "-")))
        body_rows.append(
            "<tr>"
            f"<td style='width:22%;'>{html.escape(ts_short)}</td>"
            f"<td style='width:28%;'><span class='{pill_cls}'>{pill_ico}{html.escape(status_raw[:22])}</span></td>"
            f"<td style='width:34%;'>รวม <b>{tot}</b> • <span class='atflower-good'>ดี {good}</span> / <span class='atflower-bad'>เสีย {bad}</span></td>"
            f"<td style='width:16%;font-weight:700;'>{mkey}</td>"
            "</tr>"
        )
    return (
        "<div class='atflower-table-card' style='max-height:290px;'>"
        "<table class='atflower-list-table'>"
        "<thead><tr>"
        "<th style='width:22%;'>เวลา (UTC)</th>"
        "<th style='width:28%;'>สถานะ API</th>"
        "<th style='width:34%;'>สรุปยอดนับ</th>"
        "<th style='width:16%;'>โมเดล</th>"
        "</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )


def render_kiosk_power_panel_html(
    models_root: Path | None,
    server_port: int = 7860,
    is_rpi: bool | None = None,
) -> str:
    """Render Raspberry Pi 5 system & safe power status card for Main Tab 4."""
    info = get_device_lan_telemetry(models_root=models_root, port=server_port)
    rpi_flag = is_raspberry_pi_edge() if is_rpi is None else bool(is_rpi)
    mode_badge = (
        f"<span class='atflower-pill-ok'>{_status_dot('good')}Raspberry Pi 5 Edge</span>"
        if rpi_flag
        else "<span class='atflower-pill-tag'>PC / Colab (โหมดป้องกันปิดเครื่อง)</span>"
    )
    lan_url = html.escape(str(info["lan_url"]))
    free_gb = float(info["disk_free_gb"])
    total_gb = float(info["disk_total_gb"])
    disk_color = "#f87171" if free_gb < 1.0 else ("#fbbf24" if free_gb < 2.0 else "#4ade80")
    temp_c = info["cpu_temp_c"]
    temp_str = f"{temp_c:.1f} °C" if temp_c is not None else "N/A"
    throttle_str = html.escape(str(info["throttle"]))
    return (
        "<div class='atflower-table-card' style='padding:12px 14px;line-height:1.65;'>"
        f"<div class='atflower-modal-title' style='font-size:15px;margin-bottom:6px;'>"
        f"{_svg_icon('power', '#38bdf8', 16)}ควบคุมหน้าจอสัมผัส 7 นิ้ว & ปิดเครื่องอย่างปลอดภัย &nbsp;{mode_badge}</div>"
        "<div class='atflower-modal-meta' style='margin-bottom:6px;'>"
        f"<b>{_svg_icon('globe', '#38bdf8', 12)}LAN URL:</b> <code>{lan_url}</code> &nbsp;|&nbsp; "
        f"<b>{_svg_icon('disk', '#93c5fd', 12)}MicroSD ว่าง:</b> "
        f"<span style='color:{disk_color} !important;font-weight:800;'>{free_gb:.1f} GB</span> / {total_gb:.1f} GB &nbsp;|&nbsp; "
        f"<b>{_svg_icon('temp', '#fbbf24', 12)}CPU:</b> {temp_str} &nbsp;|&nbsp; "
        f"<b>PSU:</b> <code>{throttle_str}</code>"
        "</div>"
        "<div style='font-size:12px;color:#cbd5e1 !important;background:#1b2a44 !important;"
        "border:1px solid #2b3f63 !important;border-radius:7px;padding:7px 10px;'>"
        f"{_svg_icon('warn', '#fbbf24', 12)}<b>วิธีใช้งานอย่างปลอดภัย:</b> "
        "หากต้องการสลับไปหน้า Desktop / Wi-Fi / Terminal ให้กด <b>ออกจากหน้าจอเต็ม</b> "
        "(แตะไอคอน <b>ATFlower Kiosk</b> บนหน้า Desktop เพื่อกลับมาได้ตลอด) "
        "และก่อนถอดปลั๊กไฟ USB-C ควรสั่ง <b>ปิดเครื่องปลอดภัย</b> รอจนไฟเขียวบนบอร์ด Pi 5 ดับสนิทเสมอ"
        "</div></div>"
    )


def render_kiosk_power_modal_html(action: str, is_rpi: bool | None = None) -> str:
    """Build centered touchscreen confirmation popup body for Exit Kiosk / Reboot / Shutdown."""
    rpi_flag = is_raspberry_pi_edge() if is_rpi is None else bool(is_rpi)
    non_rpi_note = ""
    if not rpi_flag and action in ("reboot", "shutdown"):
        non_rpi_note = (
            f"<div class='atflower-modal-warn'>{_svg_icon('warn', '#fef08a', 14)}"
            "ตรวจไม่พบบอร์ด Raspberry Pi (กำลังรันบน PC / Colab) — หากกดยืนยัน ระบบจะจำลองการป้องกันและไม่ปิดเครื่องนี้</div>"
        )

    if action == "exit_kiosk":
        return (
            "<div>"
            f"<div class='atflower-modal-title' style='color:#38bdf8 !important;'>"
            f"{_svg_icon('logout', '#38bdf8', 18)}ยืนยันการออกจากหน้าจอเต็ม (ไปหน้า Desktop)?</div>"
            "<div class='atflower-modal-meta' style='font-size:13.5px;margin-bottom:10px;'>"
            "ระบบจะปิดเฉพาะหน้าต่างเต็มจอ ATFlower เพื่อให้คุณใช้งาน <b>Desktop / Wi-Fi / Terminal</b> ของ Raspberry Pi 5 ได้<br/>"
            "• บริการ AI และหน้าจัดการผ่านวงแลนยังทำงานต่อเบื้องหลังตามปกติ<br/>"
            "• แตะไอคอน <b>ATFlower Kiosk</b> บนหน้า Desktop เพื่อเปิดเต็มจอกลับมาได้ทุกเมื่อ"
            "</div></div>"
        )

    if action == "reboot":
        return (
            "<div>"
            f"<div class='atflower-modal-title' style='color:#fbbf24 !important;'>"
            f"{_svg_icon('refresh', '#fbbf24', 18)}ยืนยันการรีสตาร์ตเครื่อง Raspberry Pi 5?</div>"
            f"{non_rpi_note}"
            "<div class='atflower-modal-meta' style='font-size:13.5px;margin-bottom:10px;'>"
            "ระบบจะรีบูตเครื่อง Raspberry Pi 5 อย่างปลอดภัย และเปิดเข้าหน้า <b>ATFlower 7-inch Kiosk</b> อัตโนมัติภายใน ~30 วินาที<br/>"
            "• กรุณาอย่าถอดปลั๊กไฟ USB-C ระหว่างเครื่องกำลังรีสตาร์ต"
            "</div></div>"
        )

    return (
        "<div>"
        f"<div class='atflower-modal-title' style='color:#f87171 !important;'>"
        f"{_svg_icon('power', '#f87171', 18)}ยืนยันการปิดเครื่อง Raspberry Pi 5 อย่างปลอดภัย?</div>"
        f"{non_rpi_note}"
        f"<div class='atflower-modal-err'>{_svg_icon('warn', '#fecaca', 14)}"
        "หลังกดยืนยัน กรุณารอประมาณ 10–15 วินาที จนไฟ LED สีเขียวบนบอร์ด Pi 5 ดับสนิทก่อนถอดปลั๊ก USB-C เพื่อป้องกัน MicroSD Card เสียหาย</div>"
        "<div class='atflower-modal-meta' style='font-size:13px;margin-bottom:8px;'>"
        "เมื่อต้องการเปิดใช้งานครั้งถัดไป สามารถเสียบปลั๊กไฟ USB-C เครื่องจะบูตเข้าหน้า ATFlower อัตโนมัติ"
        "</div></div>"
    )


_FULL_INSPECTOR_STYLE = """
<style>
.atflower-kpi { background: #111c30 !important; color: #f8fafc !important; border: 1px solid #334155 !important; border-radius: 10px; padding: 12px 16px; font-size: 15px; line-height: 1.5; }
.atflower-kpi * { color: #f8fafc !important; }
.atflower-kpi .big { font-size: 22px; font-weight: 800; }
.atflower-good, .atflower-kpi .atflower-good, .atflower-table-card .atflower-good { color: #4ade80 !important; font-weight: 800 !important; }
.atflower-bad, .atflower-kpi .atflower-bad, .atflower-table-card .atflower-bad { color: #fca5a5 !important; font-weight: 800 !important; }
.atflower-settings-topbar { align-items: center !important; gap: 8px !important; margin-bottom: 6px !important; }
.atflower-mini-strip {
    background: #132038 !important; border: 1px solid #3b5278 !important; color: #f8fafc !important; border-radius: 8px;
    padding: 8px 12px; font-size: 13px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.atflower-mini-strip * { color: #f8fafc !important; }
.atflower-mini-strip code { color: #93c5fd !important; background: transparent !important; }
.atflower-compact-file .wrap,
.atflower-compact-file .file-preview-holder,
.atflower-compact-file [data-testid="file"] {
    min-height: 56px !important; max-height: 80px !important; padding: 6px 10px !important;
}
.atflower-upload-row, .atflower-delete-row { align-items: center !important; gap: 10px !important; }
.atflower-table-card {
    background: #111c30 !important; border: 1px solid #334155 !important; border-radius: 9px;
    padding: 8px 12px; overflow-y: auto; overflow-x: hidden; color: #f8fafc !important;
}
.atflower-table-card td, .atflower-table-card span, .atflower-table-card b, .atflower-table-card div { color: #f8fafc !important; }
.atflower-list-table { width: 100%; border-collapse: collapse; table-layout: fixed; font-size: 13px; }
.atflower-list-table th { text-align: left; color: #cbd5e1 !important; font-weight: 700; padding: 5px 6px; border-bottom: 1px solid #334155; }
.atflower-list-table td { padding: 7px 6px; border-bottom: 1px solid rgba(51, 65, 85, 0.7); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.atflower-pill-ok { display: inline-block; background: #14532d !important; color: #4ade80 !important; border: 1px solid #22c55e !important; border-radius: 999px; padding: 1px 8px; font-size: 11.5px; font-weight: 800; }
.atflower-pill-err { display: inline-block; background: #7f1d1d !important; color: #fca5a5 !important; border: 1px solid #ef4444 !important; border-radius: 999px; padding: 1px 8px; font-size: 11.5px; font-weight: 800; }
.atflower-pill-tag { display: inline-block; background: #1e3a8a !important; color: #bfdbfe !important; border: 1px solid #60a5fa !important; border-radius: 6px; padding: 1px 7px; font-size: 11.5px; font-weight: 700; margin-right: 4px; }
.atflower-ico { display: inline-block !important; vertical-align: -2px !important; margin-right: 4px !important; flex-shrink: 0; }
.atflower-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; vertical-align: middle; flex-shrink: 0; }
.atflower-dot-good { background: #4ade80 !important; box-shadow: 0 0 6px rgba(74, 222, 128, 0.75); }
.atflower-dot-warn { background: #fbbf24 !important; box-shadow: 0 0 6px rgba(251, 191, 36, 0.75); }
.atflower-dot-bad  { background: #f87171 !important; box-shadow: 0 0 6px rgba(248, 113, 113, 0.75); }
.atflower-dot-muted { background: #94a3b8 !important; }
.atflower-modal-title { font-weight: 800; color: #38bdf8 !important; display: flex; align-items: center; gap: 6px; }
.atflower-modal-meta { color: #cbd5e1 !important; line-height: 1.55; }
.atflower-modal-meta b, .atflower-modal-meta strong { color: #f8fafc !important; }
.atflower-modal-meta code { background: #1e293b !important; color: #93c5fd !important; border: 1px solid #334155 !important; padding: 1px 6px; border-radius: 5px; }
</style>
"""


def build_gradio_app(
    engine: ATFlowerInferenceEngine,
    ui_mode: Literal["full_inspector", "kiosk_7inch"] = "full_inspector",
    api_settings_path: Path | None = None,
    dispatch_log_dir: Path | None = None,
    default_api_url: str = "",
    default_api_auth_value: str = "",
    default_device_id: str = "rpi5-aihat2-station01",
    focus_threshold: float = 120.0,
    server_port: int = 7860,
) -> gr.Blocks:
    """Construct the ATFlower Gradio Blocks app in `full_inspector` or `kiosk_7inch` (800x480) mode."""
    model_choices = engine.list_model_labels(include_non_runnable=False)
    default_model = model_choices[0] if model_choices else None
    active_class_ids = engine.registry.active_class_ids
    active_class_names = [engine.registry.id_to_name(cid) for cid in active_class_ids]
    filter_modes = ["All 10 Flower Classes", "Good Only (*_good)", "Bad Only (*_bad)", "Custom Selection"]

    resolved_settings_path = (
        api_settings_path
        if api_settings_path is not None
        else (Path.home() / ".atflower" / "api_settings.json")
    )
    resolved_log_dir = (
        dispatch_log_dir
        if dispatch_log_dir is not None
        else Path(tempfile.mkdtemp(prefix="atflower_dispatch_"))
    )
    dispatch_csv_path = resolved_log_dir / "dispatch_log.csv"
    models_root_dir = (
        engine.exports_dir
        if engine.exports_dir is not None
        else (Path.home() / "atflower_device" / "models")
    )

    initial_api_settings = load_api_settings(
        settings_path=resolved_settings_path,
        fallback_url=default_api_url,
        fallback_auth_value=default_api_auth_value,
        fallback_device_id=default_device_id,
    )

    def _per_class_df(res: InferenceOutput, only_detected: bool = False) -> pd.DataFrame:
        rows = []
        for cid in active_class_ids:
            cname = engine.registry.id_to_name(cid)
            cnt = int(res.per_class_counts.get(cname, 0))
            if only_detected and cnt == 0:
                continue
            pct = float(res.per_class_percentages.get(cname, 0.0))
            status = "Good" if engine.registry.is_good_class(cid) else "Bad"
            rows.append(
                {
                    "ID": cid,
                    "Class Name": cname,
                    "Quality": status,
                    "Count": cnt,
                    "Share (%)": pct,
                }
            )
        return pd.DataFrame(rows)

    def _species_df(payload: dict[str, Any] | None) -> pd.DataFrame:
        if not payload or not payload.get("species_summary"):
            return pd.DataFrame(columns=["Species", "Good", "Bad", "Total", "Good (%)", "Bad (%)"])
        rows = [
            {
                "Species": s["species"],
                "Good": s["good_count"],
                "Bad": s["bad_count"],
                "Total": s["total_count"],
                "Good (%)": s["good_pct"],
                "Bad (%)": s["bad_pct"],
            }
            for s in payload["species_summary"]
        ]
        return pd.DataFrame(rows)

    def _format_kpi_html(res: InferenceOutput, tag: str, focus: FocusMetrics | None) -> str:
        focus_badge = ""
        if focus is not None:
            dot_kind = {"SHARP": "good", "SOFT": "warn", "BLURRY": "bad"}.get(focus.status, "muted")
            focus_badge = f"<br/>{_status_dot(dot_kind)}<b>Focus (ZW LRCP FHD):</b> {focus.status} ({focus.score:.0f}) — {focus.advice}"
        return (
            f"<div class='atflower-kpi'>"
            f"<div class='big'>Total: {res.total_count} ดอก &nbsp;|&nbsp; "
            f"<span class='atflower-good'>Good: {res.good_count} ({res.good_pct:.1f}%)</span> &nbsp;|&nbsp; "
            f"<span class='atflower-bad'>Bad: {res.bad_count} ({res.bad_pct:.1f}%)</span></div>"
            f"<div>Model: <b>{tag}</b> &nbsp;|&nbsp; Avg Conf: {res.avg_confidence:.3f} &nbsp;|&nbsp; Latency: {res.latency_ms:.1f} ms"
            f"{focus_badge}</div></div>"
        )

    def _apply_calibrated(model_label: str | None, hailo_sim: bool) -> float:
        return engine.get_calibrated_conf(model_label or "", simulate_hailo_int8=hailo_sim)

    def _model_key_from_label(model_label: str | None, fallback_tag: str) -> str:
        if model_label and model_label in engine.discovered_models:
            return engine.discovered_models[model_label].model_key
        return fallback_tag

    # ---- Shared Admin PIN, LAN Bundle Manager & Settings Handlers ----
    def _verify_admin_pin(
        entered_pin: str | None,
        settings_dict: dict[str, Any] | None,
    ) -> tuple[bool, str]:
        cfg = ApiSettings.model_validate(settings_dict or initial_api_settings.model_dump())
        expected = (cfg.admin_pin or "").strip()
        if not expected:
            return True, ""
        if (entered_pin or "").strip() == expected:
            return True, ""
        return (
            False,
            "[ล็อก PIN] **รหัส Admin PIN ไม่ถูกต้อง!** (ค่าเริ่มต้นคือ `0000` — กรุณากรอก Admin PIN ด้านบนก่อนดำเนินการ)",
        )

    def _runtime_line_html(badge_text: str, count: int) -> str:
        return (
            f"<div style='font-size:12px;color:#cbd5e1;padding:1px 2px;'>"
            f"<b>Runtime:</b> {html.escape(badge_text)} | พบ <b>{count}</b> โมเดลพร้อมรัน</div>"
        )

    def _bundles_html_and_choices() -> tuple[str, list[str]]:
        bundles = list_installed_bundles(models_root_dir)
        return render_installed_bundles_html(models_root_dir), [b.bundle_name for b in bundles]

    def _recent_dispatch_html_and_dl() -> tuple[str, Any]:
        rows = load_recent_dispatch_rows(dispatch_csv_path, limit=25)
        dl_val = str(dispatch_csv_path) if dispatch_csv_path.is_file() else None
        return render_dispatch_history_html(rows), gr.update(value=dl_val, interactive=bool(dl_val))

    def _refresh_lan_telemetry_handler() -> tuple[str, str, str, Any]:
        choices = engine.list_model_labels(include_non_runnable=False)
        b_html, bnames = _bundles_html_and_choices()
        mini_html = render_lan_mini_strip_html(models_root_dir, server_port, len(choices))
        tel_html = render_lan_telemetry_html(models_root_dir, server_port, len(choices))
        return mini_html, tel_html, b_html, gr.update(choices=bnames, value=bnames[0] if bnames else None)

    def _install_zip_bundle_handler(
        zip_filepath: str | None,
        entered_pin: str,
        current_model: str | None,
        settings_dict: dict[str, Any] | None,
    ) -> tuple[Any, float, str, str, str, Any, str, str, str]:
        choices = engine.list_model_labels(include_non_runnable=False)
        sel = current_model if current_model in choices else (choices[0] if choices else None)
        cur_conf = engine.get_calibrated_conf(sel, False) if sel else 0.25
        badge = engine.get_hardware_status_badge()
        b_html, bnames = _bundles_html_and_choices()
        mini_html = render_lan_mini_strip_html(models_root_dir, server_port, len(choices))
        tel_html = render_lan_telemetry_html(models_root_dir, server_port, len(choices))

        ok, pin_err = _verify_admin_pin(entered_pin, settings_dict)
        if not ok:
            return (
                gr.update(choices=choices, value=sel),
                cur_conf,
                _runtime_line_html(badge, len(choices)),
                render_kiosk_status_strip(sel),
                b_html,
                gr.update(choices=bnames, value=bnames[0] if bnames else None),
                mini_html,
                tel_html,
                pin_err,
            )

        if not zip_filepath:
            return (
                gr.update(choices=choices, value=sel),
                cur_conf,
                _runtime_line_html(badge, len(choices)),
                render_kiosk_status_strip(sel),
                b_html,
                gr.update(choices=bnames, value=bnames[0] if bnames else None),
                mini_html,
                tel_html,
                "[แจ้งเตือน] กรุณาเลือกไฟล์แพ็กเกจ `.zip` ก่อนกดติดตั้ง",
            )

        engine.clear_model_caches()
        res = install_model_bundle_zip(Path(zip_filepath), models_root=models_root_dir)
        if res.success:
            if engine.exports_dir is None:
                engine.exports_dir = models_root_dir
            engine.refresh_models()

        new_choices = engine.list_model_labels(include_non_runnable=False)
        preferred = None
        if res.success and res.bundle_name:
            for lbl in new_choices:
                spec = engine.discovered_models.get(lbl)
                if spec and res.bundle_name in spec.path.parts:
                    preferred = lbl
                    break
        new_sel = preferred or (current_model if current_model in new_choices else (new_choices[0] if new_choices else None))
        new_conf = engine.get_calibrated_conf(new_sel, False) if new_sel else 0.25
        new_badge = engine.get_hardware_status_badge()
        new_b_html, new_bnames = _bundles_html_and_choices()
        new_mini = render_lan_mini_strip_html(models_root_dir, server_port, len(new_choices))
        new_tel = render_lan_telemetry_html(models_root_dir, server_port, len(new_choices))
        return (
            gr.update(choices=new_choices, value=new_sel),
            new_conf,
            _runtime_line_html(new_badge, len(new_choices)),
            render_kiosk_status_strip(new_sel),
            new_b_html,
            gr.update(choices=new_bnames, value=new_bnames[0] if new_bnames else None),
            new_mini,
            new_tel,
            res.message,
        )

    def _delete_bundle_handler(
        bundle_name: str | None,
        confirm_delete: bool,
        entered_pin: str,
        current_model: str | None,
        settings_dict: dict[str, Any] | None,
    ) -> tuple[Any, float, str, str, str, Any, bool, str, str, str]:
        choices = engine.list_model_labels(include_non_runnable=False)
        sel = current_model if current_model in choices else (choices[0] if choices else None)
        cur_conf = engine.get_calibrated_conf(sel, False) if sel else 0.25
        badge = engine.get_hardware_status_badge()
        b_html, bnames = _bundles_html_and_choices()
        mini_html = render_lan_mini_strip_html(models_root_dir, server_port, len(choices))
        tel_html = render_lan_telemetry_html(models_root_dir, server_port, len(choices))

        ok, pin_err = _verify_admin_pin(entered_pin, settings_dict)
        if not ok:
            return (
                gr.update(choices=choices, value=sel),
                cur_conf,
                _runtime_line_html(badge, len(choices)),
                render_kiosk_status_strip(sel),
                b_html,
                gr.update(choices=bnames, value=bundle_name if bundle_name in bnames else (bnames[0] if bnames else None)),
                False,
                mini_html,
                tel_html,
                pin_err,
            )

        if not bundle_name:
            return (
                gr.update(choices=choices, value=sel),
                cur_conf,
                _runtime_line_html(badge, len(choices)),
                render_kiosk_status_strip(sel),
                b_html,
                gr.update(choices=bnames, value=bnames[0] if bnames else None),
                False,
                mini_html,
                tel_html,
                "[แจ้งเตือน] กรุณาเลือกแพ็กเกจโมเดลเก่าที่ต้องการลบ",
            )

        if not confirm_delete:
            return (
                gr.update(choices=choices, value=sel),
                cur_conf,
                _runtime_line_html(badge, len(choices)),
                render_kiosk_status_strip(sel),
                b_html,
                gr.update(choices=bnames, value=bundle_name if bundle_name in bnames else (bnames[0] if bnames else None)),
                False,
                mini_html,
                tel_html,
                "[แจ้งเตือน] กรุณาติ๊กช่อง **ยืนยันการลบแพ็กเกจที่เลือกอย่างถาวร** ก่อนกดปุ่มลบ",
            )

        engine.clear_model_caches()
        res = delete_installed_bundle(bundle_name, models_root=models_root_dir)
        engine.refresh_models()

        new_choices = engine.list_model_labels(include_non_runnable=False)
        new_sel = current_model if current_model in new_choices else (new_choices[0] if new_choices else None)
        new_conf = engine.get_calibrated_conf(new_sel, False) if new_sel else 0.25
        new_badge = engine.get_hardware_status_badge()
        new_b_html, new_bnames = _bundles_html_and_choices()
        new_mini = render_lan_mini_strip_html(models_root_dir, server_port, len(new_choices))
        new_tel = render_lan_telemetry_html(models_root_dir, server_port, len(new_choices))
        return (
            gr.update(choices=new_choices, value=new_sel),
            new_conf,
            _runtime_line_html(new_badge, len(new_choices)),
            render_kiosk_status_strip(new_sel),
            new_b_html,
            gr.update(choices=new_bnames, value=new_bnames[0] if new_bnames else None),
            False,
            new_mini,
            new_tel,
            res.message,
        )

    def _save_settings_handler(
        api_url: str,
        http_method: str,
        auth_header_name: str,
        auth_header_value: str,
        timeout_sec: float,
        device_id: str,
        include_zero: bool,
        new_admin_pin: str,
        entered_pin: str,
        current_settings: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], str]:
        ok, pin_err = _verify_admin_pin(entered_pin, current_settings)
        if not ok:
            return (current_settings or initial_api_settings.model_dump()), pin_err
        cfg = ApiSettings(
            api_url=(api_url or "").strip(),
            http_method="PUT" if str(http_method).upper() == "PUT" else "POST",
            auth_header_name=(auth_header_name or "Authorization").strip(),
            auth_header_value=(auth_header_value or "").strip(),
            timeout_sec=max(1.0, float(timeout_sec or 10.0)),
            device_id=(device_id or "rpi5-aihat2-station01").strip(),
            include_zero_classes=bool(include_zero),
            admin_pin=(new_admin_pin or "").strip(),
        )
        save_api_settings(cfg, resolved_settings_path)
        masked_auth = "***set***" if cfg.auth_header_value else "(none)"
        pin_status = "เปิดใช้งาน (ล็อก Settings)" if cfg.admin_pin else "ปิดล็อก PIN"
        msg = (
            f"[สำเร็จ] บันทึกการตั้งค่าเรียบร้อย -> `{resolved_settings_path}`\n"
            f"- **API URL:** `{cfg.api_url or '(ยังไม่ได้กรอก)'}` ({cfg.http_method})\n"
            f"- **Auth Header:** `{cfg.auth_header_name}` = `{masked_auth}` | **Device ID:** `{cfg.device_id}` | **Admin PIN:** `{pin_status}`"
        )
        return cfg.model_dump(), msg

    def _test_api_handler(
        api_url: str,
        http_method: str,
        auth_header_name: str,
        auth_header_value: str,
        timeout_sec: float,
        device_id: str,
        include_zero: bool,
        new_admin_pin: str,
        entered_pin: str,
        current_settings: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], str]:
        ok, pin_err = _verify_admin_pin(entered_pin, current_settings)
        if not ok:
            return (current_settings or initial_api_settings.model_dump()), pin_err
        cfg_dict, _ = _save_settings_handler(
            api_url,
            http_method,
            auth_header_name,
            auth_header_value,
            timeout_sec,
            device_id,
            include_zero,
            new_admin_pin,
            entered_pin,
            current_settings,
        )
        cfg = ApiSettings.model_validate(cfg_dict)
        sample_payload = {
            "event": "atflower_api_connection_test",
            "device_id": cfg.device_id,
            "summary": {"total_count": 10, "good_count": 8, "bad_count": 2, "good_pct": 80.0, "bad_pct": 20.0},
            "classes": [
                {"class_id": 1, "class_name": "1: marigold_good", "species": "marigold", "quality": "good", "count": 8, "percentage": 80.0},
                {"class_id": 2, "class_name": "2: marigold_bad", "species": "marigold", "quality": "bad", "count": 2, "percentage": 20.0},
            ],
        }
        res = send_inspection_to_api(sample_payload, cfg)
        if res.success:
            msg = (
                f"[สำเร็จ] **เชื่อมต่อ API สำเร็จ!** (`{res.http_method} {res.api_url}` -> **HTTP {res.status_code}**, {res.elapsed_ms} ms)\n"
                f"```text\n{res.response_preview or '(empty response body)'}\n```"
            )
        else:
            msg = (
                f"[ผิดพลาด] **ส่งทดสอบไม่สำเร็จ:** `{res.error}` ({res.elapsed_ms} ms)\n"
                f"```text\n{res.response_preview}\n```"
            )
        return cfg_dict, msg

    # ---- Shared Inspection & Dispatch Handler ----
    def _run_inspection_and_prepare_payload(
        image_rgb: np.ndarray | None,
        model_label: str | None,
        custom_weight: str | None,
        conf: float,
        iou: float,
        imgsz: int,
        hailo_sim: bool,
        note: str,
        settings_dict: dict[str, Any],
        only_detected_table: bool = False,
    ) -> tuple[np.ndarray | None, str, pd.DataFrame, pd.DataFrame, str, dict[str, Any] | None]:
        if image_rgb is None:
            return None, "<div class='atflower-kpi'>กรุณาอัปโหลดภาพหรือถ่ายภาพจากกล้องก่อนกดนับดอกไม้</div>", pd.DataFrame(), pd.DataFrame(), "{}", None
        weight_path, tag = engine.resolve_weight_path(model_label, custom_weight)
        eff_conf = max(0.05, float(conf) - 0.05) if hailo_sim else float(conf)
        allowed = engine.resolve_class_filter("All 10 Flower Classes", None)
        res = engine.predict_rgb(
            image_rgb=image_rgb,
            weight_path=weight_path,
            conf=eff_conf,
            iou=float(iou),
            imgsz=int(imgsz),
            allowed_class_ids=allowed,
        )
        focus = compute_focus_sharpness(image_rgb, threshold=focus_threshold, detections=res.detections)
        annotated = draw_detections_on_rgb(
            image_rgb=image_rgb,
            detections=res.detections,
            registry=engine.registry,
            show_hud=True,
            model_tag=f"{tag}{'[INT8-sim]' if hailo_sim else ''}",
            latency_ms=res.latency_ms,
            focus_metrics=focus,
        )
        cfg = ApiSettings.model_validate(settings_dict or initial_api_settings.model_dump())
        payload = build_inspection_payload(
            inference_out=res,
            registry=engine.registry,
            model_key=_model_key_from_label(model_label, tag),
            model_label=tag,
            conf_used=eff_conf,
            focus_metrics=focus,
            settings=cfg,
            note=note or "",
        )
        kpi_html = _format_kpi_html(res, tag, focus)
        return (
            annotated,
            kpi_html,
            _per_class_df(res, only_detected=only_detected_table),
            _species_df(payload),
            json.dumps(payload, indent=2, ensure_ascii=False),
            payload,
        )

    def _dispatch_latest_payload(
        payload: dict[str, Any] | None,
        settings_dict: dict[str, Any],
    ) -> tuple[str, str | None]:
        if not payload:
            return "[แจ้งเตือน] ยังไม่มีผลนับดอกไม้ — กรุณากด **นับดอกไม้** ก่อนกดส่งผลไปยัง API", None
        cfg = ApiSettings.model_validate(settings_dict or initial_api_settings.model_dump())
        # Refresh device_id in case Settings was updated after counting
        payload_to_send = {**payload, "device_id": cfg.device_id}
        res = send_inspection_to_api(payload_to_send, cfg)
        log_file = append_dispatch_log(dispatch_csv_path, payload_to_send, res)
        if res.success:
            status_md = (
                f"[สำเร็จ] **ส่งผลไปที่ API สำเร็จ!** (`{res.http_method} {res.api_url}` -> **HTTP {res.status_code}**, {res.elapsed_ms} ms)\n"
                f"- Total: `{payload_to_send['summary']['total_count']}` | Good: `{payload_to_send['summary']['good_count']} ({payload_to_send['summary']['good_pct']}%)` | Bad: `{payload_to_send['summary']['bad_count']} ({payload_to_send['summary']['bad_pct']}%)`\n"
                f"```text\n{res.response_preview or '(OK)'}\n```"
            )
        else:
            status_md = (
                f"[ผิดพลาด] **ส่ง API ไม่สำเร็จ:** `{res.error}` ({res.elapsed_ms} ms) *(บันทึกประวัติลง `dispatch_log.csv` แล้ว)*\n"
                f"```text\n{res.response_preview}\n```"
            )
        return status_md, str(log_file)

    # ---- Legacy / Full-Inspector Handlers (Tabs 2..5) ----
    def _run_single_image(
        image_rgb: np.ndarray | None,
        model_label: str | None,
        custom_weight: str | None,
        conf: float,
        iou: float,
        imgsz: int,
        max_det: int,
        filter_mode: str,
        custom_classes: list[str],
        xmin: float,
        ymin: float,
        xmax: float,
        ymax: float,
        show_boxes: bool,
        show_dots: bool,
        show_labels: bool,
        box_thickness: int,
    ) -> tuple[np.ndarray | None, str, pd.DataFrame]:
        if image_rgb is None:
            return None, "Please upload or select an image.", pd.DataFrame()
        weight_path, tag = engine.resolve_weight_path(model_label, custom_weight)
        roi = ROIBox(xmin, ymin, xmax, ymax)
        allowed = engine.resolve_class_filter(filter_mode, custom_classes)
        focus = compute_focus_sharpness(image_rgb, threshold=focus_threshold)
        res = engine.predict_rgb(
            image_rgb=image_rgb,
            weight_path=weight_path,
            conf=conf,
            iou=iou,
            imgsz=int(imgsz),
            max_det=int(max_det),
            roi=roi,
            allowed_class_ids=allowed,
        )
        annotated = draw_detections_on_rgb(
            image_rgb=image_rgb,
            detections=res.detections,
            registry=engine.registry,
            roi=roi,
            show_boxes=show_boxes,
            show_center_dots=show_dots,
            show_labels=show_labels,
            show_hud=True,
            box_thickness=int(box_thickness),
            model_tag=tag,
            latency_ms=res.latency_ms,
            focus_metrics=focus,
        )
        summary_md = (
            f"### Flower Count Summary ({tag})\n"
            f"- **Total:** `{res.total_count}` | **Good:** `{res.good_count} ({res.good_pct:.1f}%)` | **Bad:** `{res.bad_count} ({res.bad_pct:.1f}%)`\n"
            f"- **Focus (ZW LRCP FHD):** `{focus.status} ({focus.score:.0f})` | **Avg Conf:** `{res.avg_confidence:.3f}` | **Latency:** `{res.latency_ms:.1f} ms`"
        )
        return annotated, summary_md, _per_class_df(res)

    def _run_batch_images(
        files: list[str] | None,
        model_label: str | None,
        custom_weight: str | None,
        conf: float,
        iou: float,
        imgsz: int,
        max_det: int,
        filter_mode: str,
        custom_classes: list[str],
    ) -> tuple[pd.DataFrame, str | None]:
        if not files:
            return pd.DataFrame(), None
        weight_path, _ = engine.resolve_weight_path(model_label, custom_weight)
        allowed = engine.resolve_class_filter(filter_mode, custom_classes)
        rows: list[dict[str, Any]] = []
        for fpath in files:
            p = Path(fpath)
            with Image.open(p) as im:
                rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
            res = engine.predict_rgb(
                image_rgb=rgb,
                weight_path=weight_path,
                conf=conf,
                iou=iou,
                imgsz=int(imgsz),
                max_det=int(max_det),
                allowed_class_ids=allowed,
            )
            row: dict[str, Any] = {
                "File": p.name,
                "Total": res.total_count,
                "Good": res.good_count,
                "Bad": res.bad_count,
                "Good (%)": res.good_pct,
                "Bad (%)": res.bad_pct,
                "Avg Conf": res.avg_confidence,
                "Latency ms": res.latency_ms,
            }
            row.update(res.per_class_counts)
            rows.append(row)
        df = pd.DataFrame(rows)
        tmp_csv = Path(tempfile.mkdtemp(prefix="atflower_batch_")) / "batch_flower_counts.csv"
        df.to_csv(tmp_csv, index=False, encoding="utf-8-sig")
        return df, str(tmp_csv)

    def _run_video(
        uploaded_video: str | None,
        stream_or_path: str,
        model_label: str | None,
        custom_weight: str | None,
        conf: float,
        iou: float,
        imgsz: int,
        max_det: int,
        frame_stride: int,
        output_fps: float,
        max_frames: int,
        use_tracker: bool,
        filter_mode: str,
        custom_classes: list[str],
        xmin: float,
        ymin: float,
        xmax: float,
        ymax: float,
        show_boxes: bool,
        show_dots: bool,
        show_labels: bool,
    ) -> tuple[str | None, str | None, str | None, str]:
        src = stream_or_path.strip() if stream_or_path and stream_or_path.strip() else uploaded_video
        if not src:
            return None, None, None, "Please upload a video or enter a local/Drive/RTSP path."
        weight_path, tag = engine.resolve_weight_path(model_label, custom_weight)
        allowed = engine.resolve_class_filter(filter_mode, custom_classes)
        vcfg = VideoProcessConfig(
            conf=conf,
            iou=iou,
            imgsz=int(imgsz),
            max_det=int(max_det),
            frame_stride=int(frame_stride),
            output_fps=output_fps if output_fps > 0 else None,
            max_frames=int(max_frames),
            use_tracker=use_tracker,
            roi=ROIBox(xmin, ymin, xmax, ymax),
            allowed_class_ids=allowed,
            show_boxes=show_boxes,
            show_center_dots=show_dots,
            show_labels=show_labels,
        )
        result = process_video_source(
            source=src,
            engine=engine,
            weight_path=weight_path,
            model_tag=tag,
            cfg=vcfg,
        )
        s = result.summary_stats
        md = (
            f"### Video Inspection Summary ({tag})\n"
            f"- **Processed Frames:** `{s['processed_frames']}` (read `{s['total_frames_read']}`)\n"
            f"- **Count (Min / Avg / Max):** `{s['min_count']} / {s['avg_count']} / {s['max_count']}`\n"
            f"- **Avg Good / Bad:** `{s['avg_good_count']} / {s['avg_bad_count']}`\n"
            f"- **Unique Tracked IDs:** `{s['unique_tracked_ids']}` | **Avg Latency:** `{s['avg_latency_ms']} ms`"
        )
        chart_str = str(result.chart_image_path) if result.chart_image_path else None
        return str(result.output_video_path), chart_str, str(result.csv_log_path), md

    def _run_webcam_frame(
        frame_rgb: np.ndarray | None,
        model_label: str | None,
        custom_weight: str | None,
        conf: float,
        iou: float,
        imgsz: int,
        simulate_hailo: bool,
        filter_mode: str,
        xmin: float,
        ymin: float,
        xmax: float,
        ymax: float,
        settings_dict: dict[str, Any],
    ) -> tuple[np.ndarray | None, str, dict[str, Any] | None]:
        if frame_rgb is None:
            return None, "Waiting for webcam frames...", None
        weight_path, tag = engine.resolve_weight_path(model_label, custom_weight)
        eff_conf = max(0.05, conf - 0.05) if simulate_hailo else conf
        roi = ROIBox(xmin, ymin, xmax, ymax)
        allowed = engine.resolve_class_filter(filter_mode, None)
        focus = compute_focus_sharpness(frame_rgb, threshold=focus_threshold)
        res = engine.predict_rgb(
            image_rgb=frame_rgb,
            weight_path=weight_path,
            conf=eff_conf,
            iou=iou,
            imgsz=int(imgsz),
            roi=roi,
            allowed_class_ids=allowed,
        )
        annotated = draw_detections_on_rgb(
            image_rgb=frame_rgb,
            detections=res.detections,
            registry=engine.registry,
            roi=roi,
            show_hud=True,
            model_tag=f"{tag}{'[INT8-sim]' if simulate_hailo else ''}",
            latency_ms=res.latency_ms,
            focus_metrics=focus,
        )
        cfg = ApiSettings.model_validate(settings_dict or initial_api_settings.model_dump())
        payload = build_inspection_payload(
            inference_out=res,
            registry=engine.registry,
            model_key=_model_key_from_label(model_label, tag),
            model_label=tag,
            conf_used=eff_conf,
            focus_metrics=focus,
            settings=cfg,
        )
        status = (
            f"**Total:** `{res.total_count}` | **Good:** `{res.good_count} ({res.good_pct:.1f}%)` | "
            f"**Bad:** `{res.bad_count} ({res.bad_pct:.1f}%)` | "
            f"**Focus:** `{focus.status} ({focus.score:.0f})` | "
            f"**Conf:** `{eff_conf:.2f}` | **Latency:** `{res.latency_ms:.1f} ms`"
        )
        return annotated, status, payload

    def _run_3model_compare(
        image_rgb: np.ndarray | None,
        m1_label: str | None,
        m2_label: str | None,
        m3_label: str | None,
        use_per_model_cal: bool,
        shared_conf: float,
        iou: float,
        imgsz: int,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, pd.DataFrame]:
        if image_rgb is None:
            return None, None, None, pd.DataFrame()
        outputs_img: list[np.ndarray | None] = []
        rows: list[dict[str, Any]] = []
        allowed = engine.resolve_class_filter("All 10 Flower Classes", None)
        for label in (m1_label, m2_label, m3_label):
            if not label or label not in engine.discovered_models:
                outputs_img.append(None)
                continue
            spec = engine.discovered_models[label]
            eff_conf = spec.best_count_conf if use_per_model_cal else shared_conf
            res = engine.predict_rgb(
                image_rgb=image_rgb,
                weight_path=spec.path,
                conf=eff_conf,
                iou=iou,
                imgsz=int(imgsz),
                allowed_class_ids=allowed,
            )
            ann = draw_detections_on_rgb(
                image_rgb=image_rgb,
                detections=res.detections,
                registry=engine.registry,
                show_hud=True,
                model_tag=spec.model_key,
                latency_ms=res.latency_ms,
            )
            outputs_img.append(ann)
            rows.append(
                {
                    "Model": spec.label,
                    "Conf Used": eff_conf,
                    "Total Count": res.total_count,
                    "Good": res.good_count,
                    "Bad": res.bad_count,
                    "Good (%)": res.good_pct,
                    "Bad (%)": res.bad_pct,
                    "Avg Conf": res.avg_confidence,
                    "Latency (ms)": res.latency_ms,
                    "Est FPS": round(1000.0 / max(res.latency_ms, 0.1), 1),
                }
            )
        while len(outputs_img) < 3:
            outputs_img.append(None)
        return outputs_img[0], outputs_img[1], outputs_img[2], pd.DataFrame(rows)

    # =========================================================================
    # MODE B: 7-INCH DSI TOUCHSCREEN KIOSK (800 x 480 px — ZERO-SCROLL + CONFIRM MODAL)
    # =========================================================================
    if ui_mode == "kiosk_7inch":
        hw_badge = engine.get_hardware_status_badge()
        init_kiosk_conf = engine.get_calibrated_conf(default_model, False) if default_model else 0.25

        def _kiosk_refresh_models(current_model: str | None) -> tuple[Any, float, str, str]:
            engine.refresh_models()
            choices = engine.list_model_labels(include_non_runnable=False)
            selected = current_model if current_model in choices else (choices[0] if choices else None)
            new_conf = engine.get_calibrated_conf(selected, False) if selected else 0.25
            badge = engine.get_hardware_status_badge()
            return (
                gr.update(choices=choices, value=selected),
                new_conf,
                _runtime_line_html(badge, len(choices)),
                render_kiosk_status_strip(selected),
            )

        def _kiosk_on_model_change(model_label: str | None, hailo_sim: bool) -> tuple[float, str]:
            conf_val = engine.get_calibrated_conf(model_label, simulate_hailo_int8=hailo_sim) if model_label else 0.25
            return conf_val, render_kiosk_status_strip(model_label)

        def _kiosk_count_handler(
            image_rgb: np.ndarray | None,
            model_label: str | None,
            custom_weight: str | None,
            conf: float,
            iou: float,
            imgsz: int,
            hailo_sim: bool,
            note: str,
            settings_dict: dict[str, Any],
        ) -> tuple[Any, Any, Any, str, str, str, str, str, str, dict[str, Any] | None, bool, bool]:
            if image_rgb is None:
                return (
                    gr.update(visible=True),
                    gr.update(visible=False, value=None),
                    gr.update(visible=False),
                    render_kiosk_status_strip(model_label),
                    render_kiosk_kpi_cards(None),
                    render_kiosk_class_list_html(None, engine.registry),
                    "<div class='atflower-api-bar'>กรุณาถ่ายภาพหรืออัปโหลดภาพดอกไม้ฝั่งซ้ายก่อนกดนับ</div>",
                    render_species_breakdown_html(None),
                    "{}",
                    None,
                    False,
                    False,
                )

            weight_path, tag = engine.resolve_weight_path(model_label, custom_weight)
            eff_conf = max(0.05, float(conf) - 0.05) if hailo_sim else float(conf)
            allowed = engine.resolve_class_filter("All 10 Flower Classes", None)
            res = engine.predict_rgb(
                image_rgb=image_rgb,
                weight_path=weight_path,
                conf=eff_conf,
                iou=float(iou),
                imgsz=int(imgsz),
                allowed_class_ids=allowed,
            )
            focus = compute_focus_sharpness(image_rgb, threshold=focus_threshold, detections=res.detections)
            annotated = draw_detections_on_rgb(
                image_rgb=image_rgb,
                detections=res.detections,
                registry=engine.registry,
                show_hud=True,
                model_tag=_short_model_badge(tag),
                latency_ms=res.latency_ms,
                focus_metrics=focus,
            )
            cfg = ApiSettings.model_validate(settings_dict or initial_api_settings.model_dump())
            payload = build_inspection_payload(
                inference_out=res,
                registry=engine.registry,
                model_key=_model_key_from_label(model_label, tag),
                model_label=tag,
                conf_used=eff_conf,
                focus_metrics=focus,
                settings=cfg,
                note=note or "",
            )
            status_bar = (
                f"<div class='atflower-api-bar'>{_svg_icon('check', '#4ade80', 13)}นับเสร็จแล้ว ({res.total_count} ดอก) — "
                f"แตะ <b>2. ส่งผล API</b> เพื่อยืนยันส่ง</div>"
            )
            # Option A: hide input camera, show annotated detection result full-size!
            return (
                gr.update(visible=False),
                gr.update(visible=True, value=annotated),
                gr.update(visible=True, value="ดูภาพต้นฉบับ"),
                render_kiosk_status_strip(tag, focus=focus, latency_ms=res.latency_ms),
                render_kiosk_kpi_cards(res),
                render_kiosk_class_list_html(res, engine.registry),
                status_bar,
                render_species_breakdown_html(payload),
                json.dumps(payload, indent=2, ensure_ascii=False),
                payload,
                False,  # already_sent reset for new count
                True,   # showing_result = True
            )

        def _kiosk_new_tray(model_label: str | None) -> tuple[Any, Any, Any, str, str, str, str, dict[str, Any] | None, bool, bool]:
            return (
                gr.update(visible=True, value=None),
                gr.update(visible=False, value=None),
                gr.update(visible=False),
                render_kiosk_status_strip(model_label),
                render_kiosk_kpi_cards(None),
                render_kiosk_class_list_html(None, engine.registry),
                "<div class='atflower-api-bar'>พร้อมรับถาดใหม่ — ถ่ายภาพแล้วกด <b>1. นับดอกไม้</b></div>",
                None,
                False,
                False,
            )

        def _kiosk_toggle_view(showing_result: bool) -> tuple[Any, Any, Any, bool]:
            if showing_result:
                return (
                    gr.update(visible=True),
                    gr.update(visible=False),
                    gr.update(value="ดูผลตีกรอบ"),
                    False,
                )
            return (
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(value="ดูภาพต้นฉบับ"),
                True,
            )

        def _kiosk_open_confirm(
            payload: dict[str, Any] | None,
            settings_dict: dict[str, Any],
            already_sent: bool,
        ) -> tuple[Any, str, str]:
            if not payload:
                return (
                    gr.update(visible=False),
                    "",
                    f"<div class='atflower-api-bar'>{_svg_icon('warn', '#fbbf24', 13)}ยังไม่มีผลนับ — กรุณากด <b>1. นับดอกไม้</b> ก่อนส่ง API</div>",
                )
            cfg = ApiSettings.model_validate(settings_dict or initial_api_settings.model_dump())
            modal_html = render_kiosk_confirm_modal_html(payload, cfg, already_sent=already_sent)
            return gr.update(visible=True), modal_html, "<div class='atflower-api-bar'>รอยืนยันการส่งข้อมูลในหน้าต่าง Popup...</div>"

        def _kiosk_cancel_confirm() -> tuple[Any, str]:
            return gr.update(visible=False), "<div class='atflower-api-bar'>ยกเลิกการส่ง — ตรวจสอบยอดใหม่ได้</div>"

        def _kiosk_confirm_dispatch(
            payload: dict[str, Any] | None,
            settings_dict: dict[str, Any],
        ) -> tuple[Any, str, Any, bool, str]:
            recent_html, dl_upd = _recent_dispatch_html_and_dl()
            if not payload:
                return (
                    gr.update(visible=False),
                    f"<div class='atflower-api-bar'>{_svg_icon('warn', '#fbbf24', 13)}ไม่พบข้อมูลผลนับ</div>",
                    dl_upd,
                    False,
                    recent_html,
                )
            cfg = ApiSettings.model_validate(settings_dict or initial_api_settings.model_dump())
            payload_to_send = {**payload, "device_id": cfg.device_id}
            res = send_inspection_to_api(payload_to_send, cfg)
            append_dispatch_log(dispatch_csv_path, payload_to_send, res)
            recent_html, dl_upd = _recent_dispatch_html_and_dl()
            if res.success:
                bar = (
                    f"<div class='atflower-api-bar atflower-api-bar-ok'>"
                    f"{_svg_icon('check', '#4ade80', 13)}ส่ง API สำเร็จ (HTTP {res.status_code}, {res.elapsed_ms} ms) — กด <b>ถาดใหม่</b> ได้เลย</div>"
                )
                return gr.update(visible=False), bar, dl_upd, True, recent_html
            err_txt = html.escape(str(res.error or "Unknown error"))
            bar = (
                f"<div class='atflower-api-bar atflower-api-bar-err'>"
                f"{_svg_icon('x', '#fca5a5', 13)}ส่งไม่สำเร็จ: {err_txt} (สำรองลง CSV แล้ว)</div>"
            )
            return gr.update(visible=False), bar, dl_upd, False, recent_html

        def _kiosk_open_power_confirm(action: str) -> tuple[Any, str, Any, str, str]:
            btn_labels = {
                "exit_kiosk": "ยืนยันออกจากเต็มจอ",
                "reboot": "ยืนยันรีสตาร์ตเครื่อง",
                "shutdown": "ยืนยันปิดเครื่อง",
            }
            btn_variants = {
                "exit_kiosk": "primary",
                "reboot": "primary",
                "shutdown": "stop",
            }
            modal_html = render_kiosk_power_modal_html(action)
            return (
                gr.update(visible=True),
                modal_html,
                gr.update(value=btn_labels.get(action, "ยืนยันดำเนินการ"), variant=btn_variants.get(action, "stop")),
                action,
                "<div class='atflower-api-bar'>รอยืนยันคำสั่งในหน้าต่าง Popup...</div>",
            )

        def _kiosk_cancel_power_confirm() -> tuple[Any, None, str]:
            return (
                gr.update(visible=False),
                None,
                "<div class='atflower-api-bar'>ยกเลิกคำสั่งแล้ว — ระบบทำงานต่อตามปกติ</div>",
            )

        def _kiosk_exec_power_action(action: str | None) -> tuple[Any, None, str]:
            if action == "exit_kiosk":
                res = exit_kiosk_browser(pid_file=get_default_kiosk_pid_file(resolved_log_dir))
            elif action == "reboot":
                res = reboot_device(delay_sec=1.5)
            elif action == "shutdown":
                res = shutdown_device(delay_sec=1.5)
            else:
                return (
                    gr.update(visible=False),
                    None,
                    "<div class='atflower-api-bar'>ไม่พบคำสั่งที่รอยืนยัน</div>",
                )
            bar_cls = "atflower-api-bar atflower-api-bar-ok" if res.success else "atflower-api-bar atflower-api-bar-err"
            ico = _svg_icon("check", "#4ade80", 13) if res.success else _svg_icon("warn", "#fca5a5", 13)
            return (
                gr.update(visible=False),
                None,
                f"<div class='{bar_cls}'>{ico}{html.escape(res.message)}</div>",
            )

        init_bundles_html, init_bundle_names = _bundles_html_and_choices()
        init_dispatch_html, _ = _recent_dispatch_html_and_dl()
        init_csv_val = str(dispatch_csv_path) if dispatch_csv_path.is_file() else None
        with gr.Blocks(title="ATFlower — 7-inch Inspection & Dispatch (800×480)") as demo:
            gr.HTML(_KIOSK_800X480_STYLE)
            demo.load(fn=None, js=_FORCE_DARK_JS)
            api_state = gr.State(initial_api_settings.model_dump())
            latest_payload = gr.State(None)
            already_sent_state = gr.State(False)
            showing_result_state = gr.State(False)
            pending_power_action_state = gr.State(None)

            # ---- TAB 1: Zero-Scroll 800x480 Flower Inspection ----
            with gr.Tab("ตรวจนับดอกไม้"):
                with gr.Row(elem_classes=["atflower-kiosk-row"]):
                    # Left Column: Option A Single Auto-Switching Image Area
                    with gr.Column(scale=5, elem_classes=["atflower-kiosk-col"]):
                        k_in = gr.Image(
                            sources=["webcam", "upload"],
                            type="numpy",
                            label="กล้อง ZW LRCP FHD / อัปโหลดภาพ",
                            height=332,
                            visible=True,
                        )
                        k_out = gr.Image(
                            type="numpy",
                            label="ผลตรวจจับ YOLO (เขียว=ดี / แดง=เสีย)",
                            height=332,
                            visible=False,
                        )
                        with gr.Row(elem_id="atflower-kiosk-left-actions"):
                            k_new_tray_btn = gr.Button("ถาดใหม่ / ล้างภาพ", variant="secondary", size="sm")
                            k_toggle_btn = gr.Button("ดูภาพต้นฉบับ", variant="secondary", size="sm", visible=False)

                    # Right Column: 1-Line Status + 3 KPI Cards + Clean Class List + 2 Big Action Buttons
                    with gr.Column(scale=5, elem_classes=["atflower-kiosk-col"]):
                        k_status_strip = gr.HTML(render_kiosk_status_strip(default_model))
                        k_kpi_cards = gr.HTML(render_kiosk_kpi_cards(None))
                        k_cls_html = gr.HTML(render_kiosk_class_list_html(None, engine.registry))
                        with gr.Row(elem_id="atflower-kiosk-actions"):
                            k_count_btn = gr.Button("1. นับดอกไม้", variant="primary")
                            k_send_btn = gr.Button("2. ส่งผล API", variant="secondary")
                        k_api_bar = gr.HTML("<div class='atflower-api-bar'>สถานะ API: พร้อมส่ง (มีหน้าต่างยืนยันก่อนส่ง)</div>")

            # ---- TAB 2: Details, Species Breakdown & Dispatch History (Clean 3 Sub-Tabs) ----
            with gr.Tab("รายละเอียด & ประวัติ"):
                with gr.Tabs(elem_classes=["atflower-subtabs"]):
                    with gr.Tab("แยกรายสายพันธุ์"):
                        k_species_html = gr.HTML(render_species_breakdown_html(None))

                    with gr.Tab("ประวัติส่ง API"):
                        with gr.Row(elem_classes=["atflower-history-bar"]):
                            with gr.Column(scale=5, min_width=0):
                                gr.HTML(
                                    "<div style='font-size:12.5px;color:#cbd5e1;padding:4px 2px;white-space:nowrap;'>"
                                    "ประวัติการส่ง API (25 ล่าสุด)</div>"
                                )
                            k_refresh_hist_btn = gr.Button("รีเฟรช", size="sm", scale=2, min_width=95)
                            k_log_dl_btn = gr.DownloadButton(
                                "ดาวน์โหลด CSV",
                                value=init_csv_val,
                                interactive=bool(init_csv_val),
                                size="sm",
                                scale=2,
                                min_width=130,
                            )
                        k_dispatch_html = gr.HTML(init_dispatch_html)

                    with gr.Tab("{ } JSON ล่าสุด"):
                        k_json_preview = gr.Code(label="JSON Payload ล่าสุด", language="json", lines=13)

            # ---- TAB 3: Clean Settings (Persistent Top LAN+PIN Bar + 3 Focused Sub-Tabs) ----
            with gr.Tab("โมเดล & ตั้งค่า"):
                with gr.Row(elem_classes=["atflower-settings-topbar"]):
                    with gr.Column(scale=6, min_width=0):
                        k_mini_strip = gr.HTML(
                            render_lan_mini_strip_html(models_root_dir, server_port, len(model_choices)),
                        )
                    k_admin_pin = gr.Textbox(
                        value="",
                        placeholder="PIN (0000)",
                        show_label=False,
                        container=False,
                        type="password",
                        scale=2,
                        min_width=125,
                    )
                    k_telemetry_refresh_btn = gr.Button("รีเฟรช", size="sm", scale=0, min_width=88)

                with gr.Tabs(elem_classes=["atflower-subtabs"]):
                    # Sub-Tab 3.1: Model & Detection Parameters
                    with gr.Tab("โมเดล"):
                        with gr.Row(elem_classes=["atflower-upload-row"]):
                            k_model_dd = gr.Dropdown(
                                choices=model_choices,
                                value=default_model,
                                label="เลือกโมเดล YOLO (YOLOv8 / YOLO11 / YOLO26 — .hef / NCNN / ONNX)",
                                scale=7,
                            )
                            k_refresh_btn = gr.Button("สแกนโมเดล", size="sm", scale=2, min_width=110)
                        k_hw_md = gr.HTML(
                            f"<div style='font-size:12px;color:#cbd5e1;padding:1px 2px;'><b>Runtime:</b> {html.escape(hw_badge)} | พบ <b>{len(model_choices)}</b> โมเดลพร้อมรัน</div>"
                        )
                        with gr.Row():
                            k_conf = gr.Slider(0.05, 0.95, value=init_kiosk_conf, step=0.01, label="Confidence (ปรับตามรุ่นอัตโนมัติ)")
                            k_iou = gr.Slider(0.10, 0.95, value=0.50, step=0.01, label="IoU")
                        with gr.Row(elem_classes=["atflower-upload-row"]):
                            k_imgsz = gr.Dropdown([640, 960], value=640, label="Image Size", scale=2)
                            k_hailo_sim = gr.Checkbox(value=False, label="Hailo INT8 (-0.05)", scale=2)
                            k_note = gr.Textbox(label="หมายเหตุ / รหัสล็อต (Optional)", value="", scale=4)
                        with gr.Accordion("ขั้นสูง: โหลดไฟล์น้ำหนักเดี่ยวชั่วคราว (.pt / .onnx / .hef)", open=False):
                            k_custom_w = gr.File(
                                show_label=False,
                                type="filepath",
                                height=66,
                                elem_classes=["atflower-compact-file"],
                            )

                    # Sub-Tab 3.2: Clean .zip Model Bundle Upload & Safe Delete
                    with gr.Tab("แพ็กเกจ (.zip)"):
                        with gr.Row(elem_classes=["atflower-upload-row"]):
                            k_zip_upload = gr.File(
                                show_label=False,
                                file_types=[".zip"],
                                type="filepath",
                                height=68,
                                elem_classes=["atflower-compact-file"],
                                scale=5,
                            )
                            k_zip_install_btn = gr.Button(
                                "ติดตั้ง (.zip) & รีเฟรชโมเดล",
                                variant="primary",
                                scale=3,
                            )
                        k_zip_status = gr.Markdown()
                        k_bundles_html = gr.HTML(init_bundles_html)
                        with gr.Row(elem_classes=["atflower-delete-row"]):
                            k_del_dd = gr.Dropdown(
                                choices=init_bundle_names,
                                value=init_bundle_names[0] if init_bundle_names else None,
                                label="เลือกแพ็กเกจโมเดลเก่าที่จะลบ",
                                scale=5,
                            )
                            k_del_btn = gr.Button("ลบโมเดลเก่า", variant="stop", scale=3)
                        k_del_confirm = gr.Checkbox(
                            value=False,
                            label="ยืนยันการลบแพ็กเกจที่เลือกอย่างถาวร (ไม่สามารถกู้คืนได้)",
                        )
                        k_del_status = gr.Markdown()

                    # Sub-Tab 3.3: API Dispatch, PIN Change & Full Hardware Telemetry
                    with gr.Tab("API & เครื่อง"):
                        with gr.Column(elem_classes=["atflower-api-form"]):
                            with gr.Row():
                                s_url = gr.Textbox(
                                    value=initial_api_settings.api_url,
                                    label="API URL (http/https)",
                                    placeholder="https://api.example.com/v1/flower-counts",
                                    scale=5,
                                )
                                s_method = gr.Dropdown(["POST", "PUT"], value=initial_api_settings.http_method, label="Method", scale=1, min_width=90)
                                s_timeout = gr.Number(value=initial_api_settings.timeout_sec, label="Timeout(s)", scale=1, min_width=85)
                            with gr.Row():
                                s_hname = gr.Textbox(value=initial_api_settings.auth_header_name, label="Auth Header", scale=2)
                                s_hval = gr.Textbox(value=initial_api_settings.auth_header_value, label="API Key / Token", type="password", scale=3)
                                s_dev = gr.Textbox(value=initial_api_settings.device_id, label="Device ID", scale=2)
                            with gr.Row(elem_classes=["atflower-upload-row"]):
                                s_new_pin = gr.Textbox(
                                    value=initial_api_settings.admin_pin,
                                    label="เปลี่ยน Admin PIN (เว้นว่าง=ปิดล็อก)",
                                    type="password",
                                    scale=3,
                                )
                                s_zero = gr.Checkbox(value=initial_api_settings.include_zero_classes, label="ส่งครบ 10 คลาส (รวม 0)", scale=2)
                                s_save_btn = gr.Button("บันทึก", variant="primary", size="sm", scale=1, min_width=95)
                                s_test_btn = gr.Button("ทดสอบ API", variant="secondary", size="sm", scale=1, min_width=110)
                            s_msg = gr.Markdown()
                            with gr.Accordion("รายละเอียด LAN URL & สุขภาพฮาร์ดแวร์ Pi 5 เต็ม", open=False):
                                k_telemetry_html = gr.HTML(
                                    render_lan_telemetry_html(models_root_dir, server_port, len(model_choices))
                                )

            # ---- TAB 4: System Exit, Safe Reboot & Safe Shutdown (with Confirmation Popup) ----
            with gr.Tab("ระบบ & ปิดเครื่อง"):
                k_power_info_html = gr.HTML(
                    render_kiosk_power_panel_html(models_root_dir, server_port)
                )
                with gr.Row(elem_id="atflower-power-actions"):
                    k_exit_kiosk_btn = gr.Button("ออกจากหน้าจอเต็ม (ไป Desktop)", variant="secondary")
                    k_reboot_btn = gr.Button("รีสตาร์ตเครื่อง (Reboot)", variant="secondary")
                    k_shutdown_btn = gr.Button("ปิดเครื่องปลอดภัย (Shutdown)", variant="stop")
                with gr.Row(elem_classes=["atflower-history-bar"]):
                    with gr.Column(scale=6, min_width=0):
                        k_power_status = gr.HTML(
                            "<div class='atflower-api-bar'>ทุกปุ่มมีหน้าต่าง Popup ยืนยันก่อนดำเนินการ เพื่อป้องกันการแตะพลาด (มือลั่น)</div>"
                        )
                    k_power_refresh_btn = gr.Button("รีเฟรชสถานะ", size="sm", scale=1, min_width=110)

            # ---- Centered Touchscreen API Confirmation Popup Modal ----
            with gr.Column(visible=False, elem_id="atflower-confirm-modal") as k_confirm_modal:
                with gr.Column(elem_id="atflower-confirm-card"):
                    k_confirm_body = gr.HTML("")
                    with gr.Row(elem_id="atflower-confirm-btns"):
                        k_confirm_cancel_btn = gr.Button("ยกเลิก (กลับไปตรวจใหม่)", variant="secondary")
                        k_confirm_ok_btn = gr.Button("ยืนยันส่ง API เลย", variant="primary")

            # ---- Centered Touchscreen Power / Exit Confirmation Popup Modal ----
            with gr.Column(visible=False, elem_id="atflower-power-modal") as k_power_modal:
                with gr.Column(elem_id="atflower-power-card"):
                    k_power_modal_body = gr.HTML("")
                    with gr.Row(elem_id="atflower-power-btns"):
                        k_power_cancel_btn = gr.Button("ยกเลิก", variant="secondary")
                        k_power_ok_btn = gr.Button("ยืนยันดำเนินการ", variant="stop")

            # ---- Event Wiring ----
            k_refresh_hist_btn.click(
                fn=_recent_dispatch_html_and_dl,
                inputs=[],
                outputs=[k_dispatch_html, k_log_dl_btn],
            )
            k_telemetry_refresh_btn.click(
                fn=_refresh_lan_telemetry_handler,
                inputs=[],
                outputs=[k_mini_strip, k_telemetry_html, k_bundles_html, k_del_dd],
            )
            k_refresh_btn.click(
                fn=_kiosk_refresh_models,
                inputs=[k_model_dd],
                outputs=[k_model_dd, k_conf, k_hw_md, k_status_strip],
            )
            k_zip_install_btn.click(
                fn=_install_zip_bundle_handler,
                inputs=[k_zip_upload, k_admin_pin, k_model_dd, api_state],
                outputs=[
                    k_model_dd,
                    k_conf,
                    k_hw_md,
                    k_status_strip,
                    k_bundles_html,
                    k_del_dd,
                    k_mini_strip,
                    k_telemetry_html,
                    k_zip_status,
                ],
            )
            k_del_btn.click(
                fn=_delete_bundle_handler,
                inputs=[k_del_dd, k_del_confirm, k_admin_pin, k_model_dd, api_state],
                outputs=[
                    k_model_dd,
                    k_conf,
                    k_hw_md,
                    k_status_strip,
                    k_bundles_html,
                    k_del_dd,
                    k_del_confirm,
                    k_mini_strip,
                    k_telemetry_html,
                    k_del_status,
                ],
            )
            k_model_dd.change(
                fn=_kiosk_on_model_change,
                inputs=[k_model_dd, k_hailo_sim],
                outputs=[k_conf, k_status_strip],
            )
            k_count_btn.click(
                fn=_kiosk_count_handler,
                inputs=[k_in, k_model_dd, k_custom_w, k_conf, k_iou, k_imgsz, k_hailo_sim, k_note, api_state],
                outputs=[
                    k_in,
                    k_out,
                    k_toggle_btn,
                    k_status_strip,
                    k_kpi_cards,
                    k_cls_html,
                    k_api_bar,
                    k_species_html,
                    k_json_preview,
                    latest_payload,
                    already_sent_state,
                    showing_result_state,
                ],
            )
            k_new_tray_btn.click(
                fn=_kiosk_new_tray,
                inputs=[k_model_dd],
                outputs=[
                    k_in,
                    k_out,
                    k_toggle_btn,
                    k_status_strip,
                    k_kpi_cards,
                    k_cls_html,
                    k_api_bar,
                    latest_payload,
                    already_sent_state,
                    showing_result_state,
                ],
            )
            k_toggle_btn.click(
                fn=_kiosk_toggle_view,
                inputs=[showing_result_state],
                outputs=[k_in, k_out, k_toggle_btn, showing_result_state],
            )
            k_send_btn.click(
                fn=_kiosk_open_confirm,
                inputs=[latest_payload, api_state, already_sent_state],
                outputs=[k_confirm_modal, k_confirm_body, k_api_bar],
            )
            k_confirm_cancel_btn.click(
                fn=_kiosk_cancel_confirm,
                inputs=[],
                outputs=[k_confirm_modal, k_api_bar],
            )
            k_confirm_ok_btn.click(
                fn=_kiosk_confirm_dispatch,
                inputs=[latest_payload, api_state],
                outputs=[k_confirm_modal, k_api_bar, k_log_dl_btn, already_sent_state, k_dispatch_html],
            )
            s_save_btn.click(
                fn=_save_settings_handler,
                inputs=[s_url, s_method, s_hname, s_hval, s_timeout, s_dev, s_zero, s_new_pin, k_admin_pin, api_state],
                outputs=[api_state, s_msg],
            )
            s_test_btn.click(
                fn=_test_api_handler,
                inputs=[s_url, s_method, s_hname, s_hval, s_timeout, s_dev, s_zero, s_new_pin, k_admin_pin, api_state],
                outputs=[api_state, s_msg],
            )
            k_power_refresh_btn.click(
                fn=lambda: render_kiosk_power_panel_html(models_root_dir, server_port),
                inputs=[],
                outputs=[k_power_info_html],
            )
            k_exit_kiosk_btn.click(
                fn=lambda: _kiosk_open_power_confirm("exit_kiosk"),
                inputs=[],
                outputs=[k_power_modal, k_power_modal_body, k_power_ok_btn, pending_power_action_state, k_power_status],
            )
            k_reboot_btn.click(
                fn=lambda: _kiosk_open_power_confirm("reboot"),
                inputs=[],
                outputs=[k_power_modal, k_power_modal_body, k_power_ok_btn, pending_power_action_state, k_power_status],
            )
            k_shutdown_btn.click(
                fn=lambda: _kiosk_open_power_confirm("shutdown"),
                inputs=[],
                outputs=[k_power_modal, k_power_modal_body, k_power_ok_btn, pending_power_action_state, k_power_status],
            )
            k_power_cancel_btn.click(
                fn=_kiosk_cancel_power_confirm,
                inputs=[],
                outputs=[k_power_modal, pending_power_action_state, k_power_status],
            )
            k_power_ok_btn.click(
                fn=_kiosk_exec_power_action,
                inputs=[pending_power_action_state],
                outputs=[k_power_modal, pending_power_action_state, k_power_status],
            )
        return demo

    # =========================================================================
    # MODE A: FULL INSPECTOR (DEFAULT IN NOTEBOOK 02 — 6 TABS)
    # =========================================================================
    with gr.Blocks(title="ATFlower — Edible Flower Counting & Quality Inspection UI") as demo:
        gr.HTML(_FULL_INSPECTOR_STYLE)
        api_state = gr.State(initial_api_settings.model_dump())
        latest_inspect_payload = gr.State(None)
        latest_cam_payload = gr.State(None)

        gr.Markdown(
            "# ATFlower — การพัฒนาต้นแบบเครื่องตรวจนับและตรวจสอบคุณภาพดอกไม้กินได้\n"
            f"*Target Hardware:* **Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H 40 TOPS, 8GB RAM)** | "
            f"**ZW LRCP FHD USB Camera (Manual Focus)** | **7-inch DSI Touchscreen (800×480)**  \n"
            f"*Active Runtime:* **{engine.get_hardware_status_badge()}** | "
            f"Active Flower Schema: **10 Classes (`ID 1..10`)** from `{engine.registry.source_path.name}` "
            "(auto-excludes `0: background`; Green = `*_good`, Red/Orange = `*_bad`)."
        )

        # ---- TAB 1: Flower Inspection & Dispatch ----
        with gr.Tab("1. Flower Inspection & Dispatch"):
            with gr.Row():
                with gr.Column(scale=1):
                    with gr.Row():
                        ins_model_dd = gr.Dropdown(
                            choices=model_choices,
                            value=default_model,
                            label="Model Version (.hef / NCNN / .onnx / .pt)",
                            scale=4,
                        )
                        ins_refresh_btn = gr.Button("Refresh", size="sm", scale=1)
                    ins_custom_w = gr.File(label="Or Upload Custom Weight (.pt / .onnx / .hef)", type="filepath")
                    with gr.Row():
                        ins_conf = gr.Slider(
                            0.05,
                            0.95,
                            value=engine.get_calibrated_conf(default_model, False) if default_model else 0.25,
                            step=0.01,
                            label="Confidence",
                        )
                        ins_iou = gr.Slider(0.10, 0.95, value=0.50, step=0.01, label="IoU Threshold")
                    with gr.Row():
                        ins_cal_btn = gr.Button("Use Calibrated Conf", size="sm")
                        ins_hailo_sim = gr.Checkbox(value=False, label="Hailo-10H INT8/INT4 (-0.05)")
                    ins_imgsz = gr.Dropdown([640, 960, 1280], value=640, label="Image Size")
                    ins_note = gr.Textbox(label="หมายเหตุ / รหัสชุดตรวจ (Optional)", placeholder="เช่น ล็อตเช้า-สวน A")
                    ins_in = gr.Image(sources=["upload", "webcam"], type="numpy", label="ภาพดอกไม้ / กล้อง ZW LRCP FHD")
                    with gr.Row():
                        ins_count_btn = gr.Button("1. นับดอกไม้ (Count Flowers)", variant="primary")
                        ins_send_btn = gr.Button("2. ส่งผลไปที่ API (Send to API)", variant="secondary")

                with gr.Column(scale=2):
                    ins_kpi = gr.HTML(
                        "<div class='atflower-kpi'>อัปโหลดภาพหรือถ่ายภาพแล้วกด <b>1. นับดอกไม้</b> — หลังตรวจผลครบแล้วกด <b>2. ส่งผลไปที่ API</b> (ตั้งค่า URL ได้ในแท็บ <b>6. Settings</b>)</div>"
                    )
                    ins_out = gr.Image(type="numpy", label="Annotated Inspection Output (with Focus & Good/Bad %)")
                    ins_api_status = gr.Markdown("สถานะการส่ง API: ยังไม่ได้ส่ง")
                    with gr.Row():
                        ins_cls_df = gr.Dataframe(label="คลาสที่ได้จาก YOLO (ID 1..10) — จำนวน & เปอร์เซ็นต์ (%)", interactive=False)
                        ins_sp_df = gr.Dataframe(label="สรุปดี / เสีย แยกรายสายพันธุ์ (%)", interactive=False)
                    with gr.Accordion("JSON Payload Preview & Dispatch Log CSV", open=False):
                        ins_json_preview = gr.Code(label="JSON Payload ที่จะยิงไปยัง API", language="json")
                        ins_log_csv = gr.File(label="Download dispatch_log.csv")

            def _full_refresh_models(current_model: str | None) -> tuple[Any, float]:
                engine.refresh_models()
                choices = engine.list_model_labels(include_non_runnable=False)
                selected = current_model if current_model in choices else (choices[0] if choices else None)
                new_conf = engine.get_calibrated_conf(selected, False) if selected else 0.25
                return gr.update(choices=choices, value=selected), new_conf

            ins_refresh_btn.click(fn=_full_refresh_models, inputs=[ins_model_dd], outputs=[ins_model_dd, ins_conf])
            ins_model_dd.change(fn=_apply_calibrated, inputs=[ins_model_dd, ins_hailo_sim], outputs=ins_conf)
            ins_cal_btn.click(fn=_apply_calibrated, inputs=[ins_model_dd, ins_hailo_sim], outputs=ins_conf)
            ins_count_btn.click(
                fn=lambda im, ml, cw, cf, io, sz, hs, nt, st: _run_inspection_and_prepare_payload(
                    im, ml, cw, cf, io, sz, hs, nt, st, only_detected_table=False
                ),
                inputs=[ins_in, ins_model_dd, ins_custom_w, ins_conf, ins_iou, ins_imgsz, ins_hailo_sim, ins_note, api_state],
                outputs=[ins_out, ins_kpi, ins_cls_df, ins_sp_df, ins_json_preview, latest_inspect_payload],
            )
            ins_send_btn.click(
                fn=_dispatch_latest_payload,
                inputs=[latest_inspect_payload, api_state],
                outputs=[ins_api_status, ins_log_csv],
            )

        # ---- TAB 2: Image & Batch ----
        with gr.Tab("2. Image & Batch Counter"):
            with gr.Row():
                with gr.Column(scale=1):
                    img_model_dd = gr.Dropdown(choices=model_choices, value=default_model, label="Model Version (.pt / .onnx)")
                    img_custom_w = gr.File(label="Or Upload Custom Weight (.pt / .onnx)", type="filepath")
                    with gr.Row():
                        img_conf = gr.Slider(0.05, 0.95, value=0.25, step=0.01, label="Confidence")
                        img_iou = gr.Slider(0.10, 0.95, value=0.50, step=0.01, label="IoU Threshold")
                    with gr.Row():
                        img_cal_btn = gr.Button("Use Calibrated Conf", size="sm")
                        img_hailo_sim = gr.Checkbox(value=False, label="Hailo INT8 (-0.05)")
                    with gr.Row():
                        img_size = gr.Dropdown([640, 960, 1280], value=640, label="Image Size")
                        img_max_det = gr.Slider(10, 500, value=300, step=10, label="Max Detections")
                    img_filter_mode = gr.Radio(filter_modes, value="All 10 Flower Classes", label="Class Filter")
                    img_custom_cls = gr.CheckboxGroup(active_class_names, value=active_class_names, label="Custom Classes (ID 1..10)")
                    with gr.Accordion("ROI Zone (%) & Overlay Style", open=False):
                        with gr.Row():
                            img_xmin = gr.Slider(0, 100, value=0, step=1, label="ROI Xmin %")
                            img_xmax = gr.Slider(0, 100, value=100, step=1, label="ROI Xmax %")
                        with gr.Row():
                            img_ymin = gr.Slider(0, 100, value=0, step=1, label="ROI Ymin %")
                            img_ymax = gr.Slider(0, 100, value=100, step=1, label="ROI Ymax %")
                        with gr.Row():
                            img_show_box = gr.Checkbox(value=True, label="Boxes")
                            img_show_dot = gr.Checkbox(value=False, label="Center Dots")
                            img_show_lbl = gr.Checkbox(value=True, label="Labels")
                            img_thick = gr.Slider(1, 8, value=3, step=1, label="Thickness")

                with gr.Column(scale=2):
                    img_in = gr.Image(type="numpy", label="Upload Flower Image")
                    img_run_btn = gr.Button("Run Flower Counting", variant="primary")
                    img_out = gr.Image(type="numpy", label="Annotated Output")
                    img_summary = gr.Markdown()
                    img_table = gr.Dataframe(label="Per-Class Breakdown (ID 1..10 — Count & %)")

            with gr.Accordion("Batch Multi-Image Folder / Upload -> CSV", open=False):
                batch_files = gr.File(file_count="multiple", type="filepath", label="Upload Multiple Images")
                batch_btn = gr.Button("Run Batch Count")
                batch_df = gr.Dataframe(label="Batch Flower Counts")
                batch_csv = gr.File(label="Download Batch CSV")

            img_cal_btn.click(fn=_apply_calibrated, inputs=[img_model_dd, img_hailo_sim], outputs=img_conf)
            img_run_btn.click(
                fn=_run_single_image,
                inputs=[
                    img_in, img_model_dd, img_custom_w, img_conf, img_iou, img_size, img_max_det,
                    img_filter_mode, img_custom_cls, img_xmin, img_ymin, img_xmax, img_ymax,
                    img_show_box, img_show_dot, img_show_lbl, img_thick,
                ],
                outputs=[img_out, img_summary, img_table],
            )
            batch_btn.click(
                fn=_run_batch_images,
                inputs=[
                    batch_files, img_model_dd, img_custom_w, img_conf, img_iou, img_size,
                    img_max_det, img_filter_mode, img_custom_cls,
                ],
                outputs=[batch_df, batch_csv],
            )

        # ---- TAB 3: Configurable Video & RTSP ----
        with gr.Tab("3. Configurable Video & RTSP"):
            with gr.Row():
                with gr.Column(scale=1):
                    vid_in = gr.Video(label="Upload Video (MP4 / MOV / AVI)")
                    vid_url = gr.Textbox(
                        label="Or Enter Drive Path / RTSP / HTTP Stream URL",
                        placeholder="rtsp://user:pass@192.168.1.50:554/stream1 or /content/drive/.../test.mp4",
                    )
                    vid_model_dd = gr.Dropdown(choices=model_choices, value=default_model, label="Model Version")
                    vid_custom_w = gr.File(label="Or Upload Custom Weight (.pt / .onnx)", type="filepath")
                    with gr.Row():
                        vid_conf = gr.Slider(0.05, 0.95, value=0.25, step=0.01, label="Confidence")
                        vid_iou = gr.Slider(0.10, 0.95, value=0.50, step=0.01, label="IoU")
                    with gr.Row():
                        vid_size = gr.Dropdown([640, 960, 1280], value=640, label="Image Size")
                        vid_max_det = gr.Slider(10, 500, value=300, step=10, label="Max Det")
                    with gr.Row():
                        vid_stride = gr.Slider(1, 30, value=2, step=1, label="Frame Stride (every N frames)")
                        vid_fps = gr.Number(value=0, label="Output FPS (0 = auto)")
                        vid_max_frames = gr.Slider(30, 3000, value=300, step=30, label="Max Processed Frames")
                    vid_track = gr.Checkbox(value=False, label="Enable ByteTrack Unique-ID Counting (Conveyor/Panning)")
                    vid_filter = gr.Radio(filter_modes, value="All 10 Flower Classes", label="Class Filter")
                    vid_custom_cls = gr.CheckboxGroup(active_class_names, value=active_class_names, label="Custom Classes (ID 1..10)")
                    with gr.Accordion("ROI Zone (%) & Overlay", open=False):
                        with gr.Row():
                            vid_xmin = gr.Slider(0, 100, value=0, step=1, label="ROI Xmin %")
                            vid_xmax = gr.Slider(0, 100, value=100, step=1, label="ROI Xmax %")
                        with gr.Row():
                            vid_ymin = gr.Slider(0, 100, value=0, step=1, label="ROI Ymin %")
                            vid_ymax = gr.Slider(0, 100, value=100, step=1, label="ROI Ymax %")
                        with gr.Row():
                            vid_box = gr.Checkbox(value=True, label="Boxes")
                            vid_dot = gr.Checkbox(value=False, label="Center Dots")
                            vid_lbl = gr.Checkbox(value=True, label="Labels")
                    vid_run_btn = gr.Button("Process Video / Stream", variant="primary")

                with gr.Column(scale=2):
                    vid_out = gr.Video(label="Annotated Output Video (MP4)")
                    vid_chart = gr.Image(label="Flower Count Over Time")
                    vid_md = gr.Markdown()
                    vid_csv = gr.File(label="Download Per-Frame 10-Class CSV")

            vid_run_btn.click(
                fn=_run_video,
                inputs=[
                    vid_in, vid_url, vid_model_dd, vid_custom_w, vid_conf, vid_iou, vid_size,
                    vid_max_det, vid_stride, vid_fps, vid_max_frames, vid_track, vid_filter,
                    vid_custom_cls, vid_xmin, vid_ymin, vid_xmax, vid_ymax, vid_box, vid_dot, vid_lbl,
                ],
                outputs=[vid_out, vid_chart, vid_csv, vid_md],
            )

        # ---- TAB 4: Live Camera (ZW LRCP FHD / Webcam) ----
        with gr.Tab("4. Live Camera (ZW LRCP FHD / Webcam)"):
            with gr.Row():
                with gr.Column(scale=1):
                    cam_model_dd = gr.Dropdown(choices=model_choices, value=default_model, label="Model Version")
                    cam_custom_w = gr.File(label="Or Upload Custom Weight", type="filepath")
                    cam_conf = gr.Slider(0.05, 0.95, value=0.25, step=0.01, label="Confidence")
                    cam_iou = gr.Slider(0.10, 0.95, value=0.50, step=0.01, label="IoU")
                    cam_size = gr.Dropdown([640, 960], value=640, label="Image Size")
                    cam_hailo_sim = gr.Checkbox(value=False, label="Simulate Hailo-10H INT8/INT4 Offset (-0.05)")
                    cam_filter = gr.Radio(["All 10 Flower Classes", "Good Only (*_good)", "Bad Only (*_bad)"], value="All 10 Flower Classes", label="Class Filter")
                    with gr.Accordion("ROI Zone (%)", open=False):
                        with gr.Row():
                            cam_xmin = gr.Slider(0, 100, value=0, step=1, label="Xmin %")
                            cam_xmax = gr.Slider(0, 100, value=100, step=1, label="Xmax %")
                        with gr.Row():
                            cam_ymin = gr.Slider(0, 100, value=0, step=1, label="Ymin %")
                            cam_ymax = gr.Slider(0, 100, value=100, step=1, label="Ymax %")
                    cam_send_btn = gr.Button("ส่งผลเฟรมล่าสุดไปที่ API (Send Latest to API)", variant="primary")
                    cam_api_status = gr.Markdown()
                    cam_log_csv = gr.File(visible=False)

                with gr.Column(scale=2):
                    with gr.Row():
                        cam_in = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Live ZW LRCP FHD / Webcam Input")
                        cam_out = gr.Image(type="numpy", label="Live Flower Detection Output")
                    cam_status = gr.Markdown("เปิดกล้องเพื่อเริ่มตรวจนับและเช็ก Focus Sharpness แบบเรียลไทม์")

            cam_in.stream(
                fn=_run_webcam_frame,
                inputs=[
                    cam_in, cam_model_dd, cam_custom_w, cam_conf, cam_iou, cam_size,
                    cam_hailo_sim, cam_filter, cam_xmin, cam_ymin, cam_xmax, cam_ymax, api_state,
                ],
                outputs=[cam_out, cam_status, latest_cam_payload],
                stream_every=0.2,
                time_limit=120,
            )
            cam_send_btn.click(
                fn=_dispatch_latest_payload,
                inputs=[latest_cam_payload, api_state],
                outputs=[cam_api_status, cam_log_csv],
            )

        # ---- TAB 5: 3-Model Side-by-Side Comparison ----
        with gr.Tab("5. Compare 3 Versions (YOLOv8 vs YOLO11 vs YOLO26)"):
            with gr.Row():
                cmp_m1 = gr.Dropdown(
                    choices=model_choices,
                    value=model_choices[0] if len(model_choices) > 0 else None,
                    label="Model 1 (e.g. YOLOv8)",
                )
                cmp_m2 = gr.Dropdown(
                    choices=model_choices,
                    value=model_choices[1] if len(model_choices) > 1 else default_model,
                    label="Model 2 (e.g. YOLO11)",
                )
                cmp_m3 = gr.Dropdown(
                    choices=model_choices,
                    value=model_choices[2] if len(model_choices) > 2 else default_model,
                    label="Model 3 (e.g. YOLO26)",
                )
            with gr.Row():
                cmp_use_cal = gr.Checkbox(value=True, label="Use Per-Model Calibrated Threshold (`best_count_conf`)")
                cmp_conf = gr.Slider(0.05, 0.95, value=0.25, step=0.01, label="Shared Conf (when unchecked)")
                cmp_iou = gr.Slider(0.10, 0.95, value=0.50, step=0.01, label="IoU")
                cmp_size = gr.Dropdown([640, 960], value=640, label="Image Size")

            cmp_in = gr.Image(type="numpy", label="Upload Test Image for Side-by-Side Comparison")
            cmp_btn = gr.Button("Compare All 3 YOLO Versions", variant="primary")

            with gr.Row():
                cmp_out1 = gr.Image(type="numpy", label="Model 1 Output")
                cmp_out2 = gr.Image(type="numpy", label="Model 2 Output")
                cmp_out3 = gr.Image(type="numpy", label="Model 3 Output")
            cmp_live_df = gr.Dataframe(label="Live Side-by-Side Comparison Metrics (with Good/Bad %)")

            gr.Markdown("### Offline Test-Set Benchmark Scoreboard (`comparison_summary.json`)")
            offline_rows = engine.load_offline_benchmark_rows()
            gr.Dataframe(
                value=pd.DataFrame(offline_rows) if offline_rows else pd.DataFrame(),
                label="Locked Test Split Benchmark (YOLOv8 vs YOLO11 vs YOLO26)",
            )

            cmp_btn.click(
                fn=_run_3model_compare,
                inputs=[cmp_in, cmp_m1, cmp_m2, cmp_m3, cmp_use_cal, cmp_conf, cmp_iou, cmp_size],
                outputs=[cmp_out1, cmp_out2, cmp_out3, cmp_live_df],
            )

        # ---- TAB 6: Settings (Clean Persistent Top Bar + 2 Focused Sub-Tabs) ----
        with gr.Tab("6. Settings (API, LAN & Models)"):
            init_full_bundles_html, init_full_bundle_names = _bundles_html_and_choices()
            with gr.Row(elem_classes=["atflower-settings-topbar"]):
                with gr.Column(scale=6, min_width=0):
                    set_mini_strip = gr.HTML(
                        render_lan_mini_strip_html(models_root_dir, server_port, len(model_choices))
                    )
                set_admin_pin = gr.Textbox(
                    value="",
                    placeholder="Admin PIN (ค่าเริ่มต้น: 0000)",
                    show_label=False,
                    container=False,
                    type="password",
                    scale=2,
                    min_width=160,
                )
                set_telemetry_refresh_btn = gr.Button("รีเฟรช", size="sm", scale=0, min_width=95)

            with gr.Tabs(elem_classes=["atflower-subtabs"]):
                with gr.Tab("แพ็กเกจโมเดล (.zip)"):
                    with gr.Row(elem_classes=["atflower-upload-row"]):
                        set_zip_upload = gr.File(
                            label="อัปโหลดไฟล์ atflower_rpi5_deploy_*.zip จาก Colab Stage 4",
                            file_types=[".zip"],
                            type="filepath",
                            height=76,
                            elem_classes=["atflower-compact-file"],
                            scale=5,
                        )
                        set_zip_install_btn = gr.Button(
                            "ติดตั้งแพ็กเกจ (.zip) & รีเฟรชโมเดล",
                            variant="primary",
                            scale=3,
                        )
                    set_zip_status = gr.Markdown()
                    set_bundles_html = gr.HTML(init_full_bundles_html)
                    with gr.Row(elem_classes=["atflower-delete-row"]):
                        set_del_dd = gr.Dropdown(
                            choices=init_full_bundle_names,
                            value=init_full_bundle_names[0] if init_full_bundle_names else None,
                            label="เลือกแพ็กเกจโมเดลเก่าที่จะลบ",
                            scale=5,
                        )
                        set_del_btn = gr.Button("ลบโมเดลเก่า", variant="stop", scale=3)
                    set_del_confirm = gr.Checkbox(
                        value=False,
                        label="ยืนยันการลบแพ็กเกจที่เลือกอย่างถาวร (ไม่สามารถกู้คืนได้)",
                    )
                    set_del_status = gr.Markdown()

                with gr.Tab("ตั้งค่า API & สุขภาพเครื่อง"):
                    gr.Markdown(
                        f"ค่าที่บันทึกจะถูกเก็บลงไฟล์ Local (`{resolved_settings_path}`, `chmod 600`) และไม่ถูก Commit ขึ้น GitHub"
                    )
                    with gr.Row():
                        set_url = gr.Textbox(
                            value=initial_api_settings.api_url,
                            label="API URL (Endpoint ปลายทาง)",
                            placeholder="https://api.example.com/v1/flower-inspections หรือ http://192.168.1.100:8000/api/counts",
                            scale=5,
                        )
                        set_method = gr.Dropdown(["POST", "PUT"], value=initial_api_settings.http_method, label="Method", scale=1)
                        set_timeout = gr.Number(value=initial_api_settings.timeout_sec, label="Timeout (s)", scale=1)
                    with gr.Row():
                        set_hname = gr.Textbox(
                            value=initial_api_settings.auth_header_name,
                            label="Auth Header Name (เช่น Authorization หรือ X-API-Key)",
                            scale=2,
                        )
                        set_hval = gr.Textbox(
                            value=initial_api_settings.auth_header_value,
                            label="Auth Header Value / API Key (ซ่อนรหัส)",
                            type="password",
                            scale=3,
                        )
                        set_dev = gr.Textbox(value=initial_api_settings.device_id, label="Device ID", scale=2)
                    with gr.Row(elem_classes=["atflower-upload-row"]):
                        set_new_pin = gr.Textbox(
                            value=initial_api_settings.admin_pin,
                            label="ตั้ง/เปลี่ยน Admin PIN (เว้นว่าง = ปิดล็อก)",
                            type="password",
                            scale=3,
                        )
                        set_zero = gr.Checkbox(
                            value=initial_api_settings.include_zero_classes,
                            label="ส่งครบทั้ง 10 คลาส (รวมคลาสที่นับได้ 0)",
                            scale=2,
                        )
                    with gr.Row():
                        set_save_btn = gr.Button("บันทึกการตั้งค่า (Save Settings)", variant="primary")
                        set_test_btn = gr.Button("ทดสอบการเชื่อมต่อ API (Test Send)", variant="secondary")
                    set_status = gr.Markdown()
                    set_telemetry_html = gr.HTML(
                        render_lan_telemetry_html(models_root_dir, server_port, len(model_choices))
                    )

            def _full_install_zip(
                zip_filepath: str | None,
                entered_pin: str,
                current_model: str | None,
                settings_dict: dict[str, Any] | None,
            ) -> tuple[Any, Any, Any, Any, Any, Any, Any, float, str, Any, str, str, str]:
                dd_upd, new_conf, _hw, _strip, b_html, del_upd, mini_html, tel_html, msg = _install_zip_bundle_handler(
                    zip_filepath, entered_pin, current_model, settings_dict
                )
                choices = engine.list_model_labels(include_non_runnable=False)
                m1 = choices[0] if len(choices) > 0 else None
                m2 = choices[1] if len(choices) > 1 else m1
                m3 = choices[2] if len(choices) > 2 else m1
                return (
                    dd_upd,
                    dd_upd,
                    dd_upd,
                    dd_upd,
                    gr.update(choices=choices, value=m1),
                    gr.update(choices=choices, value=m2),
                    gr.update(choices=choices, value=m3),
                    new_conf,
                    b_html,
                    del_upd,
                    mini_html,
                    tel_html,
                    msg,
                )

            def _full_delete_bundle(
                bundle_name: str | None,
                confirm_delete: bool,
                entered_pin: str,
                current_model: str | None,
                settings_dict: dict[str, Any] | None,
            ) -> tuple[Any, Any, Any, Any, Any, Any, Any, float, str, Any, bool, str, str, str]:
                dd_upd, new_conf, _hw, _strip, b_html, del_upd, c_val, mini_html, tel_html, msg = _delete_bundle_handler(
                    bundle_name, confirm_delete, entered_pin, current_model, settings_dict
                )
                choices = engine.list_model_labels(include_non_runnable=False)
                m1 = choices[0] if len(choices) > 0 else None
                m2 = choices[1] if len(choices) > 1 else m1
                m3 = choices[2] if len(choices) > 2 else m1
                return (
                    dd_upd,
                    dd_upd,
                    dd_upd,
                    dd_upd,
                    gr.update(choices=choices, value=m1),
                    gr.update(choices=choices, value=m2),
                    gr.update(choices=choices, value=m3),
                    new_conf,
                    b_html,
                    del_upd,
                    c_val,
                    mini_html,
                    tel_html,
                    msg,
                )

            set_telemetry_refresh_btn.click(
                fn=_refresh_lan_telemetry_handler,
                inputs=[],
                outputs=[set_mini_strip, set_telemetry_html, set_bundles_html, set_del_dd],
            )
            set_zip_install_btn.click(
                fn=_full_install_zip,
                inputs=[set_zip_upload, set_admin_pin, ins_model_dd, api_state],
                outputs=[
                    ins_model_dd,
                    img_model_dd,
                    vid_model_dd,
                    cam_model_dd,
                    cmp_m1,
                    cmp_m2,
                    cmp_m3,
                    ins_conf,
                    set_bundles_html,
                    set_del_dd,
                    set_mini_strip,
                    set_telemetry_html,
                    set_zip_status,
                ],
            )
            set_del_btn.click(
                fn=_full_delete_bundle,
                inputs=[set_del_dd, set_del_confirm, set_admin_pin, ins_model_dd, api_state],
                outputs=[
                    ins_model_dd,
                    img_model_dd,
                    vid_model_dd,
                    cam_model_dd,
                    cmp_m1,
                    cmp_m2,
                    cmp_m3,
                    ins_conf,
                    set_bundles_html,
                    set_del_dd,
                    set_del_confirm,
                    set_mini_strip,
                    set_telemetry_html,
                    set_del_status,
                ],
            )
            set_save_btn.click(
                fn=_save_settings_handler,
                inputs=[set_url, set_method, set_hname, set_hval, set_timeout, set_dev, set_zero, set_new_pin, set_admin_pin, api_state],
                outputs=[api_state, set_status],
            )
            set_test_btn.click(
                fn=_test_api_handler,
                inputs=[set_url, set_method, set_hname, set_hval, set_timeout, set_dev, set_zero, set_new_pin, set_admin_pin, api_state],
                outputs=[api_state, set_status],
            )

    return demo


def launch_gradio_ui(
    classes_file: Path,
    runs_dir: Path | None = None,
    exports_dir: Path | None = None,
    reports_dir: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 7860,
    share: bool = False,
    ui_mode: Literal["full_inspector", "kiosk_7inch"] = "full_inspector",
    api_settings_path: Path | None = None,
    dispatch_log_dir: Path | None = None,
    default_api_url: str = "",
    default_api_auth_value: str = "",
    default_device_id: str = "rpi5-aihat2-station01",
    focus_threshold: float = 120.0,
) -> None:
    engine = ATFlowerInferenceEngine(
        classes_file=classes_file,
        runs_dir=runs_dir,
        exports_dir=exports_dir,
        reports_dir=reports_dir,
    )
    demo = build_gradio_app(
        engine=engine,
        ui_mode=ui_mode,
        api_settings_path=api_settings_path,
        dispatch_log_dir=dispatch_log_dir,
        default_api_url=default_api_url,
        default_api_auth_value=default_api_auth_value,
        default_device_id=default_device_id,
        focus_threshold=focus_threshold,
        server_port=port,
    )
    demo.launch(
        server_name=host,
        server_port=port,
        share=share,
        max_file_size="2gb",
        head=_FORCE_DARK_HEAD if ui_mode == "kiosk_7inch" else None,
    )
