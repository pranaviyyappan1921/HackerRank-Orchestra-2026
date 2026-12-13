"""Multimodal media analyzer (images, carousels, and timestamped video keyframes) via Ollama VLM."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from llm_client import DEFAULT_VLM_MODEL, OllamaClient, UsageTracker


REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = REPO_ROOT / "dataset"
CACHE_PATH = Path(__file__).resolve().parent / "cache" / "media_catalog.json"


def _fmt_ts(ms: int) -> str:
    s = ms / 1000.0
    mins = int(s // 60)
    rem = s - mins * 60
    if abs(rem - round(rem)) < 0.05:
        return f"{mins:02d}:{int(round(rem)):02d}"
    return f"{mins:02d}:{rem:04.1f}"


def _probe_duration_ms(video_path: Path) -> int:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return max(1000, int(float(out) * 1000))
    except Exception:
        return 15000


def _resize_image(src: Path, dst: Path, max_side: int = 448) -> Path:
    with Image.open(src) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = min(1.0, max_side / max(w, h))
        if scale < 1.0:
            im = im.resize((max(28, int(w * scale)), max(28, int(h * scale))), Image.Resampling.LANCZOS)
        im.save(dst, format="JPEG", quality=88)
    return dst


def _build_video_contact_sheet(
    video_path: Path,
    segment_bounds_ms: list[tuple[int, int]],
    out_path: Path,
) -> list[int]:
    """Extract timestamped keyframes from an MP4 video and assemble a labeled contact sheet."""
    dur_ms = _probe_duration_ms(video_path)
    timestamps: set[int] = {500, min(2000, dur_ms - 200), min(4500, dur_ms - 200), max(500, dur_ms // 2), max(500, dur_ms - 1000)}
    for s_ms, e_ms in segment_bounds_ms:
        timestamps.add(max(0, min(dur_ms - 100, s_ms + 300)))
        timestamps.add(max(0, min(dur_ms - 100, (s_ms + e_ms) // 2)))
    chosen = sorted(timestamps)
    if len(chosen) > 6:
        step = len(chosen) / 6.0
        chosen = [chosen[int(i * step)] for i in range(6)]

    tiles: list[tuple[int, Image.Image]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx, ts_ms in enumerate(chosen):
            frame_file = tmp_dir / f"f_{idx}.jpg"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    f"{ts_ms / 1000.0:.2f}",
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-q:v",
                    "3",
                    str(frame_file),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if frame_file.exists():
                with Image.open(frame_file) as im:
                    im = im.convert("RGB")
                    im.thumbnail((224, 224), Image.Resampling.LANCZOS)
                    draw = ImageDraw.Draw(im)
                    label = _fmt_ts(ts_ms)
                    draw.rectangle([2, 2, 74, 22], fill=(0, 0, 0))
                    draw.text((5, 5), label, fill=(255, 255, 0))
                    tiles.append((ts_ms, im.copy()))

    if not tiles:
        return []

    cols = min(3, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    tw = max(im.width for _, im in tiles)
    th = max(im.height for _, im in tiles)
    sheet = Image.new("RGB", (cols * tw, rows * th), (20, 20, 20))
    for i, (_, im) in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(im, (c * tw, r * th))
    sheet.save(out_path, format="JPEG", quality=85)
    return [ts for ts, _ in tiles]


def load_media_catalog() -> dict[str, Any]:
    if CACHE_PATH.exists():
        try:
            return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_media_catalog(catalog: dict[str, Any]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")


def _is_degenerate_vlm_output(text: str) -> bool:
    t = (text or "").strip()
    if len(t) < 15:
        return True
    if "@@@@" in t or len(set(t)) < 12:
        return True
    return False


def analyze_media_entry(
    client: OllamaClient,
    model: str,
    media_path_raw: str,
    segment_bounds_ms: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Inspect a single media path (image, newline-separated carousel, or video) via Ollama VLM."""
    paths = [p.strip() for p in (media_path_raw or "").splitlines() if p.strip()]
    if not paths:
        return {"media_type": "text_only", "summary": "Text-only ad with no attached image or video."}

    first = DATASET_DIR / paths[0]
    if first.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            selected = paths[:3] if len(paths) <= 3 else [paths[0], paths[len(paths) // 2], paths[-1]]
            desc = ""
            usage: dict[str, Any] = {}
            for max_side, temp in [(360, 0.15), (280, 0.25)]:
                # Merge carousel slides into a single contact sheet so only 1 image is passed per VLM call
                tiles: list[Image.Image] = []
                for rel in selected:
                    src = DATASET_DIR / rel
                    if src.exists():
                        with Image.open(src) as im:
                            im = im.convert("RGB")
                            tile_sz = max_side if len(selected) == 1 else max(180, max_side // 2 + 40)
                            im.thumbnail((tile_sz, tile_sz), Image.Resampling.LANCZOS)
                            tiles.append(im.copy())
                if not tiles:
                    return {"media_type": "image", "error": "file_not_found", "summary": "Media file missing."}
                img_file = tmp_dir / f"img_{max_side}.jpg"
                if len(tiles) == 1:
                    tiles[0].save(img_file, format="JPEG", quality=88)
                else:
                    cols = len(tiles)
                    tw = max(t.width for t in tiles)
                    th = max(t.height for t in tiles)
                    sheet = Image.new("RGB", (cols * tw, th), (20, 20, 20))
                    for i, t in enumerate(tiles):
                        sheet.paste(t, (i * tw, 0))
                    sheet.thumbnail((420, 420), Image.Resampling.LANCZOS)
                    sheet.save(img_file, format="JPEG", quality=88)
                prompt = (
                    f"You are inspecting an advertisement creative ({len(paths)} image slide(s)). "
                    "Describe concretely and concisely in 3-5 sentences: "
                    "(1) main product/subject, exact counts (e.g., 1 cup vs 2 cups, 4 phones), people/actions, and background setting; "
                    "(2) ALL visible on-screen text, prices, offers, badges, or CTAs verbatim; "
                    "(3) the language of any text shown in the image."
                )
                desc, usage = client.analyze_image(model, [img_file], prompt, temperature=temp, keep_alive=0)
                if not _is_degenerate_vlm_output(desc):
                    break
            return {
                "media_type": "carousel" if len(paths) > 1 else "image",
                "slide_count": len(paths),
                "summary": desc,
                "usage": usage,
            }

    if first.suffix.lower() == ".mp4":
        if not first.exists():
            return {"media_type": "video", "error": "file_not_found", "summary": "Video file missing."}
        dur_ms = _probe_duration_ms(first)
        bounds = segment_bounds_ms or []
        with tempfile.TemporaryDirectory() as tmp:
            sheet_path = Path(tmp) / "sheet.jpg"
            sampled_ts = _build_video_contact_sheet(first, bounds, sheet_path)
            if not sheet_path.exists():
                return {"media_type": "video", "duration_ms": dur_ms, "summary": "Could not extract keyframes."}
            ts_labels = ", ".join(_fmt_ts(t) for t in sampled_ts)
            prompt = (
                f"You are inspecting a timestamped storyboard contact sheet of a {dur_ms / 1000.0:.1f}s video ad. "
                f"Frames are ordered left-to-right, top-to-bottom at timestamps: {ts_labels}. "
                "Describe scene-by-scene with timestamps: "
                "(1) what opens the video at 00:00-00:02; "
                "(2) where product demos, UI/app screens, selectors, prices, or offers appear with exact timestamp; "
                "(3) ALL visible on-screen text/captions/CTAs and their language."
            )
            desc, usage = client.analyze_image(model, [sheet_path], prompt, temperature=0.15, keep_alive=0)
            if _is_degenerate_vlm_output(desc):
                small_sheet = Path(tmp) / "sheet_small.jpg"
                _resize_image(sheet_path, small_sheet, max_side=280)
                desc, usage = client.analyze_image(model, [small_sheet], prompt, temperature=0.25, keep_alive=0)
            return {
                "media_type": "video",
                "duration_ms": dur_ms,
                "sampled_timestamps": [_fmt_ts(t) for t in sampled_ts],
                "summary": desc,
                "usage": usage,
            }

    return {"media_type": "other", "summary": f"Unsupported media extension for {paths[0]}"}


def build_media_catalog(
    model: str = DEFAULT_VLM_MODEL,
    force: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Analyze all unique media paths in ads.sqlite and cache the results."""
    catalog = {} if force else load_media_catalog()
    con_ads = sqlite3.connect(f"file:{DATASET_DIR / 'ads.sqlite'}?mode=ro", uri=True)
    con_del = sqlite3.connect(f"file:{DATASET_DIR / 'delivery_report.sqlite'}?mode=ro", uri=True)
    con_vsm = sqlite3.connect(f"file:{DATASET_DIR / 'video_segment_metrics.sqlite'}?mode=ro", uri=True)

    ad_rows = con_ads.execute("SELECT ad_id, media_path FROM ads WHERE media_path IS NOT NULL AND media_path != ''").fetchall()
    media_to_ads: dict[str, list[str]] = {}
    for ad_id, mp in ad_rows:
        media_to_ads.setdefault(mp, []).append(ad_id)

    # Collect known video_segment_metrics bounds per media_path so keyframes align with tracked segments
    media_segments: dict[str, list[tuple[int, int]]] = {}
    for mp, ad_ids in media_to_ads.items():
        if mp.endswith(".mp4"):
            q = f"SELECT delivery_id FROM delivery_report WHERE ad_id IN ({','.join('?' * len(ad_ids))})"
            dids = [r[0] for r in con_del.execute(q, ad_ids).fetchall()]
            if dids:
                q2 = f"SELECT DISTINCT segment_start_ms, segment_end_ms FROM video_segment_metrics WHERE delivery_id IN ({','.join('?' * len(dids))})"
                media_segments[mp] = [(int(s), int(e)) for s, e in con_vsm.execute(q2, dids).fetchall()]

    tracker = UsageTracker()
    client = OllamaClient(tracker=tracker)
    avail = client.list_models()
    if model not in avail and not any(m.startswith(model) for m in avail):
        raise RuntimeError(f"VLM model '{model}' is not available in Ollama yet. Available: {avail}")

    pending = [mp for mp in sorted(media_to_ads.keys()) if mp not in catalog]
    if limit is not None:
        pending = pending[:limit]
    print(f"Media catalog: {len(catalog)} cached, {len(pending)} to analyze with {model}", flush=True)

    try:
        for idx, mp in enumerate(pending, 1):
            info = analyze_media_entry(client, model, mp, media_segments.get(mp))
            info["ad_ids"] = media_to_ads[mp]
            catalog[mp] = info
            save_media_catalog(catalog)
            tracker.increment_requests(1)
            tracker.save(CACHE_PATH.parent / "vlm_usage.json")
            print(f"[{idx}/{len(pending)}] Analyzed {mp.splitlines()[0]} ({info.get('media_type')})", flush=True)
    finally:
        tracker.save(CACHE_PATH.parent / "vlm_usage.json")
        client.close()

    return catalog


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze creative media assets with Ollama VLM.")
    parser.add_argument("--model", default=DEFAULT_VLM_MODEL)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    build_media_catalog(model=args.model, force=args.force, limit=args.limit)
