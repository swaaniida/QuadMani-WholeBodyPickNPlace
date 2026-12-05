#!/usr/bin/env python3
"""Create time-aligned side-by-side comparisons of loaded and AS2 trial videos."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


CONDITIONS = (
    ("forward_0p8", "flat", "forward_0p8.mp4"),
    ("forward_2p0", "flat_limits", "forward_2p0.mp4"),
    ("push_lateral_0p5", "flat", "push_lateral_0p5.mp4"),
    ("fast_diagonal", "flat_limits", "fast_diagonal.mp4"),
)
HEADER_H = 64


def find_video(root: Path, condition_dir: str, filename: str) -> Path:
    candidates = [root / condition_dir / filename, root / filename]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find {filename}; checked " + ", ".join(str(p) for p in candidates)
    )


def read_video(path: Path) -> Tuple[List[np.ndarray], float, Tuple[int, int]]:
    reader = imageio.get_reader(str(path), format="ffmpeg")
    try:
        meta = reader.get_meta_data()
        fps = float(meta.get("fps") or 0)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid/missing FPS metadata in {path}: {fps}")
        frames = [np.asarray(frame)[..., :3].copy() for frame in reader]
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"No frames decoded from {path}")
    h, w = frames[0].shape[:2]
    for i, frame in enumerate(frames):
        if frame.shape[:2] != (h, w):
            raise ValueError(f"Inconsistent frame resolution in {path} at frame {i}")
    return frames, fps, (w, h)


def load_trial_metadata(video_path: Path, condition: str) -> Optional[dict]:
    """Read trial-zero metrics only from the directory containing this exact video."""
    safe = re.compile(r"[^a-z0-9]+")
    target = safe.sub("", condition.lower())
    csv_path = video_path.parent / "trials.csv"
    if csv_path.parent.resolve() != video_path.parent.resolve():
        raise AssertionError(f"Trial CSV is not colocated with source video: {csv_path} vs {video_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Expected trial metadata beside source video: {csv_path}")
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    row = next((r for r in rows
                if safe.sub("", (r.get("case") or "").lower()) == target
                and str(r.get("trial", "")) == "0"), None)
    if row is None:
        raise ValueError(f"No trial=0 row for {condition} in source video sibling CSV {csv_path}")
    try:
        rmse = float(row.get("velocity_xy_rmse_mps", ""))
        if not math.isfinite(rmse):
            rmse = None
    except (TypeError, ValueError):
        rmse = None
    reason = row.get("failure_reason", "").strip()
    return {
        "csv": str(csv_path.resolve()),
        "trial": 0,
        "survived": str(row.get("survived", "")).lower() == "true",
        "velocity_xy_rmse_mps": rmse,
        "failure_reason": reason or None,
    }


def physics_time_origin(root: Path, condition_dir: str) -> float:
    """Read the rendered first-frame time from a nearby evaluation config, if present."""
    candidates = [root / condition_dir / "config.json", root / "config.json"]
    candidates.extend(root.rglob("config.json"))
    seen = set()
    for path in candidates:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
            dt = float(config["step_dt"])
            if math.isfinite(dt) and dt >= 0:
                return dt
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            continue
    return 0.0


def fit_frame(frame: np.ndarray, size: Tuple[int, int]) -> Image.Image:
    image = Image.fromarray(frame)
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (24, 27, 32))
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def sample_video(path: Path, count: int = 4) -> List[np.ndarray]:
    """Read evenly spaced frames from an existing comparison MP4."""
    reader = imageio.get_reader(str(path), format="ffmpeg")
    try:
        frame_count = reader.count_frames()
        if frame_count < 1:
            raise ValueError(f"No frames in {path}")
        indices = np.linspace(0, frame_count - 1, count, dtype=int)
        return [np.asarray(reader.get_data(int(i)))[..., :3].copy() for i in indices]
    finally:
        reader.close()


def save_contact_sheet(output: Path, condition_samples: List[Tuple[str, List[np.ndarray]]]) -> Path:
    thumb_w, thumb_h = 640, 212
    gap, row_label_h = 8, 22
    row_h = row_label_h + thumb_h
    sheet = Image.new("RGB", (4 * thumb_w + 5 * gap,
                              len(condition_samples) * (row_h + gap) + 38), (35, 38, 44))
    draw = ImageDraw.Draw(sheet)
    draw.text((gap, 5), "Loaded robot vs AS2 | each robot uses its own policy",
              fill="white", font=font(20))
    for row, (condition, frames) in enumerate(condition_samples):
        y = 34 + gap + row * (row_h + gap)
        draw.text((gap, y), condition, fill="white", font=font(16))
        for col, frame in enumerate(frames):
            thumb = Image.fromarray(frame)
            thumb.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            sheet.paste(thumb, (gap + col * (thumb_w + gap), y + row_label_h))
    path = output / "comparison_contact_sheet.jpg"
    sheet.save(path, quality=90)
    return path


def font(size: int = 18) -> ImageFont.ImageFont:
    candidates = (
        Path(__file__).resolve().parents[1]
        / ".cache/gui-sysroot/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("DejaVuSans.ttf"),
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(str(candidate), size)
        except OSError:
            continue
    return ImageFont.load_default()


def outcome_label(metadata: Optional[dict]) -> str:
    if not metadata:
        return "Trial metadata unavailable"
    trial = metadata.get("trial")
    label = f"trial {trial}: " if trial is not None else ""
    status = "SURVIVED" if metadata["survived"] else "FAILED"
    rmse = metadata["velocity_xy_rmse_mps"]
    tracking = f"XY velocity RMSE {rmse:.3f} m/s" if rmse is not None else "RMSE unavailable"
    reason = metadata["failure_reason"]
    return f"{label}{status} | {tracking}" + (f" | {reason}" if reason else "")


def compose(loaded_frame: np.ndarray, as2_frame: np.ndarray, condition: str,
            time_s: float, loaded_frozen: bool, as2_frozen: bool,
            loaded_meta: Optional[dict], as2_meta: Optional[dict]) -> np.ndarray:
    h, w = loaded_frame.shape[:2]
    left, right = fit_frame(loaded_frame, (w, h)), fit_frame(as2_frame, (w, h))
    canvas = Image.new("RGB", (w * 2, h + HEADER_H), (18, 21, 26))
    draw = ImageDraw.Draw(canvas)
    f = font()
    draw.text((12, 5), f"{condition} | t={time_s:.2f}s", fill="white", font=f)
    draw.text((12, 30), "Loaded robot (own policy)" + (" | FROZEN after video end" if loaded_frozen else ""),
              fill="#8ecbff", font=f)
    draw.text((w + 12, 30), "AS2 (own policy)" + (" | FROZEN after video end" if as2_frozen else ""),
              fill="#a7f0a5", font=f)
    canvas.paste(left, (0, HEADER_H))
    canvas.paste(right, (w, HEADER_H))
    # Outcome and tracking are distinct: surviving does not imply accurate tracking.
    draw.text((12, HEADER_H + h - 25), outcome_label(loaded_meta), fill="#d9e9f5", font=font(13),
              stroke_width=2, stroke_fill="#111111")
    draw.text((w + 12, HEADER_H + h - 25), outcome_label(as2_meta), fill="#e3f2df", font=font(13),
              stroke_width=2, stroke_fill="#111111")
    return np.asarray(canvas)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loaded", type=Path, help="Loaded robot stability report root")
    parser.add_argument("--as2", type=Path, help="AS2 stability report root")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--contact-sheet-only", action="store_true",
                        help="Rebuild only the contact sheet from existing comparison MP4s")
    args = parser.parse_args()

    if args.contact_sheet_only:
        if not args.output.is_dir():
            parser.error("--contact-sheet-only requires an existing --output directory")
        samples = [(condition, sample_video(args.output / f"compare_{condition}.mp4"))
                   for condition, _, _ in CONDITIONS]
        path = save_contact_sheet(args.output, samples)
        print(f"Rebuilt contact sheet only: {path}")
        return

    if args.loaded is None or args.as2 is None or not args.loaded.is_dir() or not args.as2.is_dir():
        parser.error("--loaded and --as2 must point to existing report directories")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"loaded_root": str(args.loaded.resolve()), "as2_root": str(args.as2.resolve()),
                "comparisons": []}
    sheet_images: List[Tuple[str, List[np.ndarray]]] = []

    for condition, subdir, filename in CONDITIONS:
        loaded_path = find_video(args.loaded, subdir, filename)
        as2_path = find_video(args.as2, subdir, filename)
        lf, lfps, lsize = read_video(loaded_path)
        af, afps, asize = read_video(as2_path)
        if lsize != asize:
            raise ValueError(f"{condition}: source resolutions differ: loaded={lsize}, AS2={asize}")
        if not math.isclose(lfps, afps, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(f"{condition}: source FPS differs: loaded={lfps}, AS2={afps}")
        l_origin = physics_time_origin(args.loaded, subdir)
        a_origin = physics_time_origin(args.as2, subdir)
        if not math.isclose(l_origin, a_origin, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"{condition}: source physical time origins differ: loaded={l_origin}s, AS2={a_origin}s")
        ldur, adur = (len(lf) - 1) / lfps, (len(af) - 1) / afps
        out_fps = min(lfps, afps)
        out_duration = max(ldur, adur)
        out_frames = int(math.floor(out_duration * out_fps + 1e-8)) + 1
        lm = load_trial_metadata(loaded_path, condition)
        am = load_trial_metadata(as2_path, condition)
        output_path = args.output / f"compare_{condition}.mp4"
        writer = imageio.get_writer(str(output_path), format="ffmpeg", fps=out_fps,
                                    codec="libx264", quality=8, macro_block_size=1,
                                    pixelformat="yuv420p")
        samples: List[np.ndarray] = []
        sample_indices = set(np.linspace(0, out_frames - 1, 4, dtype=int).tolist())
        try:
            for i in range(out_frames):
                t = i / out_fps
                li = min(int(round(t * lfps)), len(lf) - 1)
                ai = min(int(round(t * afps)), len(af) - 1)
                frame = compose(lf[li], af[ai], condition, l_origin + t, t > ldur + 1e-8,
                                t > adur + 1e-8, lm, am)
                writer.append_data(frame)
                if i in sample_indices:
                    samples.append(frame)
        finally:
            writer.close()
        sheet_images.append((condition, samples))
        manifest["comparisons"].append({
            "condition": condition,
            "loaded_video": str(loaded_path.resolve()), "as2_video": str(as2_path.resolve()),
            "output_video": str(output_path.resolve()),
            "loaded": {"frames": len(lf), "fps": lfps, "duration_s": ldur,
                       "resolution_wh": list(lsize), "physics_time_origin_s": l_origin,
                       "trial": lm},
            "as2": {"frames": len(af), "fps": afps, "duration_s": adur,
                    "resolution_wh": list(asize), "physics_time_origin_s": a_origin,
                    "trial": am},
            "output": {"frames": out_frames, "fps": out_fps, "duration_s": (out_frames - 1) / out_fps,
                       "resolution_wh": [lsize[0] * 2, lsize[1] + HEADER_H]},
            "synchronization": {"video_timestamp_origin_s": 0,
                                "physics_time_origin_s": l_origin,
                                "sampling": "nearest source frame at each output timestamp",
                                "duration_difference_s": abs(ldur - adur),
                                "shorter_video_padded_by_freezing_last_frame": abs(ldur - adur) > 1e-8,
                                "loaded_source_resolution_wh": list(lsize),
                                "as2_source_resolution_wh": list(asize)},
        })

    sheet_path = save_contact_sheet(args.output, sheet_images)
    manifest["contact_sheet"] = str(sheet_path.resolve())
    manifest_path = args.output / "media_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(CONDITIONS)} comparison videos, contact sheet, and {manifest_path}")


if __name__ == "__main__":
    main()
