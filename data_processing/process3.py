"""
make_dataset.py
---------------
Builds a binary video-clip dataset from monkey observation videos + BORIS Excel logs.

Classes:
  0 = Mutual ventral contact (MVC)
  1 = Everything else

Strategy:
  1. Read the Excel to get the two coding windows (First/Last 5 mins of coding).
  2. Read the Excel to get all MVC intervals (State start -> State stop).
  3. Tile the coding windows into fixed TILE_DURATION_S clips (no overlaps, no gaps).
  4. Label each tile: class 0 if it overlaps any MVC interval, else class 1.
  5. Organise into train / val / test splits.

This single-pass tiling guarantees no duplicate footage across clips.
"""

import os
import shutil
import traceback
from datetime import datetime
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from moviepy.video.io.ffmpeg_tools import ffmpeg_extract_subclip

# ─────────────────────────────────────────────
# GLOBAL KNOBS — edit these to tune behaviour
# ─────────────────────────────────────────────

# Root directory containing paired video (.mp4) + Excel (.xlsx) files
ROOT_DIR = "../backup/monkey_data"

# Where clips are saved
CLIPS_DIR = "clips"

# Text file listing every clip and its label
LABELS_FILE = "labels.txt"

# Length of each tiled clip in seconds
TILE_DURATION_S = 5

# A tile shorter than this (e.g. the tail of a coding window) is discarded
TILE_MIN_DURATION_S = 3

# Class IDs
CLASS_MVC   = 0
CLASS_OTHER = 1

# Behavior name that defines class 0
MVC_LABEL = "Mutual ventral contact"

# Coding-window marker names (State start/stop pairs define the windows to tile)
CODING_MARKERS = {"First 5 mins of coding", "Last 5 mins of coding"}

# MVC overlap threshold: a tile is labelled class 0 if at least this many
# seconds of it overlap with an MVC interval.
# Set to 0.0 to label class 0 on any overlap at all.
MVC_OVERLAP_THRESHOLD_S = 1.0

# Train / val / test split ratios (test gets the remainder)
SPLIT_TRAIN = 0.85
SPLIT_VAL   = 0.10

# Output directory for the final organised dataset
PROCESSED_DIR = "monkey_data_processed_nosort"

# Log file — errors and warnings are appended here throughout the run
LOG_FILE = "log.txt"

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────

def log_error(message: str, context: str = "", exc: Exception = None):
    """Append a timestamped error/warning entry to LOG_FILE and print it."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "=" * 70,
        f"[{timestamp}]",
        f"  CONTEXT : {context}" if context else "  CONTEXT : (none)",
        f"  MESSAGE : {message}",
    ]
    if exc is not None:
        tb = traceback.format_exc()
        lines.append("  TRACEBACK:")
        for tb_line in tb.splitlines():
            lines.append(f"    {tb_line}")
    lines.append("")

    entry = "\n".join(lines) + "\n"
    print(entry, end="")
    with open(LOG_FILE, "a") as f:
        f.write(entry)


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def get_video_excel_pairs(root_dir: str) -> dict:
    """Walk root_dir; return {video_path: excel_path} for each paired folder."""
    pairs = {}
    root = Path(root_dir)
    if not root.exists():
        raise ValueError(f"root_dir '{root_dir}' does not exist.")

    for subdir, _, files in os.walk(root):
        video_file = excel_file = None
        for f in files:
            fp = Path(subdir) / f
            if fp.suffix.lower() == ".mp4" and video_file is None:
                video_file = str(fp.resolve())
            elif fp.suffix.lower() == ".xlsx" and excel_file is None:
                excel_file = str(fp.resolve())
            if video_file and excel_file:
                break
        if video_file and excel_file:
            pairs[video_file] = excel_file
        elif video_file or excel_file:
            missing = "Excel" if not excel_file else "video"
            print(f"  [WARNING] Missing {missing} file in '{subdir}'")
    return pairs


def ensure_numeric_seconds(df: pd.DataFrame) -> pd.DataFrame:
    """Add t_s column (float seconds) from Time_Relative_sf or Time_Relative_hmsf."""
    df = df.copy()
    if "Time_Relative_sf" in df.columns:
        df["t_s"] = pd.to_numeric(df["Time_Relative_sf"], errors="coerce")
    else:
        df["t_s"] = np.nan

    if df["t_s"].isna().all() and "Time_Relative_hmsf" in df.columns:
        df["t_s"] = pd.to_timedelta(df["Time_Relative_hmsf"], errors="coerce").dt.total_seconds()

    return df.dropna(subset=["t_s"]).copy()


def get_coding_windows(df: pd.DataFrame) -> list[tuple[float, float]]:
    """
    Return merged coding windows [(start_s, end_s), ...] from CODING_MARKERS
    State start / State stop pairs.
    """
    marker_rows = df[df["Behavior"].isin(CODING_MARKERS)].copy()
    windows = []
    pending = {}
    for _, row in marker_rows.sort_values("t_s").iterrows():
        beh = row["Behavior"]
        et  = str(row.get("Event_Type", "")).strip().lower()
        t   = float(row["t_s"])
        if et == "state start":
            pending[beh] = t
        elif et == "state stop" and beh in pending:
            windows.append((pending.pop(beh), t))

    windows.sort()
    merged = []
    for s, e in windows:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def get_mvc_intervals(df: pd.DataFrame) -> list[tuple[float, float]]:
    """
    Return merged MVC intervals [(start_s, end_s), ...] from the Excel log.
    Only considers State start / State stop rows for MVC_LABEL.
    """
    mvc_rows = df[df["Behavior"] == MVC_LABEL].copy()
    intervals = []
    pending_start = None

    for _, row in mvc_rows.sort_values("t_s").iterrows():
        et = str(row.get("Event_Type", "")).strip().lower()
        t  = float(row["t_s"])
        if et == "state start":
            pending_start = t
        elif et == "state stop" and pending_start is not None:
            intervals.append((pending_start, t))
            pending_start = None

    if pending_start is not None:
        log_error(
            f"MVC has a State start at {pending_start:.3f}s with no matching State stop.",
            context="get_mvc_intervals",
        )

    intervals.sort()
    merged = []
    for s, e in intervals:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def mvc_overlap_seconds(tile_start: float, tile_end: float,
                        mvc_intervals: list[tuple[float, float]]) -> float:
    """Return total seconds of overlap between [tile_start, tile_end] and MVC intervals."""
    total = 0.0
    for ms, me in mvc_intervals:
        total += max(0.0, min(tile_end, me) - max(tile_start, ms))
    return total


# ─────────────────────────────────────────────
# Step 1: tile coding windows and extract clips
# ─────────────────────────────────────────────

def extract_tiles(vid_excel_pairs: dict) -> list[tuple[str, int]]:
    """
    For each video+excel pair:
      - Parse coding windows and MVC intervals from the Excel.
      - Tile every coding window into TILE_DURATION_S clips.
      - Label each tile 0 (MVC) or 1 (Other) based on MVC overlap.
    Returns list of (clip_filepath, class_id).
    """
    os.makedirs(CLIPS_DIR, exist_ok=True)
    all_clips: list[tuple[str, int]] = []
    clip_count = 0

    for video_path, excel_path in vid_excel_pairs.items():
        video_name = Path(video_path).name
        print(f"\nProcessing: {video_name}")

        # ── read excel ──
        try:
            df = pd.read_excel(excel_path)
        except Exception as e:
            log_error("Could not read Excel file.",
                      context=f"video={video_name}  excel={excel_path}", exc=e)
            continue

        # ── required columns ──
        missing_cols = {"Behavior", "Event_Type"} - set(df.columns)
        if missing_cols:
            log_error(f"Missing required columns: {missing_cols}",
                      context=f"video={video_name}  excel={excel_path}")
            continue

        # ── timestamps ──
        try:
            df = ensure_numeric_seconds(df)
        except Exception as e:
            log_error("Failed to parse timestamps.",
                      context=f"video={video_name}  excel={excel_path}", exc=e)
            continue

        # ── coding windows ──
        coding_windows = get_coding_windows(df)
        if not coding_windows:
            log_error(
                "No coding windows found. 'First 5 mins of coding' / "
                "'Last 5 mins of coding' State start+stop pairs are missing.",
                context=f"video={video_name}  excel={excel_path}",
            )
            continue
        print(f"  Coding windows : {[(round(s,1), round(e,1)) for s,e in coding_windows]}")

        # ── MVC intervals ──
        mvc_intervals = get_mvc_intervals(df)
        print(f"  MVC intervals  : {[(round(s,1), round(e,1)) for s,e in mvc_intervals]}")

        # ── build clip name prefix from path: "r18078/r18078 1 month" → "18078_1_" ──
        video_parts = Path(video_path).parts
        try:
            month_dir   = video_parts[-2]          # e.g. "r18078 1 month"
            subdir_raw  = video_parts[-3]          # e.g. "r18078"
            subdir_code = subdir_raw.lstrip("r")   # "18078"
            month_num   = month_dir.split()[1]     # "1" / "6" / "12"
            clip_prefix = f"{subdir_code}_{month_num}_"
        except (IndexError, ValueError):
            clip_prefix = ""

        # ── tile each coding window ──
        n_mvc = n_other = n_skipped = 0

        for win_start, win_end in coding_windows:
            t = win_start
            while t < win_end:
                tile_start = t
                tile_end   = min(t + TILE_DURATION_S, win_end)
                tile_dur   = tile_end - tile_start

                # Discard tail tiles that are too short
                if tile_dur < TILE_MIN_DURATION_S:
                    n_skipped += 1
                    t = tile_end
                    continue

                # Label based on MVC overlap
                overlap = mvc_overlap_seconds(tile_start, tile_end, mvc_intervals)
                class_id = CLASS_MVC if overlap > MVC_OVERLAP_THRESHOLD_S else CLASS_OTHER

                clip_count += 1
                clip_name = f"{clip_prefix}clip_{clip_count}_class{class_id}.mp4"
                clip_path = os.path.join(CLIPS_DIR, clip_name)

                try:
                    ffmpeg_extract_subclip(
                        video_path,
                        int(tile_start),
                        int(tile_end),
                        targetname=clip_path,
                    )
                    all_clips.append((clip_path, class_id))
                    if class_id == CLASS_MVC:
                        n_mvc += 1
                    else:
                        n_other += 1
                except Exception as e:
                    log_error(
                        "ffmpeg_extract_subclip failed.",
                        context=(
                            f"video={video_name}  clip={clip_name}  "
                            f"tile=[{int(tile_start)}s, {int(tile_end)}s]  class={class_id}"
                        ),
                        exc=e,
                    )
                    clip_count -= 1  # keep numbering clean

                t = tile_end

        print(f"  Tiles — class 0 (MVC): {n_mvc}  |  class 1 (Other): {n_other}"
              f"  |  skipped (too short): {n_skipped}")

    # Write labels file
    with open(LABELS_FILE, "w") as f:
        for cp, cid in all_clips:
            f.write(f"{cp} {cid}\n")

    print(f"\nTotal clips: {len(all_clips)} → written to {LABELS_FILE}")
    return all_clips


# ─────────────────────────────────────────────
# Step 2: train / val / test split
# ─────────────────────────────────────────────

def organise_dataset(all_clips: list[tuple[str, int]]):
    train_dir = os.path.join(PROCESSED_DIR, "train")
    val_dir   = os.path.join(PROCESSED_DIR, "val")
    test_dir  = os.path.join(PROCESSED_DIR, "test")
    for d in [train_dir, val_dir, test_dir]:
        os.makedirs(d, exist_ok=True)

    total     = len(all_clips)
    train_end = ceil(total * SPLIT_TRAIN)
    val_end   = train_end + ceil(total * SPLIT_VAL)

    splits = [
        (all_clips[:train_end],        train_dir, f"{PROCESSED_DIR}/train.txt"),
        (all_clips[train_end:val_end], val_dir,   f"{PROCESSED_DIR}/val.txt"),
        (all_clips[val_end:],          test_dir,  f"{PROCESSED_DIR}/test.txt"),
    ]

    for data, folder, txt_path in splits:
        with open(txt_path, "w") as f:
            for src_path, lbl in data:
                fname = Path(src_path).name
                dst   = os.path.join(folder, fname)
                try:
                    shutil.move(src_path, dst)
                except Exception as e:
                    log_error(
                        "Failed to move clip to split folder.",
                        context=f"clip={src_path}  dest={dst}  label={lbl}",
                        exc=e,
                    )
                    continue
                f.write(f"{fname} {lbl}\n")
        print(f"  {Path(txt_path).stem}: {len(data)} clips")

    pd.DataFrame([
        {"Class": CLASS_MVC,   "Behavior": MVC_LABEL},
        {"Class": CLASS_OTHER, "Behavior": "Other"},
    ]).to_csv("event_class_mapping.csv", index=False)

    print("\nSaved event_class_mapping.csv")
    print("Dataset organised in:", PROCESSED_DIR)


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    with open(LOG_FILE, "a") as f:
        f.write(f"\n{'#' * 70}\n")
        f.write(f"# RUN STARTED     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# ROOT_DIR        : {ROOT_DIR}\n")
        f.write(f"# TILE_DURATION_S : {TILE_DURATION_S}\n")
        f.write(f"{'#' * 70}\n\n")

    print("=== Step 0: discovering video/excel pairs ===")
    pairs = get_video_excel_pairs(ROOT_DIR)
    print(f"Found {len(pairs)} pairs")

    print("\n=== Step 1: tiling coding windows and extracting clips ===")
    all_clips = extract_tiles(pairs)
    # all_clips = extract_tiles(dict(sorted(pairs.items())))

    print("\n=== Step 2: organising train/val/test split ===")
    organise_dataset(all_clips)

    with open(LOG_FILE, "a") as f:
        f.write(f"\n{'#' * 70}\n")
        f.write(f"# RUN FINISHED    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"{'#' * 70}\n\n")

    print(f"\nDone. Any errors/warnings written to: {LOG_FILE}")