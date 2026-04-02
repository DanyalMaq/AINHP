import cv2
import pandas as pd
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

# ─────────────────────────────────────────────
# GLOBAL KNOBS
# ─────────────────────────────────────────────

TARGET_FRAMES = 150
NUM_WORKERS   = int(os.cpu_count()/1.5)   # set to a lower number if you want to cap CPU usage
SPLITS        = ["train", "val", "test"]
DATA_DIR      = "monkey_data_processed_nosort"


# ─────────────────────────────────────────────
# Per-clip worker (runs in a subprocess)
# ─────────────────────────────────────────────

def process_video(args) -> tuple[str, str, bool, str]:
    """
    Process a single video: pad short clips by repeating the last frame,
    truncate long clips to TARGET_FRAMES.

    Takes a single tuple arg so it works cleanly with ProcessPoolExecutor.map.

    Returns (input_path, output_path, was_padded, error_msg_or_empty)
    """
    input_video_path, output_video_path, split, target_frames = args

    full_input = os.path.join(DATA_DIR, split, input_video_path)

    try:
        cap = cv2.VideoCapture(full_input)
        if not cap.isOpened():
            return input_video_path, output_video_path, False, f"Could not open video: {full_input}"

        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()

        if not frames:
            return input_video_path, output_video_path, False, f"No frames read from: {full_input}"

        was_padded = len(frames) < target_frames
        if was_padded:
            frames.extend([frames[-1]] * (target_frames - len(frames)))

        frames = frames[:target_frames]

        h, w = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_video_path, fourcc, 30, (w, h))
        for frame in frames:
            out.write(frame)
        out.release()

        return input_video_path, output_video_path, was_padded, ""

    except Exception as e:
        return input_video_path, output_video_path, False, str(e)


# ─────────────────────────────────────────────
# Per-split driver
# ─────────────────────────────────────────────

def process_split(split: str):
    input_csv_path = os.path.join(DATA_DIR, f"{split}.csv")
    new_csv_path   = os.path.join(DATA_DIR, f"{split}_reframe.csv")
    output_dir     = os.path.join(DATA_DIR, f"{split}_reframe")

    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(input_csv_path)

    # Build task list
    tasks = []
    for _, row in df.iterrows():
        input_video_path = row["file_path"]
        file_name        = os.path.basename(input_video_path)
        output_video_path = os.path.join(output_dir, file_name)
        tasks.append((input_video_path, output_video_path, split, TARGET_FRAMES))

    print(f"[{split}] Submitting {len(tasks)} clips to {NUM_WORKERS} workers...")

    results      = []
    padded_count = 0
    errors       = []

    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = {executor.submit(process_video, t): t for t in tasks}
        for i, future in enumerate(as_completed(futures), 1):
            inp, out, was_padded, err = future.result()
            if err:
                errors.append((inp, err))
                print(f"  [ERROR] {inp}: {err}")
            else:
                results.append({"file_path": out, "label_name": futures[future][1]})
                if was_padded:
                    padded_count += 1
            if i % 50 == 0 or i == len(tasks):
                print(f"  [{split}] {i}/{len(tasks)} done")

    # Preserve original row order in the output CSV
    # (as_completed returns in completion order, so re-sort by original index)
    path_to_label = {
        os.path.join(output_dir, os.path.basename(row["file_path"])): row["label_name"]
        for _, row in df.iterrows()
    }
    ordered_results = [
        {"file_path": os.path.join(output_dir, os.path.basename(row["file_path"])),
         "label_name": row["label_name"]}
        for _, row in df.iterrows()
        if os.path.join(output_dir, os.path.basename(row["file_path"])) in
           {r["file_path"] for r in results}
    ]

    new_df = pd.DataFrame(ordered_results)
    new_df.to_csv(new_csv_path, index=False)

    print(f"[{split}] Done. Padded: {padded_count}  |  Errors: {len(errors)}  |  CSV: {new_csv_path}")
    return padded_count, errors


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # NOTE: __main__ guard is required for ProcessPoolExecutor on Windows/macOS.
    total_padded = 0
    all_errors   = []

    for split in SPLITS:
        padded, errors = process_split(split)
        total_padded += padded
        all_errors.extend([(split, p, e) for p, e in errors])

    print(f"\n=== Summary ===")
    print(f"  Total padded clips : {total_padded}")
    print(f"  Total errors       : {len(all_errors)}")
    for split, path, err in all_errors:
        print(f"    [{split}] {path}: {err}")