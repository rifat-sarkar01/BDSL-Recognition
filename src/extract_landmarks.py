"""Extract 144-d MediaPipe landmarks for clips that do not have them yet.

Matches the BdSLW60 feature definition exactly:
    per frame = left hand 21x3 + right hand 21x3 + upper-body pose 6x3 = 144
    (pose indices 11..16 = shoulders, elbows, wrists)
    NaN interpolation per column, then shoulder-midpoint/width normalisation.

Outputs go to the accepted manifest's ``npy_path`` under ``F:\\BDSL\\landmarks``.
Raw video in ``F:\\BDSL\\raw`` is read only.

Resumable: a clip is skipped when its ``.npy`` already loads with shape (T, 144)
and T > 0.  Failures are appended to ``_failed.csv`` and retried on the next run.

Also writes ``F:\\BDSL\\landmarks\\<DATASET>_landmark_index.csv`` with the
Phase 3 ``canonical_id`` and the retained ``duration_outlier`` flag.
"""

from __future__ import annotations

import os

# Keep MediaPipe/TFLite C++ logging quiet in every worker before it is imported.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# 6 worker processes x 2 BLAS threads = 12 threads (user allocation, 2026-11-26).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import argparse
import csv
import multiprocessing as mp
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("BDSL_ROOT", r"F:\BDSL"))   # corpus root (original: parent of scripts/; override with BDSL_ROOT)
FINAL_MANIFESTS = ROOT / "manifests" / "_v1_final"
JOINS = ROOT / "manifests" / "phase3_v1" / "joins"
LANDMARKS = ROOT / "landmarks"
LOGS = ROOT / "logs"
MODEL_PATH = ROOT / "raw" / "BdSLW60" / "holistic_landmarker.task"

DATASETS = ("BDSLW200", "BDSLVW16")
POSE_INDICES = [11, 12, 13, 14, 15, 16]
NUM_HAND_LMKS = 21
NUM_POSE_LMKS = 6
NUM_TOTAL = (NUM_HAND_LMKS * 2 + NUM_POSE_LMKS) * 3  # 144


def create_landmarker():
    import mediapipe as mp

    return mp.tasks.vision.HolisticLandmarker.create_from_options(
        mp.tasks.vision.HolisticLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            min_face_detection_confidence=0.5,
            min_pose_detection_confidence=0.5,
            min_hand_landmarks_confidence=0.5,
            min_pose_landmarks_confidence=0.5,
        )
    )


def extract_frame_landmarks(result) -> np.ndarray:
    row = np.full(NUM_TOTAL, np.nan)
    offset = 0
    if result.left_hand_landmarks:
        for i, lm in enumerate(result.left_hand_landmarks[:NUM_HAND_LMKS]):
            row[offset + i * 3 : offset + i * 3 + 3] = (lm.x, lm.y, lm.z)
    offset += NUM_HAND_LMKS * 3
    if result.right_hand_landmarks:
        for i, lm in enumerate(result.right_hand_landmarks[:NUM_HAND_LMKS]):
            row[offset + i * 3 : offset + i * 3 + 3] = (lm.x, lm.y, lm.z)
    offset += NUM_HAND_LMKS * 3
    if result.pose_landmarks:
        for i, idx in enumerate(POSE_INDICES):
            if idx < len(result.pose_landmarks):
                lm = result.pose_landmarks[idx]
                row[offset + i * 3 : offset + i * 3 + 3] = (lm.x, lm.y, lm.z)
    return row


def interpolate_nans(arr: np.ndarray) -> np.ndarray:
    n_frames = arr.shape[0]
    for col in range(arr.shape[1]):
        vals = arr[:, col]
        valid = ~np.isnan(vals)
        if valid.sum() == 0:
            arr[:, col] = 0.0
            continue
        if valid.all():
            continue
        indices = np.arange(n_frames)
        arr[:, col] = np.interp(indices, indices[valid], vals[valid])
    return arr


def normalize_by_shoulders(arr: np.ndarray) -> np.ndarray:
    pose_offset = NUM_HAND_LMKS * 2 * 3  # 126
    ls = arr[:, pose_offset : pose_offset + 3]
    rs = arr[:, pose_offset + 3 : pose_offset + 6]
    mid = (ls + rs) / 2.0
    width = np.linalg.norm(rs - ls, axis=1, keepdims=True)
    width = np.where(width < 1e-6, 1.0, width)
    n_triplets = arr.shape[1] // 3
    mid_tiled = np.tile(mid, (1, n_triplets))
    width_tiled = np.tile(np.tile(width, (1, 3)), (1, n_triplets))
    return (arr - mid_tiled) / width_tiled


def process_clip(task: tuple[str, str, str]) -> tuple[str, int, float, str]:
    """Return (status, n_frames, seconds, error).  status: ok|empty|error."""
    import cv2
    import mediapipe as mp

    uid, video_path, npy_path = task
    started = time.time()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return ("error", 0, 0.0, "cannot_open_video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames: list[np.ndarray] = []
    frame_idx = 0
    landmarker = None
    try:
        landmarker = create_landmarker()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(image, int(frame_idx * 1000 / fps))
            frames.append(extract_frame_landmarks(result))
            frame_idx += 1
    except Exception as exc:  # noqa: BLE001 - worker must not kill the pool
        return ("error", frame_idx, time.time() - started, f"{type(exc).__name__}: {exc}")
    finally:
        if landmarker is not None:
            landmarker.close()
        cap.release()

    if not frames:
        return ("empty", 0, time.time() - started, "zero_frames")

    arr = np.asarray(frames, dtype=np.float32)
    arr = interpolate_nans(arr)
    arr = normalize_by_shoulders(arr)
    out = Path(npy_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, arr)
    return ("ok", arr.shape[0], time.time() - started, "")


def valid_existing(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        arr = np.load(path, mmap_mode="r")
        return arr.ndim == 2 and arr.shape[1] == NUM_TOTAL and arr.shape[0] > 0
    except Exception:  # noqa: BLE001
        return False


def build_tasks(datasets: list[str], limit: int | None) -> list[tuple[str, str, str]]:
    tasks: list[tuple[str, str, str]] = []
    for dataset in datasets:
        manifest = FINAL_MANIFESTS / f"{dataset}.csv"
        with manifest.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            npy_path = row["npy_path"]
            if valid_existing(Path(npy_path)):
                continue
            tasks.append((row["uid"], row["video_path"], npy_path))
    if limit is not None:
        tasks = tasks[:limit]
    return tasks


def fmt_eta(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return str(timedelta(seconds=seconds))


def write_index(dataset: str, outcomes: dict[str, tuple[str, int]]) -> None:
    """Write per-clip index with Phase 3 flags retained."""
    with (FINAL_MANIFESTS / f"{dataset}.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    joins = {
        row["uid"]: row
        for row in csv.DictReader(
            (JOINS / f"{dataset}_canonical_v1.csv").open(encoding="utf-8", newline="")
        )
    }
    out_path = LANDMARKS / f"{dataset}_landmark_index.csv"
    fields = [
        "uid", "dataset", "canonical_id", "signer_uid", "duration_outlier",
        "n_frames", "npy_path", "status",
    ]
    out_rows = []
    for row in rows:
        uid = row["uid"]
        npy_path = Path(row["npy_path"])
        if valid_existing(npy_path):
            status = "existing"
            n_frames: int | str = int(np.load(npy_path, mmap_mode="r").shape[0])
        else:
            status = outcomes.get(uid, ("missing", -1))[0]
            n_frames = ""
        join = joins[uid]
        out_rows.append(
            {
                "uid": uid,
                "dataset": dataset,
                "canonical_id": join["canonical_id"],
                "signer_uid": join["signer_uid"],
                "duration_outlier": join["duration_outlier"],
                "n_frames": n_frames,
                "npy_path": row["npy_path"],
                "status": status,
            }
        )
    LANDMARKS.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"index: {out_path} ({len(out_rows)} rows)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None, help="Process at most N pending clips.")
    parser.add_argument("--log", type=Path, default=None)
    args = parser.parse_args()

    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    LOGS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = args.log or (LOGS / f"03_extract_landmarks_{stamp}.log")
    log_handle = log_path.open("a", encoding="utf-8")

    def log(message: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        log_handle.write(line + "\n")
        log_handle.flush()

    tasks = build_tasks(datasets, args.limit)
    log(
        f"start datasets={datasets} workers={args.workers} pending={len(tasks)} "
        f"model={MODEL_PATH.name}"
    )
    if not tasks:
        log("nothing to do")
        for dataset in datasets:
            write_index(dataset, {})
        return

    outcomes: dict[str, tuple[str, int]] = {}
    failures: list[tuple[str, str]] = []
    done = 0
    started = time.time()

    context = mp.get_context("spawn")
    with context.Pool(processes=args.workers) as pool:
        for uid, status, n_frames, seconds, error in pool.imap_unordered(
            _run_task, tasks, chunksize=1
        ):
            outcomes[uid] = (status, n_frames)
            done += 1
            if status != "ok":
                failures.append((uid, f"{status}: {error}"))
            if done % 20 == 0 or done == len(tasks):
                elapsed = time.time() - started
                rate = done / elapsed
                remaining = (len(tasks) - done) / rate if rate else 0
                log(
                    f"progress {done}/{len(tasks)} ({100 * done / len(tasks):.1f}%) "
                    f"ok={sum(1 for s, _ in outcomes.values() if s == 'ok')} "
                    f"failed={len(failures)} rate={rate:.2f} clips/s "
                    f"elapsed={fmt_eta(elapsed)} eta={fmt_eta(remaining)}"
                )

    elapsed = time.time() - started
    log(f"finished {done} clips in {fmt_eta(elapsed)}; failures={len(failures)}")

    if failures:
        failed_path = LANDMARKS / "_failed.csv"
        new_file = not failed_path.exists()
        with failed_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            if new_file:
                writer.writerow(["timestamp", "uid", "error"])
            for uid, error in failures:
                writer.writerow([datetime.now().isoformat(timespec="seconds"), uid, error])
        log(f"failures appended to {failed_path}")

    for dataset in datasets:
        write_index(dataset, outcomes)


def _run_task(task: tuple[str, str, str]) -> tuple[str, str, int, float, str]:
    status, n_frames, seconds, error = process_clip(task)
    return (task[0], status, n_frames, seconds, error)


if __name__ == "__main__":
    sys.exit(main())
