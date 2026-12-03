"""Phase 4 harmonisation: idle-trim -> 30 fps timestamp resample -> fixed T.

NOT run until the temporal length T and the split plan are approved.

Pipeline per clip
-----------------
1. Load the 144-D float32 array at native fps.
2. Measure ``missing_landmark_rate`` = fraction of the 48 keypoint triplets
   that are constant over the whole clip (a proxy; NaN masks were already
   removed by the original interpolation, so this is the only signal left).
3. Idle-trim with the documented motion rule.
4. Resample the trimmed segment to 30 fps by timestamp:
       t_target[i] = i / 30, i = 0 .. n30-1
       each dimension linearly interpolated from native (t, value) pairs.
5. Pad / crop to exactly T frames:
       n30 < T  -> edge-replicate first/last frames symmetrically
       n30 > T  -> centre crop
6. Save float16 (T,144) to ``phase4/tensors/<dataset>/<uid>.npy``.
7. Write the master index with the exact Phase 4 column set.

Idle-trim rule (identical to scripts/05_audit_lengths.py):
    motion_t = mean |hand_landmarks_t - hand_landmarks_{t-1}|   (126 dims)
    thr      = max(1e-4, 0.15 * p90(motion))
    active   = frames with motion >= thr
    keep [first_active - 2, last_active + 2 + 1)
    if fewer than 5 active frames, keep the whole clip.

Usage (after approval):
    python scripts/08_harmonize.py --T 64 --workers 6
    python scripts/08_harmonize.py --T 64 --workers 6 --datasets BDSLW401
    python scripts/08_harmonize.py --T 64 --dry-run
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import numpy as np

ROOT = Path(r"F:\BDSL")
JOINS = ROOT / "manifests" / "phase3_v1" / "joins"
FINAL = ROOT / "manifests" / "_v1_final"
OUT_ROOT = ROOT / "phase4"
TENSORS = OUT_ROOT / "tensors"
LOGS = ROOT / "logs"

DATASETS = ["BdSLW60", "BDSLW200", "BDSLVW16", "BDSLW401"]
TARGET_FPS = 30.0
REL_THR = 0.15
FLOOR = 1e-4
MARGIN = 2
MIN_ACTIVE = 5
# Approved 2026-11-26: clip outliers at +/-6 after resampling. 6.0 is just above
# the largest legitimate magnitude seen in BDSLW200 (6.43 pre-clamp) and well
# below the 19 BDSLVW16 clips (max 81.2) caused by a tiny pre-normalisation
# shoulder width. Applied per clip; every affected clip is logged.
WINSOR_ABS = 6.0


# --------------------------------------------------------------------------- #
# signal processing
# --------------------------------------------------------------------------- #
def trim_bounds(arr: np.ndarray):
    t = arr.shape[0]
    if t < 3:
        return 0, t
    hands = arr[:, :126].astype(np.float64)
    motion = np.mean(np.abs(np.diff(hands, axis=0)), axis=1)
    motion = np.concatenate([[motion[0]], motion])
    p90 = float(np.percentile(motion, 90))
    thr = max(FLOOR, REL_THR * p90)
    active = np.where(motion >= thr)[0]
    if len(active) < MIN_ACTIVE:
        return 0, t
    return max(0, int(active[0]) - MARGIN), min(t, int(active[-1]) + 1 + MARGIN)


def resample_30fps(seg: np.ndarray, fps: float) -> np.ndarray:
    """Linear resample of a trimmed segment to 30 fps by timestamp."""
    m = seg.shape[0]
    if m <= 1:
        return seg.copy()
    duration = (m - 1) / fps
    n30 = int(np.floor(duration * TARGET_FPS + 1e-9)) + 1
    src_t = np.arange(m, dtype=np.float64) / fps
    dst_t = np.arange(n30, dtype=np.float64) / TARGET_FPS
    out = np.empty((n30, seg.shape[1]), dtype=np.float32)
    for d in range(seg.shape[1]):
        out[:, d] = np.interp(dst_t, src_t, seg[:, d])
    return out


def fit_length(seg: np.ndarray, T: int) -> np.ndarray:
    n = seg.shape[0]
    if n == T:
        return seg
    if n > T:
        start = (n - T) // 2
        return seg[start : start + T]
    # symmetric edge padding
    pad = T - n
    left = pad // 2
    right = pad - left
    head = np.repeat(seg[:1], left, axis=0)
    tail = np.repeat(seg[-1:], right, axis=0)
    return np.concatenate([head, seg, tail], axis=0)


def degenerate_rate(arr: np.ndarray) -> float:
    """Within-frame collapse rate over the 48 keypoint triplets.

    Undetected landmarks are NaN-filled then mapped to one point by the
    original interpolation, so they coincide. Counting unique rows per frame
    is a robust proxy for missing landmarks in already-normalised arrays.
    """
    pts = arr.reshape(len(arr), -1, 3)
    uniq = np.array([len(np.unique(np.round(f, 6), axis=0)) for f in pts])
    return float((pts.shape[1] - uniq).mean() / pts.shape[1])


# --------------------------------------------------------------------------- #
# paths
# --------------------------------------------------------------------------- #
def npy_path_for(ds: str, manifest_row: dict) -> Path:
    """Always the accepted manifest's npy_path.

    BdSLW60 used to be read from the corrupt ``raw/BdSLW60/landmarks`` folder.
    After the approved re-extraction (2026-11-26) its fixed arrays live at the
    manifest path under ``landmarks/BdSLW60``, like every other dataset.
    """
    return Path(manifest_row["npy_path"])


def load_clip(ds: str) -> list[dict]:
    manifest = {
        r["uid"]: r
        for r in csv.DictReader((FINAL / f"{ds}.csv").open(encoding="utf-8-sig", newline=""))
    }
    rows = []
    for r in csv.DictReader((JOINS / f"{ds}_canonical_v1.csv").open(encoding="utf-8", newline="")):
        m = manifest[r["uid"]]
        rows.append(
            {
                "uid": r["uid"],
                "dataset": ds,
                "signer_uid": r["signer_uid"],
                "canonical_id": r["canonical_id"],
                "label_index_global": int(r["label_index_global"]),
                "fps": float(r["fps"]),
                "duration_s": float(r["duration_s"]),
                "duration_outlier": r.get("duration_outlier", ""),
                "src": str(npy_path_for(ds, m)),
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# worker
# --------------------------------------------------------------------------- #
_T = None


def init_worker(T: int):
    global _T
    _T = T


def process(task: dict):
    T = _T
    uid = task["uid"]
    dst = TENSORS / task["dataset"] / f"{uid}.npy"
    try:
        arr = np.load(task["src"])
        if arr.ndim != 2 or arr.shape[1] != 144 or len(arr) == 0:
            return {**task, "status": "error", "error": f"bad_shape_{arr.shape}", "missing_rate": ""}
        miss = degenerate_rate(arr)
        start, end = trim_bounds(arr)
        seg = arr[start:end]
        seg30 = resample_30fps(seg, task["fps"])
        out = fit_length(seg30, T)
        if not np.isfinite(out).all():
            return {**task, "status": "error", "error": "non_finite", "missing_rate": miss}
        pre_max = float(np.abs(out).max())
        winsorised = pre_max > WINSOR_ABS
        if winsorised:
            out = np.clip(out, -WINSOR_ABS, WINSOR_ABS)
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.save(dst, out.astype(np.float16))
        return {
            **task,
            "status": "ok",
            "error": "",
            "missing_rate": round(miss, 4),
            "trimmed_len": int(seg30.shape[0]),
            "trim_start": int(start),
            "trim_end": int(end),
            "pre_winsor_absmax": round(pre_max, 4),
            "winsorised": bool(winsorised),
            "out_path": str(dst),
        }
    except Exception as exc:  # noqa: BLE001
        return {**task, "status": "error", "error": f"{type(exc).__name__}: {exc}", "missing_rate": ""}


def fmt_eta(seconds: float) -> str:
    return str(timedelta(seconds=max(0, int(seconds))))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=None, help="fixed output length in frames (required)")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.T is None:
        print("ERROR: --T is required (the fixed output length must be approved first).", file=sys.stderr)
        return 2
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]

    tasks = []
    for ds in datasets:
        tasks += load_clip(ds)
    print(f"T={args.T} datasets={datasets} clips={len(tasks)}", flush=True)
    if args.dry_run:
        print("dry run: nothing written")
        return 0

    LOGS.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_handle = (LOGS / f"08_harmonize_{stamp}.log").open("a", encoding="utf-8")

    def log(msg: str):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_handle.write(line + "\n")
        log_handle.flush()

    log(f"start T={args.T} workers={args.workers} clips={len(tasks)}")
    results = []
    started = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=init_worker, initargs=(args.T,)) as pool:
        for i, res in enumerate(pool.imap_unordered(process, tasks, chunksize=16), 1):
            results.append(res)
            if i % 1000 == 0 or i == len(tasks):
                elapsed = time.time() - started
                rate = i / elapsed if elapsed else 0
                log(
                    f"progress {i}/{len(tasks)} ({100*i/len(tasks):.1f}%) "
                    f"ok={sum(1 for r in results if r['status']=='ok')} "
                    f"err={sum(1 for r in results if r['status']!='ok')} "
                    f"rate={rate:.1f}/s eta={fmt_eta((len(tasks)-i)/rate if rate else 0)}"
                )

    ok = [r for r in results if r["status"] == "ok"]
    bad = [r for r in results if r["status"] != "ok"]
    log(f"finished ok={len(ok)} errors={len(bad)} in {fmt_eta(time.time()-started)}")
    if bad:
        with (OUT_ROOT / "_failed.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["uid", "dataset", "error", "src"])
            w.writeheader()
            for r in bad:
                w.writerow({"uid": r["uid"], "dataset": r["dataset"], "error": r["error"], "src": r["src"]})
        log(f"failures -> {OUT_ROOT/'_failed.csv'}")

    win = [r for r in ok if r.get("winsorised")]
    log(f"winsorised (|value| > {WINSOR_ABS}) clips: {len(win)}")
    with (OUT_ROOT / "winsorised_clips.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["uid", "dataset", "pre_winsor_absmax", "clamp"])
        w.writeheader()
        for r in sorted(win, key=lambda r: -r["pre_winsor_absmax"]):
            w.writerow({"uid": r["uid"], "dataset": r["dataset"],
                        "pre_winsor_absmax": r["pre_winsor_absmax"], "clamp": WINSOR_ABS})

    write_index(ok, args.T)
    return 0


def write_index(results: list[dict], T: int):
    by_uid = {r["uid"]: r for r in results}
    fields = [
        "uid", "dataset", "signer_uid", "canonical_id", "label_index_global",
        "split", "fps", "duration_s", "duration_outlier", "trimmed_len",
        "missing_landmark_rate",
    ]
    split_map = {}
    split_file = OUT_ROOT / "signer_split.csv"
    if split_file.exists():
        for r in csv.DictReader(split_file.open(encoding="utf-8", newline="")):
            split_map[r["signer_uid"]] = r["split"]
    with (OUT_ROOT / "master_index.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for uid in sorted(by_uid):
            r = by_uid[uid]
            w.writerow(
                {
                    "uid": uid,
                    "dataset": r["dataset"],
                    "signer_uid": r["signer_uid"],
                    "canonical_id": r["canonical_id"],
                    "label_index_global": r["label_index_global"],
                    "split": split_map.get(r["signer_uid"], ""),
                    "fps": r["fps"],
                    "duration_s": r["duration_s"],
                    "duration_outlier": r["duration_outlier"],
                    "trimmed_len": r["trimmed_len"],
                    "missing_landmark_rate": r["missing_rate"],
                }
            )
    print(f"master index -> {OUT_ROOT/'master_index.csv'} ({len(by_uid)} rows, T={T})")


if __name__ == "__main__":
    sys.exit(main())
