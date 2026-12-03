# Models

**Trained checkpoints are not published in this repository** (decision **D-27/D-28**: the
weights were trained on CC BY-NC-ND corpora, and this repo's `.gitignore` excludes
`*.pt`, `*.h5`, `checkpoints/` anyway).

## What was trained

Stage A, 550-class signer-independent word recognition, input `(128, 144)` float16
tensors, seed 42 (see `configs/config.yaml` and `notebooks/03_training.ipynb`):

| Model | Parameters | Test top-1 / top-5 / macro-F1 |
|---|---:|---|
| ST-GCN `gcn_joint` | 3,309,558 | 72.60 / 86.51 / 75.32 |
| ST-GCN `gcn_fused` | 2,165,734 | 71.26 / 85.73 / 75.02 |
| Transformer | — | 60.77 / 78.91 / 62.56 |
| **Ensemble (joint + fused)** | — | **74.01 / 87.71 / 77.09** |

Parameter counts are asserted by `tests/test_models.py`. Results are recorded from the
tuned-run summary in the author's workspace; reproduce them with
`notebooks/03_training.ipynb` → `src/evaluate.py`.

## Getting weights

1. Download the four corpora (see `../data/README.md`).
2. Run `src/extract_landmarks.py`, then `src/preprocess.py --T 128`.
3. Train with `notebooks/03_training.ipynb` (the notebook is the runnable context for
   `src/train.py` / `src/model.py`).
4. Evaluate / ensemble with `src/evaluate.py` and `notebooks/04_evaluation.ipynb`.

The real-time demo (`src/bdsl_app/`) loads checkpoints from the path in
`configs/app.yaml`; until you train (or obtain) them it reports the missing-file state
instead of failing — see `src/realtime_demo.py`.
