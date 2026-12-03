# BDSL-Recognition

Real-time **Bangladeshi Sign Language (BdSL)** recognition from webcam landmarks using
deep learning, with text and speech output: MediaPipe hand/pose landmarks → 550-class
word recognition (ST-GCN ensemble) → segmentation → display/TTS.

**Status:** training + evaluation pipeline complete and measured; the real-time demo is
under active build-up (milestone M0 of the demo plan passed its gate — see below).

## Results

Stage A — 550-class, signer-independent, test split (top-1 / top-5 / macro-F1, %):

| Model | top-1 | top-5 | macro-F1 |
|---|---:|---:|---:|
| ST-GCN `gcn_joint` | 72.60 | 86.51 | 75.32 |
| ST-GCN `gcn_fused` | 71.26 | 85.73 | 75.02 |
| Transformer | 60.77 | 78.91 | 62.56 |
| **Ensemble (joint + fused)** | **74.01** | **87.71** | **77.09** |

Additional recorded figures:

- **38-word health vocabulary**, closed-set evaluation on its 1,020 test clips:
  top-1 **94.4%**, top-5 **99.0%**; the same clips under the open 550-way decision:
  top-1 87.3%.
- Per-signer top-1 range on the open task: **53.8–93.5**.
- Earlier BdSLW60-only ablation (LSTM/GRU, 60 glosses) is ledgered in
  `results/metrics.csv`; best legacy run R12 GRU-128: val 60.71 / test 56.04.
- Real-time demo M0 gate (2026-12-02): 500-sample checkpoint evaluation, test top-1
  0.7400 (95 % CI [0.700, 0.777]) vs 0.7252 full-set; fused 0.7300 vs 0.7097 — all
  full-set values inside the CIs.

**Honesty notes.** 74.01 % is *open-set, signer-independent isolated-word* top-1 — not
continuous sign-language recognition (CTC/sentence stage is future work), and it is not
a human-comparable number. 13 of the 38 health words have < 10 test clips, so their
per-word recalls are not statistically meaningful.

## Repository layout

```
bdsl-recognition/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE                     (MIT)
├── notebooks/
│   ├── 01_preprocessing.ipynb       (runnable wrapper, unexecuted)
│   ├── 02_landmark_extraction.ipynb (runnable wrapper, unexecuted)
│   ├── 03_training.ipynb            (the Kaggle training notebook, verbatim)
│   └── 04_evaluation.ipynb          (the Kaggle evaluation notebook, verbatim)
├── src/
│   ├── preprocess.py          (idle-trim → 30 fps → T=128 → float16)
│   ├── extract_landmarks.py   (MediaPipe HolisticLandmarker → 144-D per frame)
│   ├── model.py               (feature + BiGRU/TCN-GRU/Transformer/ST-GCN defs)
│   ├── train.py               (corpus, augmentation, EMA/TTA training loop)
│   ├── evaluate.py            (probability-averaging ensembles)
│   ├── realtime_demo.py       (launcher for the demo package)
│   └── bdsl_app/              (real-time demo package: pipeline, models, eval)
├── configs/
│   ├── config.yaml            (training config)
│   └── app.yaml               (demo runtime config)
├── results/
│   ├── confusion_matrix.png
│   ├── training_curves.png
│   └── metrics.csv            (experiment ledger, 17 legacy runs)
├── docs/
│   ├── architecture.png
│   └── demo_screenshots/      (pending demo milestone M5)
├── data/
│   ├── README.md              (dataset download links + licences only)
│   └── sample/                (one clearly-labelled SYNTHETIC tensor)
├── models/
│   └── README.md              (weights are not published — how to retrain)
├── tests/                     (pytest: assets + model-shape checks)
└── assets/                    (labels.json 550 classes, demo_vocab.json 38 words)
```

`model.py` / `train.py` / `evaluate.py` are verbatim extractions of the corresponding
cells of `notebooks/03_training.ipynb` — the notebook is the runnable context.

## Pipeline

The corpus is **65,104 clips / 550 classes / 4 corpora** (87.0 GB raw; 677 raw label
keys harmonised to 550), split signer-disjoint 41,547 / 8,292 / 15,265 (train/val/test).
Data is **not** included — see [`data/README.md`](data/README.md) for download links.

```powershell
# 1. landmarks: video -> (n, 144) float32, per clip
python src/extract_landmarks.py --datasets BDSLW200 --workers 6

# 2. preprocessing: idle-trim -> 30 fps -> T=128 -> float16 tensors
python src/preprocess.py --T 128 --workers 6        # --dry-run to preview

# 3. training — open in Jupyter / Kaggle and run all cells
#    (notebooks/03_training.ipynb is the runnable context for src/train.py + src/model.py)

# 4. evaluation / ensembles — same notebook flow
#    notebooks/04_evaluation.ipynb (context for src/evaluate.py)
```

`configs/config.yaml` records the exact training configuration (seed 42, batch 64,
30 epochs, lr 1e-3, augmentation ranges). `src/extract_landmarks.py` reads its corpus
root from the `BDSL_ROOT` env var (default `F:\BDSL` on the author's machine).

## Real-time demo

`src/realtime_demo.py` launches the `bdsl_app` package (camera → landmarks → segmenter →
ST-GCN ensemble → post-processing → text/speech). Current milestone status:

- **M0 (done, gate passed):** inputs documented, label/vocabulary assets built, both
  checkpoints load with asserted parameter counts (3,309,558 / 2,165,734), and a
  500-sample evaluation matched the full-set numbers inside 95 % CIs (table above).
- **M1–M5 (in progress):** landmark parity, recognition parity, segmenter + CLI,
  LLM/TTS, UI. The launcher reports this status honestly instead of pretending the
  full pipeline exists.

Run the M0 gate yourself (it requires the trained checkpoints, the Phase 4 corpus, and
the tuned-run reference metrics — i.e. the author's machine or a full rebuild; otherwise
it exits with an explicit list of what is missing):

```powershell
$env:PYTHONPATH = "src"
python -m bdsl_app.eval.sample_eval --n 500 --splits val test
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt      # pinned: torch 2.13.0, mediapipe 1.0.0, numpy 2.5.0, ...
```

Tested on Windows / Python 3.14.4. Notebooks `03`/`04` were executed on Kaggle (GPU);
their **cell outputs were stripped from the saved files** — re-running them reproduces
the recorded numbers. Notebooks `01`/`02` are runnable wrappers, shipped unexecuted.

## Tests

```powershell
pytest
```

Covers asset integrity (550 labels, 38-word vocabulary) and model shape/parameter
checks; model tests skip automatically when checkpoints are absent.

## Limitations

- Isolated-word recognition only; continuous signing (CTC) and the sentence stage are
  **not** implemented.
- Trained weights and the corpora are **not** redistributed (licences — see
  `data/README.md`, decision D-27); retrain from the notebooks.
- LLM paraphrase and Bangla TTS stages are designed but not built yet.
- Per-signer variance is large (53.8–93.5 top-1); the ensemble number is measured on
  the signer-disjoint test split of this corpus, not in the wild.

## Licence

Code: [MIT](LICENSE). Datasets: separate third-party licences (CC BY-NC-ND 4.0 /
CC BY-SA 4.0) — see [`data/README.md`](data/README.md).
