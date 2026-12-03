# Data

**No dataset files are distributed in this repository.** The four source corpora are
third-party datasets with non-commercial / no-derivatives licences, and the harmonised
tensors are derived works — decision **D-27** restricts them to internal, non-commercial
research use until the permission items below are closed. Download each corpus from its
original source:

| Corpus | Clips | Labels | Source | Licence |
|---|---:|---:|---|---|
| BdSLW60 | 9,307 | 60 | Kaggle — [`hasaniut/bdslw60`](https://www.kaggle.com/datasets/hasaniut/bdslw60) | CC BY-NC-ND 4.0 |
| BDSLW200 (SignBD-Word) | 2,800 | 200 | Zenodo — [`doi:10.5281/zenodo.6779843`](https://zenodo.org/records/6779843) | CC BY-SA 4.0 |
| BDSLW401 | 51,098 | 401 | Kaggle — [`hasanssl/bdslw401`](https://www.kaggle.com/datasets/hasanssl/bdslw401) | CC BY-NC-ND 4.0 |
| BDSLVW16 | 1,899 | 16 | Local collection — no public link | **none found** `[VERIFY]` |

Totals (verified against `thesis_docs/artifacts/dataset_card.md` §5): **65,104 clips**,
**677** raw label keys → **550** canonical classes after gloss harmonisation, 87.0 GB raw video.

## Consent status

- **BdSLW60** — volunteer consent reported in the source paper ([arXiv:2402.08635](https://arxiv.org/pdf/2402.08635), p6); no signed form stored locally.
- **BDSLW401** — written informed consent for all 18 signers reported in the source article ([Sci Rep s41598-026-53835-3](https://www.nature.com/articles/s41598-026-53835-3)); no signed form stored locally.
- **BDSLW200** — no consent or ethics statement found in the Zenodo metadata or local readme `[VERIFY]`.
- **BDSLVW16** — no consent, retention/withdrawal terms, or licence file found `[VERIFY]`.

## What this repo contains instead

- `data/sample/` — one **synthetic** landmark tensor so loading code can be smoke-tested (see its README).
- The full pipeline to rebuild the corpus yourself from the downloaded videos:
  `src/extract_landmarks.py` → `src/preprocess.py` (see `notebooks/01` and `02`).

Sources for every statement above: `thesis_docs/evidence/licence_consent_evidence.md`
(checked 2026-11-26) and `thesis_docs/artifacts/dataset_card.md`.
