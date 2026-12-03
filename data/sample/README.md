# data/sample/

| File | What it is |
|---|---|
| `synthetic_landmarks_T128x144.npy` | **Synthetic**, not real signer data. `(128, 144)` float16 Gaussian noise (`default_rng(42)`, σ = 0.05) shaped like one preprocessed clip — same row layout the extractor produces: `[left hand 21×3 \| right hand 21×3 \| pose 11,12,13,14,15,16 ×3]`. 36,992 bytes. |

Purpose: let `np.load`-based loading code and shape checks run without the private corpus.

**This is not a sample of the real dataset.** Real clips cannot be redistributed — see
`../README.md` (CC BY-NC-ND / CC BY-SA, decision D-27). The random values carry no
sign-language content and must never be used to report any accuracy number.
