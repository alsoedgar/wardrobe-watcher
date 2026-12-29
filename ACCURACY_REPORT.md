# Wardrobe Watcher — ML Accuracy, Calibration & Retrieval Report

> All experiments were executed locally on the **NVIDIA GeForce RTX 5080 (16 GB VRAM)** using PyTorch `2.11.0+cu128`, torchvision `0.26.0+cu128`, and ONNX Runtime `1.32.0` (`CPUExecutionProvider`, 4 intra-op threads, matching `demo.py`).
> No shipped model files (`wardrobe.*`, `similarity.*`, `cutout.*`) were modified. All challenger artifacts and JSON logs live under the gitignored `runs/` directory.

---

## Executive Summary

1. **Pretrained fine-tuning delivers a massive, Pareto-dominant accuracy and OOD jump over the baseline.**
   - **`challenger_pretrained` (`efficientnet_b0`, 224 px, 16.08 MB, 9.77 ms CPU)** improves held-out test top-1 from **88.71% → 95.16% (+6.45 pp)**, macro F1 from **87.56% → 94.76% (+7.20 pp)**, and top-3 from **98.92% → 99.73%**, cutting test errors by **57% (42 → 18 errors / 372)** while adding only **+3.9 ms** CPU latency over the baseline.
   - **`challenger_convnext_tiny` (`convnext_tiny`, 224 px, 111.41 MB, 71.67 ms CPU)** is the overall **validation-selected winner**, reaching **96.50% test top-1 (+7.79 pp)**, **96.25% macro F1 (+8.69 pp)**, **13 errors / 372 (−69%)**, and **0.0144 calibrated ECE**, outperforming even multi-model ensembles on validation.
2. **Every weak class is substantially fixed by pretraining** (`hat` 58.3% → **91.7%**, `shirt` 76.9% → **88.5%**, `outwear` 78.9% → **92.1%–97.4%**, `longsleeve` 81.9% → **87.5%–93.1%**, `t-shirt` 88.5% → **98.1%–100.0%**).
3. **Training from scratch on 3,068 images has hit a data ceiling.** `challenger_scratch_v2` (SE-ResNet, 192 px, 2.92M params, 11.70 MB, 17.38 ms) lifted `hat` (58.3% → 75.0%) and `longsleeve` (81.9% → 86.1%), but regressed on `shirt` (76.9% → 65.4%) and overall test top-1 (88.44% vs. 88.71%).
4. **Temperature scaling (fit on validation only) reduces ECE across every model**, because `label_smoothing` leaves logits slightly **under-confident** (`T ≈ 0.76–0.81`). Baseline test ECE drops **0.0479 → 0.0179 (−62.6%)**, `efficientnet_b0` **0.0492 → 0.0214**, and `convnext_tiny` **0.0341 → 0.0144**.
5. **Pretraining completely transforms "not clothing" / OOD robustness.** The baseline CNN gives **100% false-accept at 0.70** on blank solid walls, smooth gradients, and uniform noise (calibrated AUROC `0.8322`). Both pretrained models achieve **0.0% false-accept** on noise, solid colors, smooth gradients (and `0.0%` on geometric patterns for ConvNeXt), raising ID-vs-OOD AUROC to **0.9901 (`efficientnet_b0`) / 0.9955 (`convnext_tiny`)**.
6. **For retrieval (`similarity.onnx`), 64×64 resolution — not CPU latency — is the bottleneck.** Current inference is only **2.23 ms/image** and the **61,868 × 192 dot-product** takes **0.56 ms**. Source archives and **662 real Street2Shop/ModCloth street-photo queries** (plus 3 unprocessed valid parquet shards and 75,497 H&M catalog items) are already cached locally for a 128–224 px upgrade.

---

## 1. Dataset & Experimental Protocol

Source: `wardrobe-watcher-cc0-a2c0c0.zip` (10 classes, exact same splits as `train.py`):

| Split | Total | dress | hat | longsleeve | outwear | pants | shirt | shoes | shorts | skirt | t-shirt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 3,068 | 241 | 123 | 455 | 184 | 468 | 290 | 198 | 202 | 112 | 795 |
| validation | 341 | 32 | 14 | 49 | 24 | 49 | 29 | 26 | 25 | 12 | 81 |
| test | 372 | 15 | 12 | 72 | 38 | 42 | 26 | 73 | 30 | 12 | 52 |

Key protocol guarantees:
- **Zero test leakage:** Checkpoints were selected strictly by `0.5 * (val_macro_f1 + val_top1)`. Scalar temperature `T` was fit by minimizing **validation NLL only**. Each final exported ONNX graph was evaluated **once** on the held-out test set.
- **Drop-in ONNX contract:** All exported challengers accept `rgb` (`float32 [1, 3, size, size]`, `0..255`, bilinear resize), bake normalization + horizontal-flip TTA inside the graph, and return `["logits", "embedding"]` (L2-normalized), matching `demo.py` verbatim.
- **Numerical parity:** Every exported ONNX model passed `np.testing.assert_allclose(..., atol=2e-3, rtol=2e-3)` against PyTorch before benchmarking.
- **Scripts created:** [calibrate.py](file:///c:/Users/maldo/OneDrive/Desktop/wardrobe_watcher/calibrate.py) and [train_v2.py](file:///c:/Users/maldo/OneDrive/Desktop/wardrobe_watcher/train_v2.py).

---

## 2. Classifier Benchmark Comparison

| Model | Input | Params | ONNX Size | CPU Mean / Med / P95 | Train Time | Best Ep | Val Top-1 | Val Macro F1 | Test Top-1 | Test Top-3 | Test Macro F1 | Errors | Test NLL (cal) | Test Brier (cal) | Test ECE (raw → cal) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline** `wardrobe.onnx` | 160 | 1.40M | **5.50 MB** | **5.87** / 5.63 / 7.30 ms | — | 29 | 90.32% | 89.53% | 88.71% | 98.92% | 87.56% | 42/372 | 0.3078 | 0.1544 | 0.0479 → 0.0179 |
| **Baseline + Temp Scale** (`T=0.761`) | 160 | 1.40M | 5.50 MB | 5.87 / 5.63 / 7.30 ms | — | 29 | 90.32% | 89.53% | 88.71% | 98.92% | 87.56% | 42/372 | 0.3078 | 0.1544 | **0.0179** |
| **Challenger A** `scratch_v2` (SE-ResNet) | 192 | 2.92M | 11.70 MB | 17.38 / 16.82 / 22.50 ms | 133.7 s | 39 (ema) | 90.03% | 88.68% | 88.44% | 98.39% | 87.07% | 43/372 | 0.3556 | 0.1717 | 0.0494 → 0.0394 |
| **Challenger B** `efficientnet_b0` (pretrained) | 224 | 4.02M | **16.08 MB** | **9.77** / 9.28 / 12.89 ms | 318.0 s | 11 (ema) | 94.43% | 93.81% | **95.16%** | **99.73%** | **94.76%** | **18/372** | **0.1557** | 0.0762 | 0.0492 → 0.0214 |
| **Challenger C** `convnext_tiny` (pretrained) | 224 | 27.83M | 111.41 MB | 71.67 / 69.41 / 101.91 ms | 255.5 s | 10 (ema) | **95.89%** | **95.50%** | **96.50%** | 99.19% | **96.25%** | **13/372** | 0.1596 | **0.0587** | **0.0341 → 0.0144** |

### Ensemble Checks (Logit Averaging, matching `demo.py`)

| Ensemble | Members | Fitted `T` | Val Top-1 | Val Macro F1 | Val NLL (cal) | Test Top-1 | Test Top-3 | Test Macro F1 | Test NLL (cal) | Test ECE (raw → cal) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ens_effnet_convnext_raw_logits` | effnet_b0 + convnext_tiny | 0.738 | 94.72% | 94.55% | 0.1345 | 95.97% | 99.73% | 95.76% | 0.1335 | 0.0466 → 0.0220 |
| `ens_effnet_convnext_cal_logits` | effnet_b0 + convnext_tiny | 0.916 | 94.72% | 94.55% | **0.1344** | 95.97% | 99.73% | 95.76% | **0.1335** | **0.0165** → 0.0193 |
| `ens_scratch_effnet_cal_logits` | scratch_v2 + effnet_b0 | 0.912 | 93.25% | 92.81% | 0.1999 | 92.47% | 99.73% | 92.04% | 0.1814 | 0.0314 → 0.0246 |
| `ens_all3_cal_logits` | all 3 challengers | 0.869 | 95.60% | 95.30% | 0.1413 | 95.16% | **100.00%** | 95.23% | 0.1408 | 0.0243 → 0.0196 |

> **Selection takeaway:** No ensemble beat single `convnext_tiny` on validation top-1/macro-F1 (`95.89% / 95.50%`), though `ens_effnet_convnext_cal_logits` achieved the lowest NLL (`0.1335` test) and `ens_all3_cal_logits` reached `100.00%` test top-3. Adding ensemble latency (~81 ms CPU) and disk size (~127 MB) is **not justified** over a single model.

### Per-Class Held-Out Test Recall (and F1)

| Class (support) | Baseline `wardrobe.onnx` | Challenger A `scratch_v2` | Challenger B `efficientnet_b0` | Challenger C `convnext_tiny` |
|---|---:|---:|---:|---:|
| **hat** (12) | 7/12 = 58.3% (F1 73.7%) | 9/12 = 75.0% (F1 85.7%) | **11/12 = 91.7%** (F1 91.7%) | **11/12 = 91.7%** (F1 **95.7%**) |
| **shirt** (26) | 20/26 = 76.9% (F1 72.7%) | 17/26 = 65.4% (F1 68.0%) | **23/26 = 88.5%** (F1 **86.8%**) | **23/26 = 88.5%** (F1 **86.8%**) |
| **outwear** (38) | 30/38 = 78.9% (F1 82.2%) | 30/38 = 78.9% (F1 81.1%) | 35/38 = 92.1% (F1 92.1%) | **37/38 = 97.4%** (F1 **94.9%**) |
| **longsleeve** (72) | 59/72 = 81.9% (F1 81.4%) | 62/72 = 86.1% (F1 82.7%) | 63/72 = 87.5% (F1 90.7%) | **67/72 = 93.1%** (F1 **95.7%**) |
| **t-shirt** (52) | 46/52 = 88.5% (F1 86.8%) | 45/52 = 86.5% (F1 87.4%) | **52/52 = 100.0%** (F1 **96.3%**) | 51/52 = 98.1% (F1 96.2%) |
| dress (15) | 14/15 = 93.3% (F1 90.3%) | 14/15 = 93.3% (F1 90.3%) | **15/15 = 100.0%** (F1 **96.8%**) | **15/15 = 100.0%** (F1 **96.8%**) |
| skirt (12) | 11/12 = 91.7% (F1 95.7%) | 10/12 = 83.3% (F1 83.3%) | 11/12 = 91.7% (F1 95.7%) | **12/12 = 100.0%** (F1 **100.0%**) |
| shorts (30) | 28/30 = 93.3% (F1 96.6%) | 28/30 = 93.3% (F1 96.6%) | **30/30 = 100.0%** (F1 **98.4%**) | 29/30 = 96.7% (F1 98.3%) |
| pants (42) | **42/42 = 100.0%** (F1 97.7%) | **42/42 = 100.0%** (F1 97.7%) | **42/42 = 100.0%** (F1 **100.0%**) | **42/42 = 100.0%** (F1 98.8%) |
| shoes (73) | **73/73 = 100.0%** (F1 98.7%) | 72/73 = 98.6% (F1 98.0%) | 72/73 = 98.6% (F1 **99.3%**) | 72/73 = 98.6% (F1 **99.3%**) |

Note: The remaining hardest confusion across ALL models is **`shirt` (23/26, F1 86.8%)**, reflecting genuine visual overlap between collared button-down shirts, long-sleeves, and t-shirts in the CC0 label taxonomy.

---

## 3. Calibration, Uncertainty Rejection & OOD Probes

Full diagnostics are stored in [runs/calibration.json](file:///c:/Users/maldo/OneDrive/Desktop/wardrobe_watcher/runs/calibration.json) and `runs/challenger_*.json`.

### Baseline Temperature Scaling (Fit on Validation Only: `T = 0.7608`)

Because `train.py` uses `label_smoothing=0.06`, raw baseline probabilities are slightly **under-confident** (`T < 1` sharpens logits):

| Split | Metric | Raw (`T = 1.0`) | Calibrated (`T = 0.7608`) | Change |
|---|---|---:|---:|---:|
| Validation (341) | NLL | 0.3684 | 0.3465 | −5.9% |
| Validation (341) | Brier | 0.1662 | 0.1610 | −3.1% |
| Validation (341) | ECE (15-bin) | 0.0754 | 0.0394 | **−47.7%** |
| Test (372) | NLL | 0.3279 | 0.3078 | −6.1% |
| Test (372) | Brier | 0.1571 | 0.1544 | −1.7% |
| Test (372) | ECE (15-bin) | 0.0479 | 0.0179 | **−62.6%** |

Top-1/top-3/macro-F1 are invariant to positive temperature scaling.

### Selective Prediction / "Uncertain Item" Flagging (Held-Out Test, Calibrated)

| Model | Misclass AUROC (`max_prob` / `margin` / `−entropy`) | `thr ≥ 0.50` (cov / sel. acc) | `thr ≥ 0.70` (cov / sel. acc) | `thr ≥ 0.80` (cov / sel. acc) | `thr ≥ 0.90` (cov / sel. acc) |
|---|---:|---:|---:|---:|---:|
| Baseline (`T=0.761`) | 0.9105 / 0.9081 / 0.9091 | 96.5% / 90.8% | 87.4% / 94.8% | 81.5% / 96.7% | 72.6% / 97.8% |
| `scratch_v2` (`T=0.765`) | 0.8923 / 0.8920 / 0.8918 | 95.2% / 91.0% | 87.4% / 92.9% | 80.9% / 95.7% | 72.0% / 97.0% |
| `efficientnet_b0` (`T=0.808`) | **0.9455 / 0.9459 / 0.9474** | 99.5% / 95.4% | **93.8% / 97.1%** | **89.8% / 98.8%** | 86.3% / 98.8% |
| `convnext_tiny` (`T=0.803`) | 0.8597 / 0.8654 / 0.8582 | 99.5% / 97.0% | **97.8% / 97.5%** | 97.3% / 97.8% | 94.6% / 98.0% |

### Synthetic Non-Clothing OOD Probes (152 images across 6 probe types)

> [!WARNING]
> **Critical finding on the baseline:** Temperature sharpening (`T = 0.7608`) improved *in-distribution* ECE, but made **baseline OOD false-accept rate at `0.70` jump from 37.50% → 58.55%**! Plain solid walls, smooth gradients, and uniform noise all triggered **100% false-accept** on the baseline model.

| Model | ID-vs-OOD AUROC (raw → cal) | Overall OOD Mean `max_p` (cal) | OOD FA@0.70 (raw → cal) | Gaussian Noise | Uniform Noise | Solid Colors | Smooth Gradients | Geometric Patterns | Cropped BG Patches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`T=0.761`) | 0.8396 → 0.8322 | 0.697 | 37.50% → **58.55%** | 3.1% | **100.0%** | **100.0%** | **100.0%** | 50.0% | 25.0% |
| `scratch_v2` (`T=0.765`) | 0.8871 → 0.8903 | 0.596 | 13.16% → 23.03% | 0.0% | 0.0% | 18.8% | 8.3% | 43.8% | 71.9% |
| `efficientnet_b0` (`T=0.808`) | **0.9920 → 0.9901** | **0.376** | **1.97% → 5.92%** | **0.0%** | **0.0%** | **0.0%** | **0.0%** | 6.2% | 25.0% |
| `convnext_tiny` (`T=0.803`) | **0.9958 → 0.9955** | **0.250** | **1.97% → 5.26%** | **0.0%** | **0.0%** | **0.0%** | **0.0%** | **0.0%** | 25.0% |

*All per-probe columns show calibrated false-accept rate at `max_prob ≥ 0.70`.*

**Practical UI recommendation:** Flag a prediction as `"uncertain / verify category"` when **calibrated `max_prob < 0.70`** (with `efficientnet_b0`, that retains **93.8%** of real garments at **97.1%** accuracy while rejecting **94.1%** of synthetic non-clothing probes). Additionally, pair softmax confidence with `cutout.onnx` foreground mask area (e.g., flag empty/background shots when mask coverage is `< 5%` or `> 98%`) to catch the remaining cropped background patches (`25%` FA).

---

## 4. Retrieval (`similarity.onnx`) & Cutout Findings

### Current Runtime Latency & Footprint (CPU, 4 threads)

| Component | Input | File Size | CPU Mean / Med / P95 | Notes |
|---|---:|---:|---:|---|
| `wardrobe.onnx` | 160 px | 5.50 MB | 5.87 / 5.63 / 7.30 ms | Baseline classifier |
| `similarity.onnx` | 64 px | 5.64 MB | **2.23** / 2.29 / 2.66 ms | Retrieval encoder (1.40M params, 192-d) |
| `cutout.onnx` | 160 px | 3.70 MB | 6.70 / 6.41 / 8.61 ms | Mean IoU **0.930** (6 held-out sanity polygons: 0.900–0.955) |
| `catalog.npz` | — | 43.68 MB | **0.56** / 0.54 ms dot-product | `61,868 × 192` float16 (`33,596` unique products) |
| `catalog-thumbs.zip` | — | 59.18 MB | — | JPEG catalog previews |

### What Already Worked vs. Failed in `abo/` Logs

Comparing [before-refinement.json](file:///c:/Users/maldo/AppData/Local/WardrobeWatcher/abo/before-refinement.json) (`mixed.pt`, before JPEG refinement) against [similarity.json](file:///c:/Users/maldo/OneDrive/Desktop/wardrobe_watcher/similarity.json) (`robust.pt`, after 18-epoch JPEG-heavy refinement):

| Metric (full 33,596-product pool) | Before Refinement (`mixed.pt`) | After Refinement (`robust.pt`) | Delta |
|---|---:|---:|---:|
| Altered catalog photo Top-1 / Top-5 | **97.57%** / 99.64% | 96.28% / **99.79%** | −1.29 / +0.15 pp |
| Altered catalog same brand/prefix | **98.68%** | 97.73% | −0.95 pp |
| Different footwear view Top-1 / Top-5 | 45.15% / 57.88% | **46.06% / 61.21%** | +0.91 / +3.33 pp |
| Different footwear view same brand / brand+code | 77.27% / 43.10% | **79.70% / 43.77%** | +2.43 / +0.67 pp |
| **Multi-view gallery footwear (JPEG q90) Top-1** | 35.15% | **42.73%** | **+7.58 pp** |
| **Multi-view gallery footwear (JPEG q90) Top-5** | 53.33% | **60.00%** | **+6.67 pp** |
| **Multi-view gallery footwear brand / brand+code** | 71.21% / 34.68% | **82.42% / 41.75%** | **+11.21 / +7.07 pp** |

Log observations (`abo/apparel.log`, `mixed.log`, `robust.log`, `final.log`, `export.log`):
- **Stage 1 (`apparel.log`, 32 ep, 42.1 s):** 24,422 single-photo products — saturated altered-photo val Top-1 at `99.78%` by epoch 18, which tells us same-image augmentation matching is far too easy and gives almost no signal for cross-view / phone-photo generalization.
- **Stage 2 (`mixed.log`, 34 ep, 54.7 s):** 30,170 products (61,868 images, 221 brand labels) — multi-view footwear val Top-1 climbed steadily from `47.35% → 72.85%` (Top-5 `62.25% → 89.07%`) in a 302-item val pool, showing real cross-angle signal when multiple views exist.
- **Stage 3 (`robust.log`, 19 lines):** JPEG-recompression fine-tuning lifted val multi-view Top-1 from `33.1% → 45.7%` (epoch 14, peaking on Top-5 `62.9%` at epoch 16), producing the huge **+7.58 pp Top-1 / +11.21 pp brand** gain on the harder JPEG-q90 multi-view test.
- **Hard ceiling:** Even with refinement, **42.73% Top-1 / 41.75% brand+code** at 64×64 leaves large headroom. Fine textures, stitching, outsole silhouettes, brand logos, and lace patterns are mostly destroyed at 64×64, and the encoder starts from random weights.

### Inventory of Already-Cached Data for the Next Retrieval Upgrade

In `$env:LOCALAPPDATA\WardrobeWatcher\abo\`:
- Full original archives are still on disk: `styles.zip` (592.6 MB), `images.tar` (3.25 GB), `listings.tar` (87.5 MB), `images.csv.gz` (6.4 MB) — **ready to re-extract at 128×128 or 224×224**.

In `$env:LOCALAPPDATA\WardrobeWatcher\pairs\`:
- **Extracted & ready:**
  - `hm.npz`: **75,497 H&M catalog products** (64×64, brand=`H&M`, `article_id`, 0 street queries).
  - 5 valid Street2Shop/ModCloth `.npz` shards (`train-00000`, `00032`, `00063`, `00091`, `00129`): **585 products, 2,468 shop reference photos, 662 real street-photo queries**.
  - `am/`: 45 files = **15 Amazon review/product image pairs** (`amazon.log`: 39 candidates, 15 kept).
  - `uniqlo/`: 764 files (stopped early on read timeout per `u.log`).
- **Downloaded with valid `PAR1` footers, not yet extracted:**
  - `train-00136-of-00165.parquet` (231.4 MB), `train-00157-of-00165.parquet` (213.1 MB), `train-00163-of-00165.parquet` (223.5 MB), `af.parquet` (505.8 MB), `ho.parquet` (449.8 MB).
- **Truncated / corrupt (delete or re-download before using):**
  - 6 Street2Shop shards missing Parquet magic bytes (`00018`, `00025`, `00040`, `00058`, `00106`, `00152`).
  - `rev.gz` and `meta.gz` (`curl: (18)` incomplete downloads in `get.log`).

### Recommended Next Step for `similarity.onnx`

1. **Upgrade resolution from 64×64 → 160–224 px using an ImageNet-pretrained `efficientnet_b0` or `convnext_tiny` encoder with a 192-d or 256-d normalized projection head.**
   - Expected CPU latency remains tiny (~10 ms for `efficientnet_b0` encoder + ~0.6 ms for dot-product = **~11 ms total**, vs. 2.8 ms today). Note: `demo.py` runs `similarity.onnx` twice per search (full image + masked crop), so ~20 ms total — imperceptible interactively.
   - Re-extract `styles.zip` + `images.tar` at 160–224 px into `abo/*_224.npz` (do not overwrite 64 px files until validated).
2. **Add real street-to-shop fine-tuning & held-out benchmark** using the 5 extracted Street2Shop shards (662 real street queries) + extracting the 3 intact remaining shards (`00136`, `00157`, `00163`) + `hm.npz` as hard negatives. Keep **one held-out Street2Shop split** exclusively for evaluating real phone/street-to-catalog retrieval (replacing the overly optimistic altered-catalog-photo proxy).
3. **Train with hard-negative InfoNCE / multi-positive SupCon + JPEG + background-swap augmentations** (pasting `cutout.onnx`-masked garments onto random wall/floor crops so query embeddings match white-background studio photos!).

---

## 5. Promotion Recommendation

**Recommended default promotion: `challenger_pretrained` (`efficientnet_b0`, 224 px, 16.08 MB, 9.77 ms CPU).**
- **Why over baseline `wardrobe.onnx`:** +6.45 pp test top-1 (88.71% → **95.16%**), +7.20 pp macro F1 (87.56% → **94.76%**), 99.73% top-3, −57% errors, 0.0% false-accept on blank walls/gradients/noise (vs. 100%), AUROC **0.9901** (vs. 0.8322), and only **+3.9 ms** CPU latency and **+10.6 MB** model size.
- **When to prefer `challenger_convnext_tiny` (111.41 MB, 71.67 ms CPU):** Only if local disk/repo size and ~72 ms CPU latency don't matter and maximum accuracy is prioritized (**96.50% top-1, 96.25% macro F1, 13 errors / 372, 0.0144 calibrated ECE**).

### Exact Promotion Command (when ready — NOT run yet)

```powershell
# 1. Back up current shipped baseline
Copy-Item wardrobe.onnx wardrobe.baseline.onnx
Copy-Item wardrobe.json wardrobe.baseline.json

# 2. Promote efficientnet_b0 challenger
Copy-Item runs\challenger_pretrained.onnx wardrobe.onnx -Force
```

And update `wardrobe.json` so `size` is `224` (keep the exact same `labels` list, and optionally store `"temperature": 0.8082` if the UI applies temperature scaling for confidence display / rejection at `0.70`).

### Promotion Caveats
1. **Update `size` in `wardrobe.json` from `160` to `224`** — `demo.py` reads `size` directly from `wardrobe.json` when resizing input images.
2. **Embedding dimension changes from `192` → `1280`** (`efficientnet_b0`, or `768` for `convnext_tiny`). `catalog.npz` uses `similarity.onnx` (still `192`-d), so catalog search is unaffected, and `demo.py` normalizes classifier embeddings dynamically via `unit(embedding[0])`. Still verify no downstream consumer assumes a fixed 192-d `wardrobe.onnx` embedding.
3. **External pretraining provenance:** Both challengers start from standard open-weight ImageNet-1K `torchvision` checkpoints (no user data, no paid APIs). Note this if you want `wardrobe.onnx` to document pretrained lineage instead of random-weight training.
4. **Still test on real phone photos:** CC0 clothing-dataset-small is much closer to casual photos than studio catalogs, but a small labeled set of real user-style phone shots (especially `shirt` vs. `longsleeve` vs. `outwear`, plus `hat` and non-clothing rooms/objects) should validate generalization before calling the classifier finished.
