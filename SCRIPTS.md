# Scripts Inventory

Reference of Python, Node.js, PowerShell, and launcher scripts in this repository. See [README.md](README.md) for demo usage and [CATALOG.md](CATALOG.md) for retrieval dataset details.

## Runtime

| Script | Runtime / Deps | Purpose |
| --- | --- | --- |
| `demo.py` | Python >=3.11; `onnxruntime==1.32.0`, `numpy==2.4.6`, `pillow==13.0.0` (PEP 723 inline metadata) | Local HTTP server at `http://127.0.0.1:8765` serving the web UI, CPU ONNX inference (`/predict`, `/mask`, `/match`), local OCR (`/tag`), and optional Shopify catalog proxy (`/listings`, `/visual`). Launch with `uv run --python 3.11 --script demo.py --open`. |
| `tag-reader.ps1` | Windows PowerShell 5.1 (WinRT OCR) | Invoked by `demo.py` on `/tag`; reads a base64-encoded JPEG from stdin and prints recognized label lines using installed Windows OCR language packs. |
| `Try-Wardrobe.cmd` | Windows CMD | Double-click launcher that runs `demo.py --open` via `uv` if available, falling back to `python`. |

## Training & Evaluation

Install optional `train` dependencies (`pip install -e ".[train]"` or install `torch`, `torchvision`, `onnx`, `opencv-python-headless`) in an isolated environment. Training scripts target GPU when available and run standalone from the repo root.

| Script | Extra Deps | Purpose |
| --- | --- | --- |
| `baseline.py` | `numpy`, `pillow` | CPU-only baseline using HOG-like edge direction histograms, coarse color blocks, and a small NumPy MLP on `train`/`validation`/`test` splits. |
| `benchmark.py` | `torch`, `torchvision`, `numpy`, `pillow` | Frozen ImageNet MobileNetV3 Large feature extractor with a linear head on the same clothing dataset splits (downloads torchvision weights on first use). |
| `train.py` | `torch`, `onnx`, `onnxruntime`, `numpy`, `pillow` | Trains the scratch residual CNN classifier (`WardrobeNet`), selects best validation epoch, exports ONNX (`opset 17`), verifies parity, and optionally evaluates on test (`--test`). |
| `prepare_masks.py` | `opencv-python-headless`, `numpy` | Generates approximate foreground silhouettes from the CC0 training split via GrabCut and quality filters, writing a `.npz` mask archive. |
| `train_cutout.py` | `torch`, `onnx`, `numpy` | Trains the scratch U-Net segmentation model (`Matte`) on weak masks with randomized backgrounds and exports `cutout.pt` and `cutout.onnx`. |
| `check_cutout.py` | Runtime deps (`demo.Wardrobe`) | Evaluates `cutout.onnx` mean IoU against six hand-traced polygons on held-out CC0 test photos. |
| `prepare_similarity.py` | `opencv-python-headless`, `numpy` | Builds `apparel.npz` and `footwear.npz` 64x64 product archives from Fashion Product Images (Small) and Amazon Berkeley Objects (ABO). |
| `train_similarity.py` | `torch` (CUDA), `numpy` | Two-stage contrastive + auxiliary brand/category training of the scratch `Matcher` encoder (`apparel.pt`, then `mixed.pt`). |
| `refine_similarity.py` | `torch` (CUDA), `opencv-python-headless`, `numpy` | Fine-tunes `mixed.pt` with JPEG recompression perturbations and balanced footwear/apparel batches, saving `robust.pt`. |
| `export_similarity.py` | `torch` (CUDA), `onnx`, `onnxruntime`, `opencv-python-headless`, `numpy` | Runs full-gallery test evaluation, verifies ONNX parity, and exports `similarity.onnx`, `similarity.pt`, `catalog.npz`, `catalog-thumbs.zip`, and `similarity.json`. |
| `check_similarity.py` | `onnxruntime`, `numpy`, `pillow` | Evaluates the exported index on a multi-view footwear test with each JPEG-recompressed query angle excluded from its own listing. |

## Experimental / Unintegrated Data Prep

These scripts are **not integrated** into the shipped demo or the `CATALOG.md` training pipeline. They require optional `data` dependencies (`requests`, `pyarrow`, `opencv-python-headless`).

| Script | Extra Deps | Status & Notes |
| --- | --- | --- |
| `collect_amazon.py` | `requests`, `pillow` | **Experimental / unintegrated.** Reads local `meta.gz`/`rev.gz` JSONL dumps, filters garment parent ASINs with verified review photos, and downloads up to 160px image pairs from `m.media-amazon.com` (0.4 s delay per request, stops on HTTP `429`). Review Amazon image rights and Terms of Service before use or distribution. |
| `collect_uniqlo.py` | `requests`, `pillow` | **Experimental / unintegrated.** Reads `uniqlo.zip` CSV product IDs and fetches `250px` public product photos directly from `image.uniqlo.com` (0.5 s delay per request, stops on HTTP `403`/`429`). **ToS / rate-limit caveat:** automated scraping of retailer CDNs may violate Uniqlo's Terms of Service or trigger IP throttling/blocks; obtain permission or use licensed datasets instead, and do not redistribute fetched images without rights. |
| `prepare_pairs.py` | `numpy`, `opencv-python-headless`, `pyarrow` | **Experimental / unintegrated.** Imports `category` from `collect_amazon.py` and packs local `hm.parquet`/`hm.zip`, `train*.parquet` (Street2Shop/ModCloth), and `uniqlo`/`am` downloads into 64x64 `.npz` pair archives. |

## Node.js Tests & Verification

Requires Node.js 22.2+ (no npm packages).

| Script | Purpose |
| --- | --- |
| `wardrobe-engine.test.cjs` | Offline unit tests for garment classification/outfit logic (`wardrobe-engine.js`, `pieces.js`, etc.). |
| `alignment.test.cjs` | Offline unit tests for automatic cutout alignment (`alignment.js`). |
| `details.test.cjs` | Offline unit tests for color/texture/detail helpers (`details.js`). |
| `drape.test.cjs` | Offline unit tests for worn-view draping/layering helpers (`drape.js`). |
| `catalog-check.mjs` | Offline validation of Shopify response parsing and retailer search URLs. Optional live flags (`--live`, `--sample-image`, `--combined`) make network requests using synthetic fixtures only. |
| `example-jacket.mjs` | Pure-Node synthetic 400x400 olive jacket PNG generator used as a test fixture by `catalog-check.mjs`. |
