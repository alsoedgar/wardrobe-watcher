# Wardrobe Watcher

A local clothing scanner and outfit planner. [Architecture, design decisions and build roadmap](ARCHITECTURE.md) · [Model metrics and confusion matrices](wardrobe.json)

## Try it

In VS Code open the folder containing this README and press **Ctrl+Shift+B** to run **Run Wardrobe Watcher**. The task opens the local app, reusing the server if already running. Refresh the browser after editing JavaScript or CSS. Restart the server for Python changes.

On this Windows computer double-click **Try-Wardrobe.cmd**. It opens [Identify](http://127.0.0.1:8765/) in your default browser. Open [Closet](http://127.0.0.1:8765/#closet) to try the inventory immediately. If the server is already running, the same links work directly.

For a terminal launch, use `uv run --python 3.11 --script demo.py --open` from this folder. The first run on a new computer needs [uv](https://docs.astral.sh/uv/) and an internet connection for Python and three libraries. After setup, the scanner and closet work offline. Stop a terminal session with Ctrl+C. The packaged model runs on CPU. Training packages, a GPU and API keys are unnecessary for the demo.

1. **Try the example closet.** Select the Oxford shirt to swap out the white tee. Select the jacket to make it the focus. Try a color, then **Style this piece** and **Next idea**. Use **Take off** to remove the focused item from the board. **Save look** remembers the pieces and preview colors.
2. **Add your own clothes.** Use **Open my closet** or **+ Add piece**. New pieces go to your personal inventory. Enter them manually or scan with **Identify**. The example closet has separate storage.
3. **Check the prediction.** The included jacket illustrates a real error. The classifier ranks Long sleeve first and Outerwear second. Select **Outerwear** to change the description to “olive jacket.” Upload a JPEG, PNG or WebP, or choose **Use camera** and then **Capture**. Frame one whole garment. Use **Save to closet** and check the name, category and color before saving.
4. **Mix what you own with ideas.** Each piece can be owned or on the wish list. The pencil edits its details or moves it between lists. **Style this piece** starts with owned additions. The wish list option prioritizes one possible purchase. If there are too few pieces for a complete look, preview suggestions for the gaps. Save them only if useful. The board layers actual photo cutouts and uses illustrations for pieces without photos. Size, drape and fit are approximate.
5. **Search only when you want to.** Edit the search description before leaving the scanner. Amazon and eBay open US results. Shopify can return up to eight product previews and direct listing links. Choose **Save to wish list** under a listing to keep its URL or paste another store's URL into the piece editor. **Shop piece** also works from the board. Results are candidates and may change or disappear. Shopping searches require internet. The optional Shopify test integration has [shared rate limits](https://shopify.dev/docs/agents/profiles/auth-and-rate-limiting).

### Find a specific garment

After uploading or capturing one photo, choose **Find brand & model locally**. This uses the dedicated scratch-trained retrieval model. It shows five historical catalog candidates, thumbnails, available codes and search links. If the category prediction is incorrect, choose **Search all categories**. In the closet use **Find similar → Find brand & model locally**. Only **Use search text** copies a suggestion to the scanner. This local search makes no network requests beyond the local server. It works best for images resembling the indexed product photos. It cannot identify a model missing from the catalog or prove an item's authenticity.

[Dataset credits and training instructions](CATALOG.md) · [Measured retrieval results](similarity.json)

After scanning, check the estimated color, texture, shape and category. Edit the description to correct errors. **Read a tag photo locally** accepts a separate label close-up using Windows PowerShell 5.1 and installed Windows OCR languages. Check the brand, style code and size, or enter them manually. A photo without a scale cannot establish garment measurements.

Use **Review photo for visual search** to inspect the crop. Only **Send to Shopify** transmits that crop. Matching codes in listing titles or URLs and listed size options influence ranking. Neither proves a match or stock. For a different color, preview a swatch and choose **Shop piece**. Old items can be edited and saved again to calculate local texture and shape features.

### Garment cutouts

Adjust **Smooth wrinkles** from 0% to 100% in worn view. The default is 55%. The filter reduces local shadows and highlights while retaining fine texture and the cutout boundary. Lower it for intentional pleats, ribbing, printing or stripes. It cannot reconstruct fabric hidden in a fold. The setting is saved per outfit. The inventory image, flat view, original photo and search input are unaffected.

The board defaults to a worn preview using your cutout texture. Switch to **Show flat lay** to compare. Pair an outerwear photo with a top or dress to open or close the jacket. These choices are stored with each saved look. The preview works best with front-facing, unfolded garments and sleeves separated from the torso. It can stretch graphics, seams and folds or misplace cuffs. It does not simulate the physical properties of fabric.

The board automatically centers cutouts, scales them to a shared body outline and places shoes at the cuffs of long pants. Photograph shoes side by side, toes down with a little space between them. If the pair cannot be separated confidently it stays together. Choose **Adjust fit → Auto-align → Save alignment** to remove an earlier manual adjustment. The preview estimates proportions from the silhouette and category. It cannot infer physical measurements or drape.

Lay one piece flat on a contrasting background, leave the edges visible and take the photo straight on. **Save to closet** runs the segmentation model. The checkerboard shows what was removed. Drag with **Erase** to remove leftover pixels, or **Restore** to recover a sleeve or other missing detail. Undo keeps up to eight edits during the session. Reset returns to the mask you opened. **Save piece** keeps the cutout and a resized copy of the original in the browser. Backups contain both.

For photos saved before this feature, select the item, open the pencil editor and save the new cutout. Select **Adjust fit** to position or resize a photo piece across all looks. Color previews change only the displayed copy. The model is intended for one garment or a pair of shoes. People, hangers, overlapping items, transparent fabric and similar-colored backgrounds can need manual cleanup.

### Storage and privacy

Photos and camera samples go to the Python process on this computer at `127.0.0.1`. The app keeps the camera feed local. Confirming **Send to Shopify** shares a resized garment crop and query for one search. Text lookups send the query alone. Product thumbnails load from Shopify. Windows OCR runs locally and discards the tag image. Review the recognized text before searching. Saving a scanned piece keeps a small JPEG and its visual features in this browser's IndexedDB. Selecting a store shares the search phrase with that provider. Keep private notes out of names used as search terms.

The closet is tied to this browser profile and address. Use one tab for editing. Use **Back up** in the personal closet before clearing browser data or moving computers. The JSON backup includes images and URLs in plain text. **Restore** validates the file, then asks before replacing the personal closet. There is no sign-in, cloud sync or automatic retraining from saved photos.

## What the model has demonstrated

Three approaches ran locally with the same ten labels and dataset splits. The selected custom CNN uses randomly initialized weights and a 160 × 160 input. The pretrained comparator was a frozen [MobileNetV3 Large](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_large.html) feature extractor with a new linear head. The clothing and cutout networks were trained from scratch. The optional label reader uses Windows OCR.

| Approach | First guess correct | Correct within three guesses | Macro F1 |
| --- | ---: | ---: | ---: |
| Hand-coded gradients, color and a small neural network | 70.70% | 91.13% | 68.20% |
| Frozen MobileNetV3 and linear head | 85.75% | 98.39% | 82.37% |
| **Custom CNN, exported ONNX model** | **88.71%** | **98.92%** | **87.56%** |

**330 of 372** test images had a correct first guess. **368 of 372** had the correct label among the three choices. Macro F1 gives each category equal weight. The model correctly identified only 7 of 12 hats and 30 of 38 outerwear items on the first guess. Small class counts and the absence of a separate phone-camera study limit what these numbers predict. This is one comparison with different inputs and training methods. It does not establish that custom models generally outperform pretrained ones.

The supported classes are dresses, hats, long sleeves, outerwear, pants, shirts, shoes, shorts, skirts and T-shirts. Percentages in the demo are relative model scores among those classes. They are uncalibrated. They do not measure brand, color, exact product identity, online match quality or outfit compatibility. Still photos use masked palette estimates. Live frames use a center sample. **Find similar** compares dedicated 192-value product embeddings for newly saved photos and falls back to the older classifier features for previous inventory. Re-save older photos to calculate the new vectors.

### Training and reproducibility

The [CC0 clothing dataset](https://github.com/alexeygrigorev/clothing-dataset-small/tree/11961516512414bf9f6c150a832cfd21b54a6b54) has 3,068 training, 341 validation and 372 test images. Use its published splits. The included `sample.jpg` is the unmodified validation photo `outwear/2160a577-406a-4812-ada2-2a3cb30c2ba8.jpg`. No user camera data was used for training.

The training run used Python 3.11, PyTorch 2.11.0 with CUDA 12.8 on an RTX 5080, torchvision 0.26.0, NumPy 2.4.6, Pillow 13.0.0, ONNX 1.24.0 and ONNX Runtime 1.32.0. Reproduce with [PyTorch appropriate to the training machine](https://pytorch.org/get-started/locally/). Use an isolated environment for training. The following commands write new results to a separate folder and leave the shipped weights intact.

```powershell
$dataset = Join-Path $env:TEMP 'wardrobe-watcher-cc0-a2c0c0.zip'
if (-not (Test-Path -LiteralPath $dataset)) {
  Invoke-WebRequest -Uri 'https://codeload.github.com/alexeygrigorev/clothing-dataset-small/zip/11961516512414bf9f6c150a832cfd21b54a6b54' -OutFile $dataset
}
New-Item -ItemType Directory -Force -Path runs | Out-Null
python baseline.py $dataset --save runs/baseline.npz
python train.py $dataset --size 96 --seed 42 --batch 96 --epochs 65 --out runs/trial96
python train.py $dataset --size 128 --seed 17 --batch 80 --epochs 60 --out runs/trial128
python train.py $dataset --size 160 --seed 84 --batch 56 --epochs 52 --out runs/trial160
python train.py $dataset --size 160 --out runs/trial160 --export-only --test
python benchmark.py $dataset
```

The last command downloads comparison weights on first use. The CNN uses four residual stages, augmented inputs, averaged weights and mirrored predictions. Checkpoints were selected by the mean of validation accuracy and macro F1. Validation top-1 was 89.15%, 89.74% and 90.32% for the three runs. Averaging all three gave 90.03%. The 160-pixel model from epoch 29 won on validation, then the exported graph was evaluated on test photos. GPU runs can vary. `wardrobe.pt` is the training checkpoint, `wardrobe.onnx` is the deployed graph and `wardrobe.json` supplies labels, dimensions and measurements.

### Developer checks

**Reproduce segmentation training.** In the training environment above, install `opencv-python-headless==5.1.0.95` for mask preparation only. Use the same dataset ZIP as the classifier. The following training command replaces the local cutout model files, so use a separate working copy to preserve the shipped run.

```powershell
$masks = Join-Path $env:TEMP 'wardrobe-masks.npz'
python prepare_masks.py $dataset $masks
python train_cutout.py $masks --epochs 35
python check_cutout.py $dataset
```

The U-Net has 921,921 parameters initialized from scratch. GrabCut and quality filters produced 2,851 approximate masks from training photos. The training code adds geometric and color changes and randomized replacement backgrounds. At inference the CPU averages original and mirrored predictions and refines edges using brightness. The mean intersection over union was 0.930 on six hand-outlined test images in `check_cutout.py`. This small check uses coarse polygons, not a representative accuracy benchmark. Masks can still capture floor between pant legs or miss fine details.

With Node 22.2 or newer, run `node --test wardrobe-engine.test.cjs alignment.test.cjs details.test.cjs drape.test.cjs` and `node catalog-check.mjs` for offline tests. Optional live tests use `--live` for fixed text, `--sample-image` for a synthetic green jacket or `--combined` for both. No user photos are accepted by the test script.


