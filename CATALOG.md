# Catalog sources and reproducibility

This local research catalog contains resized 64 × 64 previews, selected listing fields and computed vectors. Photos were decoded, resized, deduplicated by pixel content and JPEG encoded for display. The listed titles can include abbreviations and mistakes. The catalog is historical and does not establish current product availability. Check image and trademark rights before distributing it.

- [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html), © Amazon.com, [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). Accessed December 29, 2026. We selected footwear products, grouped angles by listing and used the available brand and model fields. An ASIN refers to a listing and can distinguish size variants which may look identical.
- [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) by Param Aggarwal, 2019. The Kaggle dataset metadata lists MIT. The catalog uses the product display name, garment type and Myntra ID. Recurring title prefixes provide weak training labels, not verified brand annotations. A catalog ID is not a manufacturer style code.

## Rebuild

Use Python 3.11 with CUDA PyTorch, NumPy, OpenCV, Pillow, ONNX and ONNX Runtime. Training runs on an NVIDIA GPU. The deployed app uses CPU inference. Local source archives are outside the project in the directory below. To reproduce on another machine, obtain the four inputs from the links below and give them the indicated names.

| Input | Source |
| --- | --- |
| styles.zip | [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) |
| images.tar | [ABO small images](https://amazon-berkeley-objects.s3.amazonaws.com/archives/abo-images-small.tar) |
| listings.tar | [ABO listings](https://amazon-berkeley-objects.s3.amazonaws.com/archives/abo-listings.tar) |
| images.csv.gz | [ABO image map](https://amazon-berkeley-objects.s3.amazonaws.com/images/metadata/images.csv.gz) |

From PowerShell in the project directory with the training environment active, stop the app before replacing the index.

```powershell
$folder = Join-Path $env:LOCALAPPDATA "WardrobeWatcher\abo"
python prepare_similarity.py $folder
python train_similarity.py $folder 32
python train_similarity.py $folder 34 mixed
python refine_similarity.py $folder
python export_similarity.py $folder mixed robust
python check_similarity.py $folder
```

The residual CNN starts with random weights. Stage one trains on pairs of transformed catalog photos. Stage two continues from that checkpoint with additional footwear views. Training combines symmetric contrastive loss with auxiliary brand and category prediction. Only the normalized 192-dimensional embedding is exported. The local server compares full and masked versions of a query with gallery vectors by cosine similarity, groups photo views by listing and returns up to five candidates. The category selector constrains results by default.

Training and validation are separate from the final test. We split by brand plus model number where present, otherwise listing ID. The evaluation enrolls only one reference per product. Test queries are altered references for single-photo products and second catalog angles for multi-view shoes. There is no separate study of phone photos, unknown brands or authenticity. Similar-looking styles and different sizes can be indistinguishable. Training labels and catalog images are never derived from personal closets.

The final 18-epoch refinement mixes equal numbers of single-photo and multi-view pairs, with a 45% chance of JPEG recompression per training image. The checkpoint is selected on validation retrieval. The final report also includes a harder multi-view gallery test. Each second footwear view is recompressed at quality 90 and excluded from the index before scoring. The ranking gives 90% weight to the main view and 10% to the best view, except for near-duplicates. This evaluates the exported encoder without the app's extra background-removal pass. Earlier tests exposed compression and ranking weaknesses that informed these refinements. A fresh phone-photo benchmark is needed before generalizing the results.

## MIT notice for Fashion Product Images (Small)

Copyright (c) 2019 Param Aggarwal

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
