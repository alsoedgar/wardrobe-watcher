# Wardrobe Watcher architecture and build plan

**Keep the closet useful with the internet disconnected.** On existing hardware, the core can run without a subscription, a hosted database or a per-photo charge. Train the vision model locally. Let each device do its own recognition and outfit ranking. Make online shopping a separate action that can fail without interrupting the closet.

Imagine photographing an olive jacket. Confirm “outerwear” and “olive,” then try it with your cream shirt, dark jeans and sneakers. Swap the shirt for blue on the board. If you like that combination, look for a blue shirt in your closet first. Only open a store if you want to buy one.

## How the parts connect

```text
Camera frame or photo
         ↓
Local vision model → top three categories + visual features
         ↓
Confirm piece, color and name
         ├─ Save as owned or wanted → IndexedDB ↔ local backup
         ├─ Find substitutes → similar pieces for the same role
         ├─ Build an outfit → ranked combinations → editable board
         └─ Shop on request → retailer search or optional catalog
```

### Capture and recognition

**Current path.** The browser in `demo.html` sends one JPEG at a time to `demo.py` on the same computer. The CPU runs `wardrobe.onnx` and returns category scores and a 192-number vector describing the image. Keep the camera preview smooth by skipping frames while a prediction is running. Stop camera tracks on capture, cancellation or leaving the page. Offer file upload if camera permission is denied.

The model expects one garment. Show the three leading guesses and let the user correct them. The percentages compare ten known categories. An unfamiliar item can still score highly. The center color sample can pick up a logo or background, so keep the swatch editable.

**Phone path.** Replace the local HTTP prediction call with the same input and output contract in a browser worker. Bundle [ONNX Runtime Web](https://onnxruntime.ai/docs/get-started/with-javascript/web.html) using WebAssembly for CPU inference. Match the current 160 × 160 bilinear RGB resize and 0–255 input range. Cache the interface, runtime, model and label file together as a versioned installable web app. Use HTTPS for phone [camera access](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia). Keep the desktop server bound to loopback. If a phone struggles, analyze a single captured frame.

### Closet, matching and outfit ideas

`closet-store.js` writes the pieces and looks of a closet together in one IndexedDB transaction. The example closet has its own record so trying an outfit does not add anything to a user's personal collection. Backups cover the personal closet. This prototype rewrites the whole record, so use one open tab for edits. When wardrobes grow, move photos to a separate blob store and update individual records in transactions.

| Record | Contents |
| --- | --- |
| Piece | ID, name, category, color, owned or wanted, optional JPEG, product link and visual vector |
| Look | ID, name, piece IDs and any preview color changes |

Treat a browser profile on one site as one closet. Keep camera frames temporary. Save a photo only when the user chooses to keep the piece. Back up before moving devices or clearing site data. The JSON can contain private photos and links. Validate imports before replacing the closet. Browsers can reclaim local storage. [Storage limits and eviction](https://developer.mozilla.org/en-US/docs/Web/API/Storage_API/Storage_quotas_and_eviction_criteria)

Use two separate rankings in `wardrobe-engine.js`.

- **Find similar** compares items in the same role, such as tops. Rank by category and cosine similarity between visual vectors. Local ranking also considers color, masked widths, directional texture, pattern and tag details. The image vector may still reflect color. Two manually entered items have no image evidence. Their order is a rough category match.
- **Style this piece** keeps the selected item fixed. Combine a top and bottom or a dress with shoes. Include a hat or jacket when selected. Score pairs using neutrals, related shades and contrast, then show up to three combinations with short explanations. Start with owned pieces. A selected wishlist item counts as the single potential purchase in ranked looks. If no outfit qualifies, a separate preview can propose multiple missing pieces. Save those to the wish list only on confirmation.

Next, add occasion, weather, budget and excluded items as filters. Let users lock a favorite piece and swap one other slot. Use saves and skips to adjust preference weights locally. Keep the suggestions explainable, especially when users prefer clashing colors.

### A person-free preview

When a scanned piece is saved, `cutout.js` posts a resized JPEG to the loopback `/mask` route. A separate scratch-trained U-Net in `cutout.onnx` produces an alpha mask. The editor keeps an original JPEG and a transparent PNG, preserving space for erase and restore edits. The board crops to visible bounds at render time, layers pieces by slot and applies per-piece position and scale. Color previews preserve variation in brightness. The SVG drawings in `pieces.js` cover manual items and wish list suggestions. In worn mode drape.js samples the original pixels along curved body and sleeve profiles, adds shading and separates jacket panels over tops. This is a 2D approximation and cannot predict physical fit.

## Shopping and evidence

The offline route is independent of retailer search. The browser posts a JPEG to the local /match endpoint. A 64-pixel residual encoder compares masked and unmasked views against the multiview catalog index and groups embeddings by listing. Local candidates retain their source product titles and IDs. Only user-confirmed selections affect the search field. See [catalog documentation](CATALOG.md) for data sources, evaluation and limitations.

The prototype offers editable US Amazon and eBay text searches. Users can save a product URL after choosing a listing. For direct product links, the Shopify button sends the visible description through the local `/listings` endpoint. The server requests eight products and selects the first eligible HTTPS variant link for each. Shopify supplies the initial order. The browser prioritizes possible style-code matches and listed sizes. The app cannot verify a particular product, price or size from a photo.

| Result label | Evidence required |
| --- | --- |
| Verified item | A product identifier from the tag or receipt agrees with the listing and selected variant. |
| Another color | The retailer groups the shade under the same product or style ID. |
| Similar item | A catalog candidate resembles the photo or description. Show the retailer and direct product URL. |
| Search results | A link runs a query. There is no confirmed listing yet. |

Shopify supports [text and image similarity](https://shopify.dev/docs/agents/catalog/global-catalog-extension). The development check in `catalog-check.mjs` tried a synthetic olive jacket. Image alone returned three shirts. Adding the garment description returned three jacket links. One illustration cannot establish accuracy. The /visual route requires a separate confirmed search in the UI. The app previews the crop and re-encodes it without metadata. The /tag route passes JPEG bytes to local Windows OCR through stdin. Never stream video to a retailer.

Before public deployment, replace Shopify’s example profile with the app’s [own catalog profile](https://shopify.dev/docs/agents/catalog/global-catalog) and authenticate. Shopify warns against relying on [shared anonymous limits](https://shopify.dev/docs/agents/profiles/auth-and-rate-limiting) in production. A second path is to import a small merchant-authorized catalog with product and variant IDs, colors, photos and URLs. If image processing is allowed, encode each photo once using the local model and compare normalized vectors within a category. This enables local visual matching without any live API calls. Coverage is limited to the catalog.

Filter by market, availability and requested size or budget when supplied. Preserve the provider’s HTTPS variant URLs. Show when offers were checked and let the shopper verify current stock and price. On failure or throttling, return to text links.

Amazon’s [US Creators API prerequisites](https://affiliate-program.amazon.com/creatorsapi/docs/en-us/introduction) include qualifying sales. Keep Amazon content out of training and automated analysis under its [program policies](https://affiliate-program.amazon.com/help/operating/policies). [eBay production access](https://developer.ebay.com/api-docs/buy/static/buy-requirements.html) requires approval. Leave gated integrations off until eligible. Keep any future secrets off client devices.

## Next experiments, in order

These are proposed timeboxes for one developer. Stop each experiment at its checkpoint and keep the simpler path if it falls short.

| Timebox | Work and decision |
| --- | --- |
| 2 days | Photograph 50 unseen garments twice under different lighting. Report top-three accuracy, errors by category and correction count separately from the [CC0 training dataset](https://github.com/alexeygrigorev/clothing-dataset-small). Keep manual correction available. |
| 1 week | Test the browser worker on two phones. Compare predictions with desktop on identical inputs, measure slow frames and memory, then restart offline and restore a backup. Retain desktop mode if the browser fails. |
| 1–2 weeks | Collect multiple views of each consenting contributor’s garments. Keep each garment in one split. Train the existing encoder with an additional [similarity loss](https://keras.io/examples/vision/metric_learning/) that brings matching views closer and separates lookalikes. On unseen garments measure how often the same piece appears in the first five results. Keep the simpler ranking unless this improves. Version vectors and recompute them when the model changes. |
| 1–2 weeks | Extend the six-image cutout check with 100 independently traced photos. Compare mask overlap and correction time by garment type, lighting and background. Keep corrected training examples separate from evaluation. |
| 3 days | Test 20 shopping examples, including unavailable items and different shades. Count useful links among the first three. Reject any release that labels an unsupported match as verified. |

Keep training from scratch as the default. Compare a pretrained challenger only on the same held-out examples. Decide beforehand what improvement justifies the extra download and memory. No paid service is required for the local path. Hardware, electricity, connectivity, public hosting and third-party catalog access remain separate costs or constraints.

