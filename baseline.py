"""CPU clothing experiment. Run python baseline.py DATASET_FOLDER_OR_ZIP [--save model.npz].

Requires NumPy and Pillow. The folder or ZIP must contain train, validation
and test directories, each with a folder per class. No weights are downloaded.
"""
import argparse
import os
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

# Small matrix products are often faster with one thread per process.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
from PIL import Image, ImageOps


def features(rgb):
    """Summarize unsigned edge directions at two scales, plus coarse color."""
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    dy, dx = np.gradient(gray)
    magnitude = np.hypot(dx, dy)
    angle = np.arctan2(dy, dx) * (9 / np.pi)
    low = np.floor(angle).astype(int)
    fraction = angle - low
    row, col = np.indices(gray.shape)
    cell = ((row // 8) * 8 + col // 8) * 9
    hist = np.zeros(8 * 8 * 9)
    for offset, weight in [(0, 1 - fraction), (1, fraction)]:
        bins = cell + (low + offset) % 9
        hist += np.bincount(bins.ravel(), (magnitude * weight).ravel(), minlength=hist.size)
    fine = hist.reshape(8, 8, 9)
    coarse = fine.reshape(4, 2, 4, 2, 9).sum(axis=(1, 3))
    blocks = [np.sqrt(h / (h.sum(axis=2, keepdims=True) + 0.2)) for h in (fine, coarse)]
    blocks.append(rgb.reshape(4, 16, 4, 16, 3).mean(axis=(1, 3)))
    return np.concatenate([b.ravel() for b in blocks]).astype(np.float32)


def load(path):
    data = {"train": [], "validation": [], "test": []}
    archive = ZipFile(path) if path.is_file() else None
    try:
        names = archive.namelist() if archive else [p.relative_to(path).as_posix() for p in path.rglob("*")]
        for name in sorted(names):
            parts = PurePosixPath(name).parts
            if len(parts) < 3 or parts[-3] not in data or not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            split, label, _ = parts[-3:]
            with (archive.open(name) if archive else (path / name).open("rb")) as f, Image.open(f) as im:
                im.draft("RGB", (64, 64))
                img = ImageOps.exif_transpose(im).convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
                rgb = np.asarray(img, dtype=np.float32) / 255
            data[split].append((label, features(rgb), features(rgb[:, ::-1])))
    finally:
        if archive:
            archive.close()
    if not all(data.values()):
        raise ValueError("Expected images in train/<class>, validation/<class> and test/<class>")
    labels = sorted({row[0] for row in data["train"]})
    if len(labels) < 2:
        raise ValueError("Need at least two training classes")
    splits = []
    for split, rows in data.items():
        print(f"{split}: {len(rows)} photos")
        splits.append((np.array([r[1:] for r in rows]), np.array([labels.index(r[0]) for r in rows])))
    return labels, splits


def scores(x, params):
    w, b, v, c = params
    return (np.maximum(0, x @ w + b) @ v + c).mean(axis=1)  # original and mirror


def train(x, y, val_x, val_y, k):
    rng = np.random.default_rng(42)
    d, h = x.shape[-1], 96
    params = [rng.normal(0, (2 / d) ** 0.5, (d, h)), np.zeros(h),
              rng.normal(0, (1 / h) ** 0.5, (h, k)), np.zeros(k)]
    params = [a.astype(np.float32) for a in params]
    velocity = [np.zeros_like(a) for a in params]
    w, b, v, c = params
    best_acc = -1
    for epoch in range(1, 31):
        order = rng.permutation(len(y))
        for start in range(0, len(y), 64):
            idx = order[start:start + 64]
            batch = x[idx, rng.integers(2, size=len(idx))]
            hidden = np.maximum(0, batch @ w + b)
            logits = hidden @ v + c
            delta = np.exp(logits - logits.max(axis=1, keepdims=True))
            delta /= delta.sum(axis=1, keepdims=True)
            delta[np.arange(len(idx)), y[idx]] -= 1
            delta /= len(idx)
            back = (delta @ v.T) * (hidden > 0)
            grads = [batch.T @ back + 0.0005 * w, back.sum(axis=0),
                     hidden.T @ delta + 0.0005 * v, delta.sum(axis=0)]
            for a, speed, grad in zip(params, velocity, grads):
                speed *= 0.9
                speed += grad
                a -= (0.015 if epoch <= 20 else 0.003) * speed
        acc = (scores(val_x, params).argmax(axis=1) == val_y).mean()
        if acc > best_acc:
            best_acc, best_epoch = acc, epoch
            best = [a.copy() for a in params]
    print(f"Best validation top-1: {best_acc:.2%} at epoch {best_epoch}/30")
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--save", type=Path, help="Optional output .npz for the selected weights and preprocessing")
    args = parser.parse_args()
    labels, ((x, y), (vx, vy), (tx, ty)) = load(args.dataset)
    mean = x.mean(axis=(0, 1))
    scale = x.std(axis=(0, 1)).clip(min=0.01)
    model = train((x - mean) / scale, y, (vx - mean) / scale, vy, len(labels))
    if args.save:
        np.savez(args.save, labels=labels, mean=mean, scale=scale,
                 w=model[0], b=model[1], v=model[2], c=model[3])
    ranked = np.argsort(-scores((tx - mean) / scale, model), axis=1)
    hits = ranked == ty[:, None]
    majority = np.bincount(y).argmax()
    print(f"Test majority ({labels[majority]}): {(ty == majority).mean():.2%}")
    print(f"Test top-1: {hits[:, 0].mean():.2%}   top-3: {hits[:, :3].any(axis=1).mean():.2%}")
    print(f"{'Class':16} {'N':>5} {'Precision':>10} {'Recall':>9} {'F1':>9}")
    f1s = []
    for i, label in enumerate(labels):
        true, pred = ty == i, ranked[:, 0] == i
        n, p, tp = true.sum(), pred.sum(), (true & pred).sum()
        f1s.append(2 * tp / max(1, n + p))
        print(f"{label:16} {n:5} {tp / max(1, p):10.2%} {tp / max(1, n):9.2%} {f1s[-1]:9.2%}")
    print(f"Test macro F1: {np.mean(f1s):.2%}")


if __name__ == "__main__":
    main()
