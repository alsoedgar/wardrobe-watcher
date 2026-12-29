"""Compare a frozen ImageNet model with the scratch clothing classifiers.

Run python benchmark.py DATASET.zip [--save head.pt] with PyTorch, torchvision,
NumPy and Pillow. First use downloads torchvision's official MobileNetV3 weights
if uncached. No images or results are uploaded.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large


def index(archive):
    splits = {"train": [], "validation": [], "test": []}
    for name in sorted(archive.namelist()):
        parts = PurePosixPath(name).parts
        if len(parts) >= 3 and parts[-3] in splits and name.lower().endswith((".jpg", ".jpeg", ".png")):
            splits[parts[-3]].append((name, parts[-2]))
    labels = sorted({label for _, label in splits["train"]})
    if not all(splits.values()) or len(labels) < 2:
        raise ValueError("Expected train/<class>, validation/<class> and test/<class> in ZIP")
    return labels, splits


@torch.no_grad()
def extract(archive, rows, labels, backbone, device, transform):
    def read(entry):
        with Image.open(BytesIO(archive.read(entry[0]))) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            return np.asarray(rgb.resize((224, 224), Image.Resampling.BILINEAR))

    # Keep the whole garment in frame. Only the pixel normalization comes
    # from the weights preset, which would otherwise crop the image center.
    mean = torch.tensor(transform.mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(transform.std, device=device).view(1, 3, 1, 1)
    chunks = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(rows), 32):
            pixels = np.stack(list(pool.map(read, rows[start:start + 32])))
            x = torch.from_numpy(pixels).to(device).permute(0, 3, 1, 2)
            x = (x.float() / 255 - mean) / std
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                out = backbone(torch.cat([x, x.flip(-1)]))
            chunks.append(torch.stack(out.float().chunk(2), dim=1))
    y = torch.tensor([labels.index(label) for _, label in rows], device=device)
    return torch.cat(chunks), y


def fit(train, validation, classes):
    x, y = train
    vx, vy = validation
    mean = x.mean(dim=(0, 1))
    std = x.std(dim=(0, 1), unbiased=False).clamp_min(1e-4)
    x, vx = (x - mean) / std, (vx - mean) / std
    head = nn.Linear(x.size(-1), classes).to(x.device)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    opt = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.05)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    best = -1
    for epoch in range(1, 31):
        for ids in torch.randperm(len(y), device=y.device).split(64):
            view = torch.randint(2, ids.shape, device=y.device)
            logits = head(x[ids, view])
            loss = nn.functional.cross_entropy(logits, y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        lr.step()
        with torch.no_grad():
            pred = head(vx).mean(dim=1).argmax(dim=1)
            acc = (pred == vy).float().mean().item()
            if acc > best:
                best, chosen = acc, epoch
                state = {k: t.clone() for k, t in head.state_dict().items()}
    print(f"Best validation top-1: {best:.2%} at epoch {chosen}/30")
    head.load_state_dict(state)
    return head.eval(), mean, std


@torch.no_grad()
def report(test, model, labels):
    x, y = test
    head, mean, std = model
    scores = head((x - mean) / std).mean(dim=1)
    rank = scores.argsort(dim=1, descending=True)
    hits = rank == y[:, None]
    print(f"Test top-1: {hits[:, 0].float().mean():.2%}   top-3: {hits[:, :3].any(dim=1).float().mean():.2%}")
    k = len(labels)
    cm = torch.bincount((y * k + rank[:, 0]).cpu(), minlength=k * k).reshape(k, k)
    f1 = 2 * cm.diag() / (cm.sum(0) + cm.sum(1)).clamp_min(1)
    for label, n, score in zip(labels, cm.sum(1), f1):
        print(f"{label:16} n={n:4}   F1 {score:.2%}")
    print(f"Test macro F1: {f1.mean():.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--save", type=Path, help="Save linear head, scaling and labels only")
    args = parser.parse_args()
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = MobileNet_V3_Large_Weights.DEFAULT
    print(f"Frozen {weights} on {device}", flush=True)
    with ZipFile(args.dataset) as archive:
        labels, splits = index(archive)
        backbone = mobilenet_v3_large(weights=weights)
        backbone.classifier = nn.Identity()
        backbone.requires_grad_(False).eval().to(device, memory_format=torch.channels_last)

        def features(split):
            print(f"{split}: {len(splits[split])} photos", flush=True)
            return extract(archive, splits[split], labels, backbone, device, weights.transforms())

        model = fit(features("train"), features("validation"), len(labels))
        if args.save:
            head, mean, std = model
            torch.save({"weights": weights.name, "labels": labels, "mean": mean.cpu(),
                        "std": std.cpu(), "head": head.cpu().state_dict()}, args.save)
            head.to(device)
        report(features("test"), model, labels)


if __name__ == "__main__":
    main()
