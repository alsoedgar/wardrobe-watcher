"""Train a compact, randomly initialized clothing CNN and export the validation winner."""
import argparse
import copy
import io
import json
import math
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(width, width, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(width), nn.SiLU(),
                                    nn.Conv2d(width, width, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(width))

    def forward(self, x):
        return F.silu(x + self.layers(x))


class WardrobeNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        layers = []
        channels = 3
        for width in (32, 64, 128, 192):
            layers += [nn.Conv2d(channels, width, 3, padding=1, bias=False), nn.MaxPool2d(2),
                       nn.BatchNorm2d(width), nn.SiLU(), Residual(width)]
            channels = width
        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.classifier = nn.Sequential(nn.BatchNorm1d(channels), nn.Dropout(0.2), nn.Linear(channels, classes))

    def forward(self, x):
        z = self.encoder(x)
        return self.classifier(z), z


class Predict(nn.Module):
    """One graph for training evaluation and release. Input is float32 NCHW RGB, 0..255."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, rgb):
        x = (rgb.float() - 127.5) / 64
        logits, z = self.net(torch.cat((x, x.flip(3)), 0))
        a, b = logits.chunk(2)
        u, v = z.chunk(2)
        return (a + b) / 2, F.normalize(u + v, dim=1)


def load_zip(path, size, device):
    splits = {s: [] for s in ("train", "validation", "test")}
    with ZipFile(path) as reader:
        for name in sorted(reader.namelist()):
            parts = PurePosixPath(name).parts
            if len(parts) < 3 or parts[-3] not in splits or not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            with Image.open(io.BytesIO(reader.read(name))) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
                splits[parts[-3]].append((parts[-2], np.asarray(rgb)))
    labels = sorted({label for label, _ in splits["train"]})
    result = {}
    for key, rows in splits.items():
        images = torch.as_tensor(np.stack([rgb for _, rgb in rows]), device=device).permute(0, 3, 1, 2)
        target = torch.tensor([labels.index(label) for label, _ in rows], device=device)
        result[key] = images, target
    return labels, result


def augment(images):
    x = (images.float() - 127.5) / 64
    b, _, h, w = x.shape
    def rnd(*shape):
        return torch.rand(b, *shape, device=x.device)
    angle = (rnd() - 0.5) * 0.42
    zoom = 0.82 + 0.28 * rnd()
    cosine, sine = angle.cos() * zoom, angle.sin() * zoom
    flip = torch.sign(rnd() - 0.5)
    affine = torch.stack([flip * cosine, -sine, (rnd() - 0.5) * 0.24,
                          flip * sine, cosine, (rnd() - 0.5) * 0.24], 1).view(b, 2, 3)
    grid = F.affine_grid(affine, x.size(), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    x = torch.lerp(x, x.mean(1, keepdim=True), rnd(1, 1, 1).pow(4))
    x = x * (0.75 + 0.5 * rnd(1, 1, 1)) + 0.6 * (rnd(1, 1, 1) - 0.5) + 0.2 * (rnd(3, 1, 1) - 0.5)
    # Occasionally hide a small square, as a hand or folded sleeve might.
    axis = torch.arange(w, device=x.device) / w
    patch = ((axis - rnd(1)).abs() < 0.10)[:, :, None] & ((axis - rnd(1)).abs() < 0.10)[:, None, :]
    return x.clamp_(-2, 2).masked_fill((patch & (rnd(1, 1) < 0.3))[:, None], 0)


@torch.no_grad()
def predict(net, x, bs):
    inference = Predict(net.eval())
    return torch.cat([inference(batch)[0] for batch in x.split(bs)])


def metrics(logits, target, labels):
    ranked = logits.argsort(1, descending=True)
    n = len(labels)
    cm = torch.bincount(target * n + ranked[:, 0], minlength=n*n).reshape(n, n).cpu().numpy()
    f1 = 2 * cm.diagonal() / (cm.sum(0) + cm.sum(1)).clip(min=1)
    return dict(n=len(target), top1=float(np.trace(cm) / len(target)),
                top3=float((ranked[:, :3] == target[:, None]).any(1).sum().item() / len(target)),
                macro_f1=float(f1.mean()), confusion_true_by_predicted=cm.tolist())


def train(args, labels, dataset, device):
    x, y = dataset["train"]
    vx, vy = dataset["validation"]
    net = WardrobeNet(len(labels)).to(device, memory_format=torch.channels_last)
    print("Training", sum(p.numel() for p in net.parameters()), "parameters on", device)
    avg = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.025)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.003, pct_start=0.1,
                epochs=args.epochs, steps_per_epoch=math.ceil(len(x)/args.batch))
    best = -1
    for epoch in range(1, args.epochs + 1):
        net.train()
        for ids in torch.randperm(len(x), device=device).split(args.batch):
            if len(ids) == 1:
                ids = ids.repeat(2)
            batch = augment(x[ids]).contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()):
                logits, _ = net(batch)
                loss = F.cross_entropy(logits, y[ids], label_smoothing=0.06)
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                rate = 0.10 if epoch < 5 else 0.025
                torch._foreach_lerp_(list(avg.parameters()), [p.detach() for p in net.parameters()], rate)
                for a, b in zip(avg.buffers(), net.buffers()):
                    if a.is_floating_point():
                        a.lerp_(b, rate)
        val = metrics(predict(avg, vx, args.batch), vy, labels)
        quality = (val["macro_f1"] + val["top1"]) / 2
        if quality > best:
            best, selected = quality, epoch
            torch.save(dict(state=avg.state_dict(), labels=labels, size=args.size,
                            epoch=epoch, validation=val, seed=args.seed), args.out.with_suffix(".pt"))
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f'Epoch {epoch:3d}   validation top-1 {val["top1"]:.2%}   macro F1 {val["macro_f1"]:.2%}   best epoch {selected}', flush=True)


def export(args, labels, data):
    import onnxruntime as ort
    cp = torch.load(args.out.with_suffix(".pt"), map_location="cpu", weights_only=True)
    assert cp["labels"] == labels and cp["size"] == args.size
    net = WardrobeNet(len(labels))
    net.load_state_dict(cp["state"])
    graph = Predict(net).eval()
    sample = data["validation"][0][:1].cpu().float()
    dest = args.out.with_suffix(".onnx")
    torch.onnx.export(graph, sample, str(dest), input_names=["rgb"], output_names=["logits", "embedding"],
                      opset_version=17, dynamo=False)
    session = ort.InferenceSession(str(dest), providers=["CPUExecutionProvider"])
    for batch in data["validation"][0][:5].cpu().float().split(1):
        with torch.no_grad():
            ref = graph(batch)
        outputs = session.run(None, {"rgb": batch.numpy()})
        for expect, result in zip(ref, outputs):
            np.testing.assert_allclose(expect.numpy(), result, atol=1e-4, rtol=1e-4)
    report = {k: v for k, v in cp.items() if k != "state"}
    report["input"] = "float32 RGB [1,3,size,size], 0..255, direct bilinear resize"
    print("ONNX verification passed. Selected validation epoch", cp["epoch"])
    if args.test:
        tx, ty = data["test"]
        scores = np.concatenate([session.run(["logits"], {"rgb": x.numpy()})[0]
                                 for x in tx.float().cpu().split(1)])
        report["test"] = metrics(torch.from_numpy(scores), ty.cpu(), labels)
        print("Held-out ONNX results", report["test"])
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("zip", type=Path)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--size", type=int, default=96)
    p.add_argument("--epochs", type=int, default=65)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("wardrobe"))
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--test", action="store_true", help="Evaluate final ONNX on the held-out split")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.export_only else "cpu")
    labels, dataset = load_zip(args.zip, args.size, dev)
    if not args.export_only:
        train(args, labels, dataset, dev)
    export(args, labels, dataset)
