"""Train and benchmark stronger clothing classifiers for Wardrobe Watcher.

Strict rules:
- Exact same CC0 splits (train / validation / test) as train.py.
- Checkpoint selection strictly on validation score: (val_macro_f1 + val_top1) / 2.
- Temperature scaling fit on validation logits only.
- Held-out test evaluated ONCE per final exported ONNX model.
- Every exported ONNX matches demo.py contract:
    input:  rgb  float32 [1, 3, size, size], 0..255, bilinear resize
    output: logits [1, C], embedding [1, D] (L2-normalized), horizontal-flip TTA baked in.
- Writes exclusively inside runs/ (never modifies shipped models).
"""
import argparse
import copy
import io
import json
import math
import os
import time
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFilter, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

from calibrate import (
    DEFAULT_ZIP,
    ROOT,
    evaluate_ood,
    fit_temperature,
    full_metrics,
    make_ood_probes,
    make_session,
    measure_latency_ms,
    rejection_analysis,
    run_ort_logits,
    softmax,
)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_zip_tensors(path: Path, size: int, device: torch.device):
    splits = {s: [] for s in ("train", "validation", "test")}
    with ZipFile(path) as reader:
        for name in sorted(reader.namelist()):
            parts = PurePosixPath(name).parts
            if len(parts) < 3 or parts[-3] not in splits or not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            with Image.open(io.BytesIO(reader.read(name))) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
                splits[parts[-3]].append((parts[-2], np.asarray(rgb, dtype=np.uint8)))
    labels = sorted({label for label, _ in splits["train"]})
    result = {}
    for key, rows in splits.items():
        images = torch.as_tensor(np.stack([rgb for _, rgb in rows]), device=device).permute(0, 3, 1, 2)
        target = torch.tensor([labels.index(label) for label, _ in rows], dtype=torch.long, device=device)
        result[key] = (images, target)
    return labels, result


class SEBlock(nn.Module):
    def __init__(self, width: int, reduction: int = 4):
        super().__init__()
        mid = max(8, width // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(width, mid, 1),
            nn.SiLU(),
            nn.Conv2d(mid, width, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class ResidualSE(nn.Module):
    def __init__(self, width: int, drop_path: float = 0.0):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            SEBlock(width),
        )
        self.drop_path = drop_path

    def forward(self, x):
        h = self.layers(x)
        if self.training and self.drop_path > 0.0:
            keep = 1.0 - self.drop_path
            mask = torch.empty((x.shape[0], 1, 1, 1), dtype=h.dtype, device=h.device).bernoulli_(keep)
            h = h * mask / keep
        return F.silu(x + h)


class WardrobeNetV2(nn.Module):
    """Improved scratch CNN with SE blocks, extra depth in upper stages, and DropPath."""

    def __init__(self, classes: int):
        super().__init__()
        cfg = [(32, 1, 0.0), (64, 1, 0.02), (128, 2, 0.05), (224, 2, 0.08)]
        layers = []
        channels = 3
        for width, n_blocks, dp in cfg:
            layers += [
                nn.Conv2d(channels, width, 3, padding=1, bias=False),
                nn.MaxPool2d(2),
                nn.BatchNorm2d(width),
                nn.SiLU(),
            ]
            for _ in range(n_blocks):
                layers.append(ResidualSE(width, drop_path=dp))
            channels = width
        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(channels),
            nn.Dropout(0.25),
            nn.Linear(channels, classes),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.classifier(z), z


class TorchvisionBackbone(nn.Module):
    """Wraps a torchvision pretrained backbone to return (logits, embedding)."""

    def __init__(self, arch: str, classes: int, pretrained: bool = True):
        super().__init__()
        self.arch = arch
        if arch == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            m = models.efficientnet_b0(weights=weights)
            feat_dim = m.classifier[1].in_features
            self.features = m.features
            self.pool = m.avgpool
            self.head = nn.Sequential(nn.Dropout(0.25), nn.Linear(feat_dim, classes))
        elif arch == "mobilenet_v3_large":
            weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
            m = models.mobilenet_v3_large(weights=weights)
            feat_dim = m.classifier[0].in_features
            self.features = m.features
            self.pool = m.avgpool
            self.head = nn.Sequential(
                nn.Linear(feat_dim, 1280),
                nn.Hardswish(inplace=True),
                nn.Dropout(0.25),
                nn.Linear(1280, classes),
            )
            # Reuse pretrained projection layer when available
            if pretrained:
                self.head[0].load_state_dict(m.classifier[0].state_dict())
        elif arch == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            m = models.convnext_tiny(weights=weights)
            feat_dim = m.classifier[2].in_features
            self.features = m.features
            self.pool = m.avgpool
            self.norm = m.classifier[0]  # LayerNorm2d
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(feat_dim, classes))
        else:
            raise ValueError(f"Unsupported arch: {arch}")

    def forward(self, x):
        f = self.pool(self.features(x))
        if self.arch == "convnext_tiny":
            z = self.norm(f).flatten(1)
        else:
            z = f.flatten(1)
        return self.head(z), z


class PredictWrapper(nn.Module):
    """Single graph for eval and ONNX export. Input: float32 NCHW RGB 0..255."""

    def __init__(self, net: nn.Module, mean=(127.5, 127.5, 127.5), std=(64.0, 64.0, 64.0)):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, rgb):
        x = (rgb.float() - self.mean) / self.std
        logits, z = self.net(torch.cat((x, x.flip(3)), 0))
        a, b = logits.chunk(2)
        u, v = z.chunk(2)
        return (a + b) / 2, F.normalize(u + v, dim=1)


def augment_phone_camera(images_u8: torch.Tensor, mean, std, strong: bool = True):
    """Fast GPU augmentations simulating phone-camera tilt, lighting, compression, and occlusion."""
    x = images_u8.float()  # 0..255
    b, _, h, w = x.shape

    def rnd(*shape):
        return torch.rand(b, *shape, device=x.device)

    # Geometric: affine rotation + zoom + aspect jitter + shear + flip + shift
    angle = (rnd() - 0.5) * (0.48 if strong else 0.34)
    zoom_x = (0.78 + 0.34 * rnd()) if strong else (0.85 + 0.25 * rnd())
    zoom_y = zoom_x * (0.90 + 0.20 * rnd())
    shear = (rnd() - 0.5) * (0.14 if strong else 0.08)
    flip = torch.where(rnd() < 0.5, -1.0, 1.0)
    ca, sa = angle.cos(), angle.sin()
    a00 = flip * (ca * zoom_x)
    a01 = -sa * zoom_y + shear * flip
    a10 = flip * (sa * zoom_x)
    a11 = ca * zoom_y
    tx = (rnd() - 0.5) * (0.24 if strong else 0.16)
    ty = (rnd() - 0.5) * (0.24 if strong else 0.16)
    affine = torch.stack([a00, a01, tx, a10, a11, ty], 1).view(b, 2, 3)
    grid = F.affine_grid(affine, x.size(), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)

    # Color jitter: saturation, brightness, contrast, per-channel white-balance drift
    gray = x.mean(1, keepdim=True)
    sat = torch.where(rnd(1, 1, 1) < 0.08, torch.zeros_like(gray[:, :1]), 0.65 + 0.70 * rnd(1, 1, 1))
    x = torch.lerp(gray, x, sat)
    contrast = 0.72 + 0.56 * rnd(1, 1, 1)
    bright = (rnd(1, 1, 1) - 0.5) * 48.0
    wb = 0.90 + 0.20 * rnd(3, 1, 1)
    x = (x - 127.5) * contrast + 127.5 + bright
    x = x * wb

    # Mild blur / sensor noise / JPEG-like quantization perturbation (simulates phone camera)
    blur_mask = rnd(1, 1, 1) < 0.20
    if blur_mask.any():
        blurred = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        x = torch.where(blur_mask, blurred, x)
    noise_mask = rnd(1, 1, 1) < 0.25
    if noise_mask.any():
        sigma = 3.0 + 7.0 * rnd(1, 1, 1)
        x = torch.where(noise_mask, x + torch.randn_like(x) * sigma, x)

    # Random rectangular erasing (hand, hanger, folded sleeve)
    if strong:
        ax_y = torch.arange(h, device=x.device).float() / h
        ax_x = torch.arange(w, device=x.device).float() / w
        rh = 0.08 + 0.10 * rnd(1)
        rw = 0.08 + 0.10 * rnd(1)
        cy = rnd(1)
        cx = rnd(1)
        patch = ((ax_y[None, :] - cy).abs() < rh)[:, :, None] & ((ax_x[None, :] - cx).abs() < rw)[:, None, :]
        erase = patch & (rnd(1, 1) < 0.35)
        x = x.masked_fill(erase[:, None], 127.5)

    x = x.clamp_(0.0, 255.0)
    m = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


def class_weights_from_targets(y: torch.Tensor, n_classes: int, power: float) -> torch.Tensor:
    if power <= 0.0:
        return torch.ones(n_classes, device=y.device)
    counts = torch.bincount(y, minlength=n_classes).float().clamp(min=1.0)
    w = (counts.mean() / counts).pow(power)
    w = w.clamp(min=0.70, max=1.80)
    return w / w.mean()


def soft_ce_loss(logits: torch.Tensor, targets_a: torch.Tensor, targets_b: torch.Tensor, lam: float,
                 class_w: torch.Tensor, label_smoothing: float):
    la = F.cross_entropy(logits, targets_a, weight=class_w, label_smoothing=label_smoothing)
    lb = F.cross_entropy(logits, targets_b, weight=class_w, label_smoothing=label_smoothing)
    return lam * la + (1.0 - lam) * lb


@torch.no_grad()
def eval_torch_logits(net: nn.Module, x_u8: torch.Tensor, mean, std, batch_size: int = 64):
    wrapper = PredictWrapper(net.eval(), mean=mean, std=std).to(x_u8.device)
    outs = []
    for batch in x_u8.split(batch_size):
        outs.append(wrapper(batch.float())[0])
    return torch.cat(outs, dim=0)


def val_score(logits: torch.Tensor, vy: torch.Tensor, labels: list[str]):
    m = full_metrics(logits.float().cpu().numpy(), vy.cpu().numpy(), labels, temp=1.0)
    quality = 0.5 * (m["macro_f1"] + m["top1"])
    return quality, m


def train_and_export(
    name: str,
    net: nn.Module,
    size: int,
    mean,
    std,
    epochs: int,
    batch_size: int,
    lr: float,
    backbone_lr_mult: float,
    weight_decay: float,
    class_weight_power: float,
    label_smoothing: float,
    mixup_prob: float,
    ema_decay: float,
    strong_aug: bool,
    warmup_epochs: int,
    seed: int,
    zip_path: Path,
    out_stem: Path,
    device: torch.device,
    accept_thr: float = 0.70,
):
    set_seed(seed)
    t_start = time.time()
    labels, dataset = load_zip_tensors(zip_path, size, device)
    x_tr, y_tr = dataset["train"]
    x_va, y_va = dataset["validation"]

    net = net.to(device, memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"\n=== Training {name} | params={n_params:,} | size={size} | epochs={epochs} | lr={lr} ===", flush=True)

    avg = copy.deepcopy(net).eval().requires_grad_(False)
    cw = class_weights_from_targets(y_tr, len(labels), power=class_weight_power)

    if backbone_lr_mult != 1.0 and hasattr(net, "head"):
        head_ids = {id(p) for p in net.head.parameters()}
        backbone_params = [p for p in net.parameters() if id(p) not in head_ids]
        head_params = list(net.head.parameters())
        param_groups = [
            {"params": backbone_params, "lr": lr * backbone_lr_mult},
            {"params": head_params, "lr": lr},
        ]
    else:
        param_groups = [{"params": net.parameters(), "lr": lr}]

    opt = torch.optim.AdamW(param_groups, weight_decay=weight_decay, fused=(device.type == "cuda"))
    steps_per_epoch = math.ceil(len(x_tr) / batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, warmup_epochs * steps_per_epoch)

    def lr_lambda(step: int):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    best_quality = -1.0
    best_epoch = -1
    best_val_metrics = None
    best_state = None
    step_num = 0

    for epoch in range(1, epochs + 1):
        net.train()
        loss_sum = 0.0
        n_batches = 0
        for ids in torch.randperm(len(x_tr), device=device).split(batch_size):
            if len(ids) == 1:
                ids = ids.repeat(2)
            xb = augment_phone_camera(x_tr[ids], mean=mean, std=std, strong=strong_aug)
            yb = y_tr[ids]

            # Mixup on normalized images
            if mixup_prob > 0.0 and torch.rand(1, device=device).item() < mixup_prob:
                lam = float(np.random.beta(0.2, 0.2))
                perm = torch.randperm(len(xb), device=device)
                xb = lam * xb + (1.0 - lam) * xb[perm]
                yb2 = yb[perm]
            else:
                lam = 1.0
                yb2 = yb

            xb = xb.contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _ = net(xb)
                loss = soft_ce_loss(logits, yb, yb2, lam, cw, label_smoothing)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            step_num += 1
            loss_sum += float(loss.detach())
            n_batches += 1

            with torch.no_grad():
                rate = 0.15 if epoch <= warmup_epochs else (1.0 - ema_decay)
                torch._foreach_lerp_(list(avg.parameters()), [p.detach() for p in net.parameters()], rate)
                for a, b_buf in zip(avg.buffers(), net.buffers()):
                    if a.is_floating_point():
                        a.lerp_(b_buf, rate)

        # Evaluate raw model and EMA model on validation; track best strictly on val
        val_logits_ema = eval_torch_logits(avg, x_va, mean, std)
        q_ema, m_ema = val_score(val_logits_ema, y_va, labels)
        val_logits_raw = eval_torch_logits(net, x_va, mean, std)
        q_raw, m_raw = val_score(val_logits_raw, y_va, labels)
        if q_ema >= q_raw:
            q_cur, m_cur, src_model, src_tag = q_ema, m_ema, avg, "ema"
        else:
            q_cur, m_cur, src_model, src_tag = q_raw, m_raw, net, "raw"

        if q_cur > best_quality:
            best_quality = q_cur
            best_epoch = epoch
            best_val_metrics = m_cur
            best_state = {k: v.detach().cpu().clone() for k, v in src_model.state_dict().items()}
            best_tag = src_tag

        if epoch == 1 or epoch % max(1, epochs // 8) == 0 or epoch == epochs:
            print(
                f"  Ep {epoch:3d}/{epochs} loss={loss_sum/n_batches:.3f} | "
                f"val top1={m_cur['top1']:.2%} F1={m_cur['macro_f1']:.2%} q={q_cur:.4f} ({src_tag}) | "
                f"best={best_quality:.4f} @ {best_epoch}",
                flush=True,
            )

    train_secs = time.time() - t_start
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    pt_path = out_stem.with_suffix(".pt")
    onnx_path = out_stem.with_suffix(".onnx")
    torch.save({
        "name": name,
        "state": best_state,
        "labels": labels,
        "size": size,
        "mean": list(mean),
        "std": list(std),
        "epoch": best_epoch,
        "source": best_tag,
        "validation_at_select": best_val_metrics,
        "seed": seed,
        "params": n_params,
        "train_seconds": round(train_secs, 1),
    }, pt_path)

    # Export to ONNX on CPU and verify numerical equivalence
    net_cpu = net.cpu().to(memory_format=torch.contiguous_format)
    net_cpu.load_state_dict(best_state)
    graph = PredictWrapper(net_cpu, mean=mean, std=std).eval()
    sample = x_va[:1].cpu().float()
    torch.onnx.export(
        graph,
        sample,
        str(onnx_path),
        input_names=["rgb"],
        output_names=["logits", "embedding"],
        opset_version=17,
        dynamo=False,
    )
    session = make_session(onnx_path, threads=4)
    for batch in x_va[:4].cpu().float().split(1):
        with torch.no_grad():
            ref = graph(batch)
        outs = session.run(None, {"rgb": batch.numpy()})
        for expect, actual in zip(ref, outs):
            np.testing.assert_allclose(expect.numpy(), actual, atol=2e-3, rtol=2e-3)

    # Evaluate exported ONNX on validation & ONCE on held-out test (exact same harness as calibrate.py)
    vx_np = x_va.cpu().numpy()
    vy_np = y_va.cpu().numpy()
    tx_np = dataset["test"][0].cpu().numpy()
    ty_np = dataset["test"][1].cpu().numpy()

    latency = measure_latency_ms(session, size)
    size_mb = round(onnx_path.stat().st_size / 1_000_000, 3)

    val_logits = run_ort_logits(session, vx_np)
    test_logits = run_ort_logits(session, tx_np)
    temp = fit_temperature(val_logits, vy_np)

    val_raw = full_metrics(val_logits, vy_np, labels, temp=1.0)
    val_cal = full_metrics(val_logits, vy_np, labels, temp=temp)
    test_raw = full_metrics(test_logits, ty_np, labels, temp=1.0)
    test_cal = full_metrics(test_logits, ty_np, labels, temp=temp)

    probes = make_ood_probes(vx_np, size=size)
    ood_raw = evaluate_ood(session, probes, temp=1.0, id_val_probs=softmax(val_logits, 1.0), labels=labels, accept_thr=accept_thr)
    ood_cal = evaluate_ood(session, probes, temp=temp, id_val_probs=softmax(val_logits, temp), labels=labels, accept_thr=accept_thr)

    report = {
        "name": name,
        "onnx_path": str(onnx_path),
        "pt_path": str(pt_path),
        "size": size,
        "params": n_params,
        "onnx_size_mb": size_mb,
        "train_seconds": round(train_secs, 1),
        "best_epoch": best_epoch,
        "best_source": best_tag,
        "cpu_latency_ms": latency,
        "fitted_temperature_on_val": round(temp, 5),
        "validation": {"raw": val_raw, "calibrated": val_cal},
        "test": {"raw": test_raw, "calibrated": test_cal},
        "rejection": {
            "validation_calibrated": rejection_analysis(val_logits, vy_np, temp=temp),
            "test_calibrated": rejection_analysis(test_logits, ty_np, temp=temp),
        },
        "ood_probes": {"raw": ood_raw, "calibrated": ood_cal},
    }
    out_stem.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Save logits cache inside runs/ for validation-only ensemble evaluation
    np.savez(out_stem.with_suffix(".logits.npz"), val_logits=val_logits, val_y=vy_np, test_logits=test_logits, test_y=ty_np)

    print(
        f"  DONE {name} ({train_secs:.1f}s, {size_mb:.2f} MB, CPU={latency['mean_ms']:.2f} ms, T={temp:.3f})\n"
        f"    Val : top1={val_cal['top1']:.2%} F1={val_cal['macro_f1']:.2%} NLL={val_cal['nll']:.4f} ECE={val_cal['ece_15bin']:.4f}\n"
        f"    Test: top1={test_cal['top1']:.2%} top3={test_cal['top3']:.2%} F1={test_cal['macro_f1']:.2%} "
        f"NLL={test_cal['nll']:.4f} ECE_raw={test_raw['ece_15bin']:.4f} ECE_cal={test_cal['ece_15bin']:.4f}",
        flush=True,
    )
    print("    Test weak-class recall:",
          ", ".join(f"{c}={test_cal['per_class'][c]['correct']}/{test_cal['per_class'][c]['support']} ({test_cal['per_class'][c]['recall']:.1%})"
                    for c in ("hat", "shirt", "outwear", "longsleeve", "t-shirt")),
          flush=True)
    return report


def eval_ensemble(name: str, items: list[tuple[str, Path]], labels: list[str], mode: str = "calibrated_logits"):
    val_ls, test_ls, val_ps, test_ps = [], [], [], []
    val_y = test_y = None
    for _, npz_path in items:
        d = np.load(npz_path)
        vl, vy, tl, ty = d["val_logits"], d["val_y"], d["test_logits"], d["test_y"]
        t = fit_temperature(vl, vy)
        val_ls.append(vl / t if mode == "calibrated_logits" else vl)
        test_ls.append(tl / t if mode == "calibrated_logits" else tl)
        val_ps.append(softmax(vl, t))
        test_ps.append(softmax(tl, t))
        val_y, test_y = vy, ty

    if mode == "probs":
        vp = np.mean(val_ps, axis=0)
        tp = np.mean(test_ps, axis=0)
        vl_ens = np.log(np.clip(vp, 1e-12, 1.0))
        tl_ens = np.log(np.clip(tp, 1e-12, 1.0))
    else:
        vl_ens = np.mean(val_ls, axis=0)
        tl_ens = np.mean(test_ls, axis=0)

    t_ens = fit_temperature(vl_ens, val_y)
    vr = full_metrics(vl_ens, val_y, labels, temp=1.0)
    vc = full_metrics(vl_ens, val_y, labels, temp=t_ens)
    tr = full_metrics(tl_ens, test_y, labels, temp=1.0)
    tc = full_metrics(tl_ens, test_y, labels, temp=t_ens)
    return {
        "name": name,
        "members": [m for m, _ in items],
        "mode": mode,
        "fitted_temperature_on_val": round(t_ens, 5),
        "validation": {"raw": vr, "calibrated": vc},
        "test": {"raw": tr, "calibrated": tc},
        "rejection": {"test_calibrated": rejection_analysis(tl_ens, test_y, temp=t_ens)},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--only", nargs="*", default=None,
                   help="Optional subset: scratch_v2 efficientnet_b0 convnext_tiny")
    p.add_argument("--seed", type=int, default=84)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)
    args.runs.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True

    imnet_mean = (0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0)
    imnet_std = (0.229 * 255.0, 0.224 * 255.0, 0.225 * 255.0)
    scratch_mean = (127.5, 127.5, 127.5)
    scratch_std = (64.0, 64.0, 64.0)

    selected = set(args.only) if args.only else {"scratch_v2", "efficientnet_b0", "convnext_tiny"}
    results = {}

    if "scratch_v2" in selected:
        results["scratch_v2"] = train_and_export(
            name="challenger_scratch_v2",
            net=WardrobeNetV2(10),
            size=192,
            mean=scratch_mean,
            std=scratch_std,
            epochs=80,
            batch_size=96,
            lr=2.5e-3,
            backbone_lr_mult=1.0,
            weight_decay=0.03,
            class_weight_power=0.35,
            label_smoothing=0.04,
            mixup_prob=0.35,
            ema_decay=0.985,
            strong_aug=True,
            warmup_epochs=5,
            seed=args.seed,
            zip_path=args.zip,
            out_stem=args.runs / "challenger_scratch_v2",
            device=device,
        )

    if "efficientnet_b0" in selected:
        results["efficientnet_b0"] = train_and_export(
            name="challenger_pretrained",
            net=TorchvisionBackbone("efficientnet_b0", 10, pretrained=True),
            size=224,
            mean=imnet_mean,
            std=imnet_std,
            epochs=25,
            batch_size=64,
            lr=2.0e-3,
            backbone_lr_mult=0.20,  # 4e-4 backbone, 2e-3 head
            weight_decay=0.02,
            class_weight_power=0.25,
            label_smoothing=0.04,
            mixup_prob=0.30,
            ema_decay=0.97,
            strong_aug=True,
            warmup_epochs=2,
            seed=args.seed,
            zip_path=args.zip,
            out_stem=args.runs / "challenger_pretrained",
            device=device,
        )

    if "convnext_tiny" in selected:
        results["convnext_tiny"] = train_and_export(
            name="challenger_convnext_tiny",
            net=TorchvisionBackbone("convnext_tiny", 10, pretrained=True),
            size=224,
            mean=imnet_mean,
            std=imnet_std,
            epochs=20,
            batch_size=48,
            lr=1.0e-3,
            backbone_lr_mult=0.10,  # 1e-4 backbone, 1e-3 head
            weight_decay=0.05,
            class_weight_power=0.25,
            label_smoothing=0.04,
            mixup_prob=0.30,
            ema_decay=0.97,
            strong_aug=True,
            warmup_epochs=2,
            seed=args.seed,
            zip_path=args.zip,
            out_stem=args.runs / "challenger_convnext_tiny",
            device=device,
        )

    # Also evaluate validation-selected 2-model ensembles if logits exist
    cal_labels = json.loads((ROOT / "wardrobe.json").read_text(encoding="utf-8"))["labels"]
    candidates = [
        ("scratch_v2", args.runs / "challenger_scratch_v2.logits.npz"),
        ("efficientnet_b0", args.runs / "challenger_pretrained.logits.npz"),
        ("convnext_tiny", args.runs / "challenger_convnext_tiny.logits.npz"),
    ]
    avail = [(n, p) for n, p in candidates if p.exists()]
    ensembles = []
    if len(avail) >= 2:
        by_name = dict(avail)
        pairs = []
        if "efficientnet_b0" in by_name and "convnext_tiny" in by_name:
            pairs.append(("ens_effnet_convnext_raw_logits", [("efficientnet_b0", by_name["efficientnet_b0"]), ("convnext_tiny", by_name["convnext_tiny"])], "raw_logits"))
            pairs.append(("ens_effnet_convnext_cal_logits", [("efficientnet_b0", by_name["efficientnet_b0"]), ("convnext_tiny", by_name["convnext_tiny"])], "calibrated_logits"))
        if "scratch_v2" in by_name and "efficientnet_b0" in by_name:
            pairs.append(("ens_scratch_effnet_cal_logits", [("scratch_v2", by_name["scratch_v2"]), ("efficientnet_b0", by_name["efficientnet_b0"])], "calibrated_logits"))
        if len(avail) == 3:
            pairs.append(("ens_all3_cal_logits", avail, "calibrated_logits"))
        for ename, items, mode in pairs:
            er = eval_ensemble(ename, items, cal_labels, mode=mode)
            ensembles.append(er)
            print(
                f"\n  ENSEMBLE {ename}: "
                f"val top1={er['validation']['calibrated']['top1']:.2%} F1={er['validation']['calibrated']['macro_f1']:.2%} | "
                f"test top1={er['test']['calibrated']['top1']:.2%} top3={er['test']['calibrated']['top3']:.2%} "
                f"F1={er['test']['calibrated']['macro_f1']:.2%} ECE_cal={er['test']['calibrated']['ece_15bin']:.4f}",
                flush=True,
            )

    summary = {"models": results, "ensembles": ensembles}
    (args.runs / "train_v2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved summary: {args.runs / 'train_v2_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
