"""Calibration, per-class diagnostics, and OOD/uncertainty rejection analysis for Wardrobe Watcher.

Fits temperature scaling on VALIDATION logits only and evaluates on held-out TEST logits
plus synthetic non-clothing OOD probes. Never modifies shipped model files.
"""
import argparse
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

DEFAULT_ZIP = Path(os.environ.get("TEMP", ".")) / "wardrobe-watcher-cc0-a2c0c0.zip"
ROOT = Path(__file__).resolve().parent


def load_zip_numpy(path: Path, size: int):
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
    out = {}
    for k, rows in splits.items():
        x = np.stack([rgb for _, rgb in rows]).transpose(0, 3, 1, 2)  # NCHW uint8
        y = np.array([labels.index(label) for label, _ in rows], dtype=np.int64)
        out[k] = (x, y)
    return labels, out


def softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float64) / float(temp)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll_from_probs(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.log(p).mean())


def brier_from_probs(probs: np.ndarray, y: np.ndarray) -> float:
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y)), y] = 1.0
    return float(((probs - one_hot) ** 2).sum(axis=1).mean())


def ece_from_probs(probs: np.ndarray, y: np.ndarray, n_bins: int = 15):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins = []
    n = len(y)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins.append({"lo": round(float(lo), 4), "hi": round(float(hi), 4), "count": 0, "conf": None, "acc": None})
            continue
        avg_conf = float(conf[mask].mean())
        avg_acc = float(correct[mask].mean())
        gap = abs(avg_acc - avg_conf)
        ece += (cnt / n) * gap
        mce = max(mce, gap)
        bins.append({
            "lo": round(float(lo), 4),
            "hi": round(float(hi), 4),
            "count": cnt,
            "conf": round(avg_conf, 4),
            "acc": round(avg_acc, 4),
            "gap": round(gap, 4),
        })
    return float(ece), float(mce), bins


def auroc_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Compute ROC-AUC where y_true in {0, 1} and higher score means class 1 (no sklearn needed)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    # Average ranks for ties
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = ranks[y_true == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on VALIDATION logits only by minimizing NLL."""
    def loss(log_t: float) -> float:
        return nll_from_probs(softmax(val_logits, math.exp(log_t)), val_y)

    # Coarse log-space grid search over T in [0.1, 10.0]
    grid = np.linspace(math.log(0.1), math.log(10.0), 181)
    losses = [loss(g) for g in grid]
    idx = int(np.argmin(losses))
    lo = grid[max(0, idx - 2)]
    hi = grid[min(len(grid) - 1, idx + 2)]
    # Golden-section refinement
    phi = (math.sqrt(5) - 1) / 2
    for _ in range(60):
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        if loss(c) < loss(d):
            hi = d
        else:
            lo = c
    return float(math.exp(0.5 * (lo + hi)))


def full_metrics(logits: np.ndarray, y: np.ndarray, labels: list[str], temp: float = 1.0):
    probs = softmax(logits, temp=temp)
    pred = probs.argmax(axis=1)
    ranked = np.argsort(-logits, axis=1)
    n_cls = len(labels)
    cm = np.bincount(y * n_cls + pred, minlength=n_cls * n_cls).reshape(n_cls, n_cls)
    tp = cm.diagonal().astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_cnt = cm.sum(axis=0).astype(np.float64)
    precision = np.divide(tp, pred_cnt, out=np.zeros_like(tp), where=pred_cnt > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    ece, mce, bins = ece_from_probs(probs, y, n_bins=15)
    top1 = float((pred == y).mean())
    top3 = float((ranked[:, :3] == y[:, None]).any(axis=1).mean())
    per_class = {}
    for i, label in enumerate(labels):
        per_class[label] = {
            "support": int(support[i]),
            "correct": int(tp[i]),
            "precision": round(float(precision[i]), 4),
            "recall": round(float(recall[i]), 4),
            "f1": round(float(f1[i]), 4),
        }
    return {
        "n": int(len(y)),
        "temperature": round(float(temp), 5),
        "top1": round(top1, 5),
        "top3": round(top3, 5),
        "macro_f1": round(float(f1.mean()), 5),
        "nll": round(nll_from_probs(probs, y), 5),
        "brier": round(brier_from_probs(probs, y), 5),
        "ece_15bin": round(ece, 5),
        "mce_15bin": round(mce, 5),
        "per_class": per_class,
        "reliability_bins": bins,
        "confusion_true_by_predicted": cm.tolist(),
    }


def uncertainty_scores(probs: np.ndarray):
    max_prob = probs.max(axis=1)
    sorted_p = np.sort(probs, axis=1)
    margin = sorted_p[:, -1] - sorted_p[:, -2]
    norm_entropy = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1) / math.log(probs.shape[1])
    return max_prob, margin, norm_entropy


def rejection_analysis(logits: np.ndarray, y: np.ndarray, temp: float = 1.0):
    probs = softmax(logits, temp=temp)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(np.int64)
    max_prob, margin, norm_entropy = uncertainty_scores(probs)
    out = {
        "misclassified_auroc": {
            "max_prob": round(auroc_binary(correct, max_prob), 4),
            "margin": round(auroc_binary(correct, margin), 4),
            "neg_norm_entropy": round(auroc_binary(correct, -norm_entropy), 4),
        },
        "max_prob_curve": [],
        "margin_curve": [],
        "entropy_curve": [],
    }
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95):
        keep = max_prob >= thr
        cov = float(keep.mean())
        acc = float(correct[keep].mean()) if keep.any() else None
        out["max_prob_curve"].append({
            "threshold": thr,
            "coverage": round(cov, 4),
            "accepted": int(keep.sum()),
            "selective_accuracy": round(acc, 4) if acc is not None else None,
        })
    for thr in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        keep = margin >= thr
        cov = float(keep.mean())
        acc = float(correct[keep].mean()) if keep.any() else None
        out["margin_curve"].append({
            "threshold": thr,
            "coverage": round(cov, 4),
            "accepted": int(keep.sum()),
            "selective_accuracy": round(acc, 4) if acc is not None else None,
        })
    for thr in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        keep = norm_entropy <= thr
        cov = float(keep.mean())
        acc = float(correct[keep].mean()) if keep.any() else None
        out["entropy_curve"].append({
            "threshold": thr,
            "coverage": round(cov, 4),
            "accepted": int(keep.sum()),
            "selective_accuracy": round(acc, 4) if acc is not None else None,
        })
    return out


def make_ood_probes(val_x_nchw: np.ndarray, size: int, seed: int = 1234):
    """Create deterministic synthetic non-clothing OOD probe groups (NCHW float32 0..255)."""
    rng = np.random.default_rng(seed)
    probes = {}

    # 1. Gaussian noise
    g = np.clip(rng.normal(128.0, 60.0, size=(32, 3, size, size)), 0, 255).astype(np.float32)
    probes["gaussian_noise"] = g

    # 2. Uniform RGB noise
    probes["uniform_noise"] = rng.uniform(0, 255, size=(32, 3, size, size)).astype(np.float32)

    # 3. Solid flat colors (common walls/floors/studio backdrops)
    colors = [
        (255, 255, 255), (240, 240, 240), (200, 200, 200), (128, 128, 128),
        (40, 40, 40), (0, 0, 0), (220, 205, 185), (180, 140, 100),
        (210, 60, 60), (60, 180, 75), (60, 100, 210), (240, 220, 80),
        (160, 80, 180), (90, 190, 200), (235, 190, 195), (100, 90, 75),
    ]
    solids = np.zeros((len(colors), 3, size, size), dtype=np.float32)
    for i, c in enumerate(colors):
        solids[i, 0] = c[0]
        solids[i, 1] = c[1]
        solids[i, 2] = c[2]
    probes["solid_colors"] = solids

    # 4. Smooth gradients (linear & radial)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / max(size - 1, 1)
    grads = []
    for _ in range(24):
        c1 = rng.uniform(0, 255, size=(3, 1, 1))
        c2 = rng.uniform(0, 255, size=(3, 1, 1))
        ang = rng.uniform(0, math.pi)
        t = np.clip(0.5 + (xx - 0.5) * math.cos(ang) + (yy - 0.5) * math.sin(ang), 0, 1)
        grads.append((c1 * (1 - t) + c2 * t).astype(np.float32))
    probes["smooth_gradients"] = np.stack(grads)

    # 5. Checkerboard / stripes (non-garment textures)
    tex = []
    for i in range(16):
        cell = int(rng.choice([4, 8, 16, 32]))
        c1 = rng.uniform(0, 255, size=(3, 1, 1))
        c2 = rng.uniform(0, 255, size=(3, 1, 1))
        if i % 2 == 0:
            pat = (((np.arange(size)[:, None] // cell) + (np.arange(size)[None, :] // cell)) % 2).astype(np.float32)
        else:
            pat = ((np.arange(size)[None, :] // cell) % 2).astype(np.float32)
            pat = np.broadcast_to(pat, (size, size)).copy()
        tex.append((c1 * pat + c2 * (1 - pat)).astype(np.float32))
    probes["geometric_patterns"] = np.stack(tex)

    # 6. Cropped corner background patches from real val images (blurred slightly to simulate empty wall/bed/table)
    patch = max(24, int(size * 0.28))
    bgs = []
    picks = rng.choice(len(val_x_nchw), size=min(32, len(val_x_nchw)), replace=False)
    for k, idx in enumerate(picks):
        hwc = val_x_nchw[idx].transpose(1, 2, 0)
        corner = k % 4
        r0 = 0 if corner < 2 else size - patch
        c0 = 0 if corner % 2 == 0 else size - patch
        crop = Image.fromarray(hwc[r0:r0 + patch, c0:c0 + patch]).resize((size, size), Image.Resampling.BILINEAR)
        crop = crop.filter(ImageFilter.GaussianBlur(radius=1.5))
        bgs.append(np.asarray(crop, dtype=np.float32).transpose(2, 0, 1))
    probes["cropped_bg_patches"] = np.stack(bgs)

    return probes


def make_session(onnx_path: Path, threads: int = 4) -> ort.InferenceSession:
    ort.disable_telemetry_events()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def run_ort_logits(session: ort.InferenceSession, x_nchw: np.ndarray, input_name: str = "rgb", output_name: str = "logits"):
    outs = []
    for i in range(len(x_nchw)):
        batch = x_nchw[i:i + 1].astype(np.float32)
        outs.append(session.run([output_name], {input_name: batch})[0])
    return np.concatenate(outs, axis=0)


def measure_latency_ms(session: ort.InferenceSession, size: int, n_warmup: int = 10, n_iters: int = 60):
    sample = np.full((1, 3, size, size), 128.0, dtype=np.float32)
    input_name = session.get_inputs()[0].name
    for _ in range(n_warmup):
        session.run(None, {input_name: sample})
    times = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        session.run(None, {input_name: sample})
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": round(float(np.mean(times)), 3),
        "median_ms": round(float(np.median(times)), 3),
        "p95_ms": round(float(np.percentile(times, 95)), 3),
        "iters": n_iters,
    }


def evaluate_ood(session: ort.InferenceSession, probes: dict, temp: float, id_val_probs: np.ndarray, labels: list[str], accept_thr: float = 0.70):
    id_max_p, _, id_ent = uncertainty_scores(id_val_probs)
    out = {}
    all_max_p = []
    all_ent = []
    for name, arr in probes.items():
        logits = run_ort_logits(session, arr)
        probs = softmax(logits, temp=temp)
        max_p, _, ent = uncertainty_scores(probs)
        pred = probs.argmax(axis=1)
        top_label_idx, top_label_cnt = np.unique(pred, return_counts=True)
        dom = labels[int(top_label_idx[int(np.argmax(top_label_cnt))])]
        all_max_p.append(max_p)
        all_ent.append(ent)
        out[name] = {
            "n": int(len(arr)),
            "mean_max_prob": round(float(max_p.mean()), 4),
            "median_max_prob": round(float(np.median(max_p)), 4),
            "p90_max_prob": round(float(np.percentile(max_p, 90)), 4),
            "max_max_prob": round(float(max_p.max()), 4),
            "mean_norm_entropy": round(float(ent.mean()), 4),
            f"false_accept_at_{accept_thr:.2f}": round(float((max_p >= accept_thr).mean()), 4),
            "dominant_predicted_class": dom,
        }
    ood_max_p = np.concatenate(all_max_p)
    ood_ent = np.concatenate(all_ent)
    y_id = np.concatenate([np.ones(len(id_max_p), dtype=np.int64), np.zeros(len(ood_max_p), dtype=np.int64)])
    return {
        "accept_threshold": accept_thr,
        "id_vs_ood_auroc": {
            "max_prob": round(auroc_binary(y_id, np.concatenate([id_max_p, ood_max_p])), 4),
            "neg_norm_entropy": round(auroc_binary(y_id, np.concatenate([-id_ent, -ood_ent])), 4),
        },
        "overall_ood_mean_max_prob": round(float(ood_max_p.mean()), 4),
        f"overall_ood_false_accept_at_{accept_thr:.2f}": round(float((ood_max_p >= accept_thr).mean()), 4),
        "probes": out,
    }


def evaluate_model(onnx_path: Path, size: int, zip_path: Path, threads: int = 4, accept_thr: float = 0.70):
    labels, splits = load_zip_numpy(zip_path, size)
    vx, vy = splits["validation"]
    tx, ty = splits["test"]
    session = make_session(onnx_path, threads=threads)
    latency = measure_latency_ms(session, size)
    size_mb = round(onnx_path.stat().st_size / 1_000_000, 3)

    val_logits = run_ort_logits(session, vx)
    test_logits = run_ort_logits(session, tx)

    temp = fit_temperature(val_logits, vy)

    val_raw = full_metrics(val_logits, vy, labels, temp=1.0)
    val_cal = full_metrics(val_logits, vy, labels, temp=temp)
    test_raw = full_metrics(test_logits, ty, labels, temp=1.0)
    test_cal = full_metrics(test_logits, ty, labels, temp=temp)

    rej_val_raw = rejection_analysis(val_logits, vy, temp=1.0)
    rej_val_cal = rejection_analysis(val_logits, vy, temp=temp)
    rej_test_raw = rejection_analysis(test_logits, ty, temp=1.0)
    rej_test_cal = rejection_analysis(test_logits, ty, temp=temp)

    probes = make_ood_probes(vx, size=size)
    ood_raw = evaluate_ood(session, probes, temp=1.0, id_val_probs=softmax(val_logits, 1.0), labels=labels, accept_thr=accept_thr)
    ood_cal = evaluate_ood(session, probes, temp=temp, id_val_probs=softmax(val_logits, temp), labels=labels, accept_thr=accept_thr)

    return {
        "model": str(onnx_path),
        "size": size,
        "onnx_size_mb": size_mb,
        "cpu_latency_ms": latency,
        "labels": labels,
        "fitted_temperature_on_val": round(temp, 5),
        "validation": {"raw": val_raw, "calibrated": val_cal},
        "test": {"raw": test_raw, "calibrated": test_cal},
        "rejection": {
            "validation_raw": rej_val_raw,
            "validation_calibrated": rej_val_cal,
            "test_raw": rej_test_raw,
            "test_calibrated": rej_test_cal,
        },
        "ood_probes": {"raw": ood_raw, "calibrated": ood_cal},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=ROOT / "wardrobe.onnx")
    p.add_argument("--size", type=int, default=160)
    p.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "calibration.json")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--accept-threshold", type=float, default=0.70)
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = evaluate_model(args.model, args.size, args.zip, threads=args.threads, accept_thr=args.accept_threshold)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    vr, vc = report["validation"]["raw"], report["validation"]["calibrated"]
    tr, tc = report["test"]["raw"], report["test"]["calibrated"]
    print(f"Model: {args.model.name} ({report['onnx_size_mb']:.2f} MB, size={args.size}, CPU mean={report['cpu_latency_ms']['mean_ms']:.2f} ms)")
    print(f"Fitted T (val only): {report['fitted_temperature_on_val']:.4f}")
    print(f"Val  RAW: top1={vr['top1']:.2%} top3={vr['top3']:.2%} F1={vr['macro_f1']:.2%} NLL={vr['nll']:.4f} Brier={vr['brier']:.4f} ECE={vr['ece_15bin']:.4f}")
    print(f"Val  CAL: top1={vc['top1']:.2%} top3={vc['top3']:.2%} F1={vc['macro_f1']:.2%} NLL={vc['nll']:.4f} Brier={vc['brier']:.4f} ECE={vc['ece_15bin']:.4f}")
    print(f"Test RAW: top1={tr['top1']:.2%} top3={tr['top3']:.2%} F1={tr['macro_f1']:.2%} NLL={tr['nll']:.4f} Brier={tr['brier']:.4f} ECE={tr['ece_15bin']:.4f}")
    print(f"Test CAL: top1={tc['top1']:.2%} top3={tc['top3']:.2%} F1={tc['macro_f1']:.2%} NLL={tc['nll']:.4f} Brier={tc['brier']:.4f} ECE={tc['ece_15bin']:.4f}")
    print("Test per-class recall (F1):")
    for lbl, st in tc["per_class"].items():
        print(f"  {lbl:10s}: {st['correct']:2d}/{st['support']:2d} = {st['recall']:6.2%}  (P={st['precision']:.2%}, F1={st['f1']:.2%})")
    print(f"Misclassified AUROC (test, cal): {report['rejection']['test_calibrated']['misclassified_auroc']}")
    oraw, ocal = report["ood_probes"]["raw"], report["ood_probes"]["calibrated"]
    thr_key = f"overall_ood_false_accept_at_{args.accept_threshold:.2f}"
    print(f"OOD ID-vs-OOD AUROC (raw -> cal): {oraw['id_vs_ood_auroc']['max_prob']:.4f} -> {ocal['id_vs_ood_auroc']['max_prob']:.4f}")
    print(f"OOD false-accept@{args.accept_threshold:.2f} (raw -> cal): {oraw[thr_key]:.2%} -> {ocal[thr_key]:.2%}")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
