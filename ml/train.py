"""Train, compare, evaluate and export the panel fault classifier.

    python -m ml.train

Uses the photos in dataset/, or downloads the public dataset there if it is empty.

Writes models/helioscan.pt2, models/model_card.json and reports/metrics.json, which the
app picks up. The winner is chosen on validation data; the test set is used only to report.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch import nn
from torch.utils.data import DataLoader, Dataset

from . import metrics as M
from .data import CLASSES, audit, load_rgb, scan, split
from .get_data import locate
from .models import build

ROOT = Path(__file__).resolve().parents[1]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
K = len(CLASSES)
CLEAN = CLASSES.index("Clean")


def to_tensor(im: Image.Image, size: int) -> torch.Tensor:
    """Must stay identical to helioscan/inference.py."""
    a = np.asarray(im.resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    a = (a - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


def augment(im: Image.Image) -> Image.Image:
    r = lambda lo, hi: float(torch.empty(1).uniform_(lo, hi))
    w, h = im.size
    scale = math.sqrt(r(0.55, 1.0))
    cw, ch = max(1, int(w * scale)), max(1, int(h * scale))
    x, y = int(r(0, w - cw + 1)), int(r(0, h - ch + 1))
    im = im.crop((x, y, min(w, x + cw), min(h, y + ch)))
    if r(0, 1) < 0.5:
        im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if r(0, 1) < 0.5:
        im = im.rotate(r(-12, 12), Image.Resampling.BILINEAR)
    # Hue is left alone: brown burn marks and white snow are diagnostic.
    im = ImageEnhance.Brightness(im).enhance(r(0.7, 1.3))
    return ImageEnhance.Contrast(im).enhance(r(0.7, 1.3))


class Panels(Dataset):
    def __init__(self, samples, size: int, train: bool = False, corrupt=None):
        self.samples, self.size, self.train, self.corrupt = samples, size, train, corrupt

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        im = load_rgb(s.path)
        if self.corrupt:
            im = self.corrupt(im)
        if self.train:  # evaluation keeps full resolution, exactly as the app sees it
            im.thumbnail((640, 640))
            im = augment(im)
        return to_tensor(im, self.size), s.label


def low_quality(im: Image.Image) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=12)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


CORRUPTIONS = {
    "Blurred": lambda im: im.filter(ImageFilter.GaussianBlur(max(im.size) / 200)),
    "Dark": lambda im: ImageEnhance.Brightness(im).enhance(0.45),
    "Overexposed": lambda im: ImageEnhance.Brightness(im).enhance(1.7),
    "Low contrast": lambda im: ImageEnhance.Contrast(im).enhance(0.45),
    "Heavy JPEG": low_quality,
}


@torch.inference_mode()
def predict(model, samples, size, device, corrupt=None) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, labels = [], []
    for x, y in DataLoader(Panels(samples, size, corrupt=corrupt), batch_size=32):
        logits.append(model(x.to(device))[0].float().cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(logits), np.concatenate(labels)


def fit(name, parts, device, epochs, batch, workers, size=None, backbone_lr=3e-4):
    model, default_size = build(name, K)
    size = size or default_size
    model.to(device)
    scratch = name == "scratch"
    lr = 2e-3 if scratch else 1e-3
    backbone = [p for n, p in model.named_parameters() if n.startswith("backbone")]
    head = [p for n, p in model.named_parameters() if not n.startswith("backbone")]
    opt = torch.optim.AdamW(
        [{"params": backbone, "lr": lr if scratch else backbone_lr}, {"params": head, "lr": lr}], weight_decay=0.05)

    loader = DataLoader(Panels(parts["train"], size, train=True), batch_size=batch, shuffle=True,
                        drop_last=len(parts["train"]) > batch, num_workers=workers,
                        persistent_workers=workers > 0)
    steps = max(1, epochs * len(loader))
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))

    counts = np.bincount([s.label for s in parts["train"]], minlength=K)
    weights = np.sqrt(counts.sum() / (K * np.maximum(counts, 1)))  # soften class imbalance
    loss_fn = nn.CrossEntropyLoss(torch.tensor(weights, dtype=torch.float32, device=device), label_smoothing=0.05)

    best, best_state = -1.0, None
    for epoch in range(epochs):
        model.train()
        total, began = 0.0, time.perf_counter()
        for x, y in loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x.to(device))[0], y.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss.detach())
        z, y = predict(model, parts["val"], size, device)
        f1 = M.macro_f1(y, z.argmax(1), K)
        print(f"{name:9} epoch {epoch + 1:>2}/{epochs}  loss {total / len(loader):.3f}  "
              f"val macro-F1 {f1:.3f}  {time.perf_counter() - began:.0f}s", flush=True)
        if f1 > best:
            best, best_state = f1, copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
    model.load_state_dict(best_state)
    return model, size, best


def report(name, model, size, parts, device) -> tuple[dict, list[dict], float]:
    zv, yv = predict(model, parts["val"], size, device)
    temperature = M.fit_temperature(zv, yv)
    threshold = M.pick_threshold(M.softmax(zv, temperature), yv)

    z, y = predict(model, parts["test"], size, device)
    probs, pred = M.softmax(z, temperature), z.argmax(1)
    cm = M.confusion(y, pred, K)
    precision, recall, f1 = M.per_class(cm)
    accepted = probs.max(1) >= threshold
    fault, flagged = y != CLEAN, pred != CLEAN
    caught = (fault & flagged).sum()
    final = {
        "name": name,
        "accuracy": M.accuracy(y, pred),
        "accuracy_ci95": M.bootstrap_ci(y, pred, M.accuracy),
        "macro_f1": M.macro_f1(y, pred, K),
        "macro_f1_ci95": M.bootstrap_ci(y, pred, lambda a, b: M.macro_f1(a, b, K)),
        "ece_before": M.ece(M.softmax(z), y),
        "ece_after": M.ece(probs, y),
        "fault_recall": float(caught / max(fault.sum(), 1)),
        "fault_precision": float(caught / max(flagged.sum(), 1)),
        "coverage": float(accepted.mean()),
        "selective_accuracy": float((y == pred)[accepted].mean()) if accepted.any() else None,
        "threshold": threshold,
        "per_class": {c: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                          "support": int(cm[i].sum())} for i, c in enumerate(CLASSES)},
        "confusion": cm.tolist(),
    }
    robustness = []
    for condition, fn in CORRUPTIONS.items():
        zc, yc = predict(model, parts["test"], size, device, fn)
        robustness.append({"condition": condition, "accuracy": M.accuracy(yc, zc.argmax(1)),
                           "macro_f1": M.macro_f1(yc, zc.argmax(1), K)})
    return final, robustness, temperature


def export(model, size, path: Path) -> dict:
    model = model.cpu().eval()
    example = torch.randn(1, 3, size, size)
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        expected = model(example)[0]
    torch.export.save(torch.export.export(model, (example,)), str(path))

    served = torch.export.load(str(path)).module()
    times = []
    with torch.inference_mode():
        if not torch.allclose(expected, served(example)[0], atol=1e-3):
            raise RuntimeError("Exported model does not match the trained model.")
        for i in range(60):
            t = time.perf_counter()
            served(example)
            if i >= 10:
                times.append((time.perf_counter() - t) * 1000)
    p50, p95 = np.percentile(times, [50, 95])
    return {"p50_ms": round(float(p50), 1), "p95_ms": round(float(p95), 1), "device": "CPU",
            "model_size_mb": round(path.stat().st_size / 1e6, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="folder containing the six class folders (default: dataset/)")
    ap.add_argument("--models", nargs="+", choices=["scratch", "resnet18", "convnext"],
                    help="default: resnet18, which is small and fast")
    ap.add_argument("--epochs", type=int, default=25, help="for pretrained models; scratch gets 3x")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--size", type=int, help="input size in pixels (default: set per model)")
    ap.add_argument("--backbone-lr", type=float, default=3e-4, help="learning rate for the pretrained layers")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=ROOT, help="where models/ and reports/ are written")
    args = ap.parse_args()
    if args.data is None:
        args.data = locate(ROOT / "dataset")
    elif not args.data.is_dir():
        ap.error(f"{args.data} is not a folder")

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    names = args.models or ["resnet18"]
    print("Checking the photos for copies and wrong labels", flush=True)
    samples, unreadable = scan(args.data)
    kept, facts = audit(samples)
    parts = split(kept, args.seed)
    empty = [c for i, c in enumerate(CLASSES) if any(all(s.label != i for s in p) for p in parts.values())]
    if empty:
        raise SystemExit(f"Not enough distinct images to split these classes three ways: {', '.join(empty)}")
    facts["name"] = "Solar Panel Images" if args.data == ROOT / "dataset" else args.data.name
    facts["splits"] = {k: len(v) for k, v in parts.items()}
    print(json.dumps(facts | {"unreadable": unreadable}, indent=2), f"\nTraining {', '.join(names)} on {device}", flush=True)

    rows, winner = [], None
    for name in names:
        epochs = args.epochs * (3 if name == "scratch" else 1)
        try:
            model, size, val_f1 = fit(name, parts, device, epochs, args.batch, args.workers,
                                       args.size, args.backbone_lr)
        except (OSError, RuntimeError) as e:  # weights could not be fetched, or out of memory
            print(f"Skipping {name}: {e}", flush=True)
            continue
        z, y = predict(model, parts["test"], size, device)
        rows.append({"name": name, "kind": "from scratch" if name == "scratch" else "pretrained",
                     "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                     "val_macro_f1": val_f1, "test_accuracy": M.accuracy(y, z.argmax(1)), "test_macro_f1": M.macro_f1(y, z.argmax(1), K)})
        if winner is None or val_f1 > winner[3]:
            winner = (name, model.cpu(), size, val_f1)

    if winner is None:
        raise SystemExit("No model could be trained. Check the internet connection, or try: --models scratch --batch 8")
    name, model, size, _ = winner
    model.to(device)
    final, robustness, temperature = report(name, model, size, parts, device)
    latency = export(model, size, args.out / "models" / "helioscan.pt2")

    now = datetime.now(timezone.utc)
    card = {"name": name, "version": now.strftime("%Y.%m.%d"), "classes": CLASSES, "input_size": size,
            "resize_mode": "squash", "mean": MEAN, "std": STD, "temperature": temperature,
            "confidence_threshold": final["threshold"]}
    (args.out / "models" / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    (args.out / "reports").mkdir(parents=True, exist_ok=True)
    (args.out / "reports" / "metrics.json").write_text(json.dumps(
        {"generated_at": now.isoformat(), "dataset": facts, "models": rows, "final": final,
         "latency": latency, "robustness": robustness}, indent=2), encoding="utf-8")

    lo, hi = final["accuracy_ci95"]
    print(f"\nBest: {name}. Test accuracy {final['accuracy']:.1%} (95% CI {lo:.1%} to {hi:.1%}), "
          f"macro-F1 {final['macro_f1']:.3f}.\n"
          "Done. Close the app if it is open, then start it again and upload your photos.")


if __name__ == "__main__":
    main()
