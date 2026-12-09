"""Evaluate pothole/patch detections on BR-RoadDefects-GoPro (AP50 per class).

Predictions: one YOLO-format text file per image, same name as the label file,
each line "class cx cy w h confidence" (normalized), classes 0 = pothole, 1 = patch.

    python evaluate.py --labels labels/test --preds my_predictions/
                      [--val-labels labels/val --val-preds my_val_predictions/]

AP50: area under the precision envelope at 101 recall points, IoU >= 0.5,
greedy matching by confidence (the protocol of the baselines in the paper).
With --val-*, also reports F1 on the test set at the confidence threshold of
each class that maximizes F1 on the validation set.
Requires only numpy.
"""
import argparse
from pathlib import Path

import numpy as np

CLASSES = {0: "pothole", 1: "patch"}


def read(path, with_conf):
    rows = []
    if path.exists():
        for line in path.read_text().split("\n"):
            v = line.split()
            if len(v) >= (6 if with_conf else 5):
                c, cx, cy, w, h = map(float, v[:5])
                r = [c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
                rows.append(r + ([float(v[5])] if with_conf else []))
    return np.array(rows).reshape(-1, 6 if with_conf else 5)


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-12)


def match(labels_dir, preds_dir, cls):
    out, n_gt = [], 0
    for lf in sorted(Path(labels_dir).glob("*.txt")):
        g = read(lf, False); g = g[g[:, 0] == cls]
        p = read(Path(preds_dir) / lf.name, True); p = p[p[:, 0] == cls]
        n_gt += len(g)
        if not len(p):
            continue
        p = p[np.argsort(-p[:, 5])]
        used = np.zeros(len(g), bool)
        ious = iou(p[:, 1:5], g[:, 1:5]) if len(g) else np.zeros((len(p), 0))
        for i in range(len(p)):
            tp = False
            if ious.shape[1]:
                cand = np.where(~used & (ious[i] >= 0.5))[0]
                if len(cand):
                    used[cand[np.argmax(ious[i, cand])]] = True
                    tp = True
            out.append((p[i, 5], tp))
    return np.array(out, float).reshape(-1, 2), n_gt


def curves(d, n_gt):
    d = d[np.argsort(-d[:, 0])]
    tp = np.cumsum(d[:, 1]); fp = np.cumsum(1 - d[:, 1])
    rec = tp / max(n_gt, 1); prec = tp / np.maximum(tp + fp, 1e-9)
    return d, rec, prec


def ap50(d, n_gt):
    if not len(d):
        return 0.0
    _, rec, prec = curves(d, n_gt)
    env = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.mean([env[rec >= r].max() if (rec >= r).any() else 0 for r in np.linspace(0, 1, 101)]))


def best_threshold(d, n_gt):
    if not len(d):
        return 1.0
    d, rec, prec = curves(d, n_gt)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return float(d[int(np.argmax(f1)), 0])


def f1_at(d, n_gt, thr):
    s = d[d[:, 0] >= thr]
    tp = s[:, 1].sum(); p = tp / max(len(s), 1); r = tp / max(n_gt, 1)
    return 2 * p * r / max(p + r, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True); ap.add_argument("--preds", required=True)
    ap.add_argument("--val-labels"); ap.add_argument("--val-preds")
    a = ap.parse_args()
    aps = []
    for c, name in CLASSES.items():
        d, n = match(a.labels, a.preds, c)
        aps.append(ap50(d, n))
        line = f"{name:8s} n={n:5d}  AP50 {aps[-1]:.3f}"
        if a.val_labels and a.val_preds:
            thr = best_threshold(*match(a.val_labels, a.val_preds, c))
            line += f"  F1 {f1_at(d, n, thr):.3f} (threshold {thr:.3f} from validation)"
        print(line)
    print(f"mAP50    {np.mean(aps):.3f}")


if __name__ == "__main__":
    main()
