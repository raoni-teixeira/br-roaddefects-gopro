"""Avaliação de detecção independente de framework (mesma régua para modelos
isolados e ensembles).

Casamento guloso por confiança, IoU >= 0,5, uma detecção por caixa real, por
classe. Reporta AP50 (interpolação de 101 pontos, como o COCO) e F1 a IoU 0,5
no limiar que o maximiza (métrica do CRDDC2022) e num limiar fixo.
"""
from pathlib import Path

import numpy as np


def carrega_gt(img_path):
    """Caixas YOLO normalizadas -> array (N, 5): cls, x1, y1, x2, y2 (normalizado)."""
    lbl = Path(str(img_path).replace("/images/", "/labels/")).with_suffix(".txt")
    if not lbl.exists() or not lbl.read_text().strip():
        return np.zeros((0, 5))
    a = np.loadtxt(lbl, ndmin=2)
    if a.size == 0:
        return np.zeros((0, 5))
    c, x, y, w, h = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4]
    return np.column_stack([c, x - w / 2, y - h / 2, x + w / 2, y + h / 2])


def iou(a, b):
    """IoU entre (N,4) e (M,4)."""
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-12)


def casa(preds, gts, cls, thr=0.5):
    """Para uma classe: lista (conf, é_TP) de todas as predições e nº de reais."""
    out, n_gt = [], 0
    for p, g in zip(preds, gts):
        p = p[p[:, 0] == cls]
        g = g[g[:, 0] == cls]
        n_gt += len(g)
        if not len(p):
            continue
        p = p[np.argsort(-p[:, 5])]
        usado = np.zeros(len(g), bool)
        ious = iou(p[:, 1:5], g[:, 1:5]) if len(g) else np.zeros((len(p), 0))
        for i in range(len(p)):
            tp = False
            if ious.shape[1]:
                cand = np.where(~usado & (ious[i] >= thr))[0]
                if len(cand):
                    usado[cand[np.argmax(ious[i, cand])]] = True
                    tp = True
            out.append((p[i, 5], tp))
    return np.array(out, float).reshape(-1, 2), n_gt


def metricas(preds, gts, classes, conf_fixo=0.25):
    """preds: lista por imagem de (K,6) cls,x1,y1,x2,y2,conf; gts: (N,5)."""
    res = {}
    for c, nome in classes.items():
        d, n_gt = casa(preds, gts, c)
        if n_gt == 0:
            res[nome] = None
            continue
        d = d[np.argsort(-d[:, 0])] if len(d) else d
        tp = np.cumsum(d[:, 1]) if len(d) else np.zeros(0)
        fp = np.cumsum(1 - d[:, 1]) if len(d) else np.zeros(0)
        rec = tp / n_gt
        prec = tp / np.maximum(tp + fp, 1e-9)
        # AP50: envelope da precisão, 101 pontos de recall
        env = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
        ap = np.mean([env[rec >= r].max() if (rec >= r).any() else 0 for r in np.linspace(0, 1, 101)])
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
        k = int(np.argmax(f1)) if len(f1) else None
        sel = d[:, 0] >= conf_fixo if len(d) else np.zeros(0, bool)
        tpf = d[sel, 1].sum() if len(d) else 0
        pf, rf = tpf / max(sel.sum(), 1), tpf / n_gt
        res[nome] = {
            "n_real": n_gt, "AP50": ap,
            "F1": float(f1[k]) if k is not None else 0.0,
            "P": float(prec[k]) if k is not None else 0.0,
            "R": float(rec[k]) if k is not None else 0.0,
            "conf_F1": float(d[k, 0]) if k is not None else None,
            f"F1@{conf_fixo}": 2 * pf * rf / max(pf + rf, 1e-9),
        }
    return res
