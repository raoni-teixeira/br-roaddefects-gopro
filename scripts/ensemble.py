"""Funde predições em cache (prediz.py) com Weighted Boxes Fusion e avalia.

    python scripts/ensemble.py --lista test_cvat \
        --membros y26s@1024 y26m@1024 y26m@1024f y26m@1280 rfdetr@704 \
        --combos "y26m@1024" "y26m@1024,y26m@1024f,y26m@1280" "all"

Imprime AP50 e F1@0,5 por classe para cada membro isolado e para cada
combinação (a régua é icm/avalia_det.py, igual para todos).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from ensemble_boxes import weighted_boxes_fusion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from icm.avalia_det import carrega_gt, metricas  # noqa: E402


def carrega(membro, lista):
    z = np.load(ROOT / "runs/preds" / membro / f"{lista}.npz")
    return {p: z[str(i)] for i, p in enumerate(z["_paths"])}


def funde(por_membro, paths, pesos, iou_thr, skip):
    out = []
    for p in paths:
        B, S, L = [], [], []
        for m in por_membro:
            d = m.get(p, np.zeros((0, 6)))
            B.append(np.clip(d[:, 1:5], 0, 1).tolist())
            S.append(d[:, 5].tolist())
            L.append(d[:, 0].tolist())
        if not any(len(s) for s in S):
            out.append(np.zeros((0, 6)))
            continue
        b, s, l = weighted_boxes_fusion(B, S, L, weights=pesos, iou_thr=iou_thr,
                                        skip_box_thr=skip, conf_type="avg")
        out.append(np.column_stack([l, b, s]))
    return out


def filtra_roi(dets, roi):
    """Mantém só caixas com centro dentro do polígono (coords normalizadas)."""
    if roi is None or not len(dets):
        return dets
    from matplotlib.path import Path as Poly
    k = 1 if dets.shape[1] == 6 or dets.shape[1] == 5 else 0
    c = np.column_stack([(dets[:, k] + dets[:, k + 2]) / 2, (dets[:, k + 1] + dets[:, k + 3]) / 2])
    return dets[Poly(roi).contains_points(c)]


def linha(nome, res):
    partes = [f"{nome:45s}"]
    for c, r in res.items():
        partes.append(f"{c}: AP50 {r['AP50']:.3f} F1 {r['F1']:.3f}" if r else f"{c}: -")
    return "  ".join(partes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lista", required=True, help="nome da lista, ex. test_cvat")
    ap.add_argument("--membros", nargs="+", required=True)
    ap.add_argument("--combos", nargs="*", default=["all"],
                    help='membros separados por vírgula; "all" = todos')
    ap.add_argument("--iou", type=float, default=0.55)
    ap.add_argument("--skip", type=float, default=0.02)
    ap.add_argument("--classes", default=ROOT / "configs/classes.yaml",
                    help="arquivo de classes (ex. configs/classes_remendo.yaml)")
    ap.add_argument("--roi-config", default=None,
                    help="avalia só dentro do ROI deste pipeline*.yaml (ignora o resto)")
    a = ap.parse_args()

    classes = yaml.safe_load(open(a.classes))["names"]
    cache = {m: carrega(m, a.lista) for m in a.membros}
    paths = list(next(iter(cache.values())).keys())
    roi = yaml.safe_load(open(a.roi_config))["roi"] if a.roi_config else None
    gts = [filtra_roi(carrega_gt(p), roi) for p in paths]
    for m in cache:
        cache[m] = {p: filtra_roi(d, roi) for p, d in cache[m].items()}

    print(f"== {a.lista}: {len(paths)} imagens" + (f" (só ROI de {a.roi_config})" if roi else ""))
    for m in a.membros:
        print(linha(m, metricas([cache[m].get(p, np.zeros((0, 6))) for p in paths], gts, classes)))
    for combo in a.combos:
        ms = a.membros if combo == "all" else combo.split(",")
        if len(ms) < 2:
            continue
        preds = funde([cache[m] for m in ms], paths, None, a.iou, a.skip)
        print(linha("WBF[" + "+".join(ms) + "]", metricas(preds, gts, classes)))


if __name__ == "__main__":
    main()
