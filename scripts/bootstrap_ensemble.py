"""IC 95% do ganho de AP50 do ensemble sobre o melhor membro isolado no teste,
por bootstrap de tasks do CVAT (quadros consecutivos de uma gravação ficam juntos).

    .venv/bin/python scripts/bootstrap_ensemble.py --n 8000
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from tabela_ensemble import preds_de  # noqa: E402
from icm.avalia_det import carrega_gt, casa  # noqa: E402


def ap_de(d, n_gt):
    if n_gt == 0:
        return np.nan
    d = d[np.argsort(-d[:, 0])]
    tp = np.cumsum(d[:, 1]); fp = np.cumsum(1 - d[:, 1])
    rec, prec = tp / n_gt, tp / np.maximum(tp + fp, 1e-9)
    env = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
    return np.mean([env[rec >= r].max() if (rec >= r).any() else 0 for r in np.linspace(0, 1, 101)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default="8000")
    ap.add_argument("--reps", type=int, default=1000)
    a = ap.parse_args()
    N = a.n
    classes = yaml.safe_load(open(ROOT / "data/paper/det/dataset.yaml"))["names"]
    s, m, r = f"paper_det_{N}_y26s@1024", f"paper_det_{N}@1024", f"paper_rfdetr_{N}@704"
    cfg = {"YOLO26m": [m], "RF-DETR": [r], "YOLO26s/m + RF-DETR": [s, m, r],
           "+ flip TTA": [s, m, r, s + "f", m + "f", r + "f"]}
    cache = {}
    paths = None
    por_img = {}   # cfg -> classe -> lista por imagem de (d, n_gt)
    for nome, ms in cfg.items():
        paths, P = preds_de(ms, "test", cache)
        if "gts" not in cache:
            cache["gts"] = [carrega_gt(p) for p in paths]
        por_img[nome] = {c: [casa([p], [g], c) for p, g in zip(P, cache["gts"])] for c in classes}
    grupo = [re.match(r"(p\d+_t\d+)_", Path(p).name).group(1) for p in paths]
    idx = defaultdict(list)
    for i, g in enumerate(grupo):
        idx[g].append(i)
    gs = sorted(idx)
    rng = np.random.default_rng(0)

    def mapa(nome, sel):
        aps = []
        for c in classes:
            L = [por_img[nome][c][i] for i in sel]
            d = np.concatenate([x[0] for x in L]) if L else np.zeros((0, 2))
            aps.append(ap_de(d, sum(x[1] for x in L)))
        return aps

    todos = list(range(len(paths)))
    base = {n: mapa(n, todos) for n in cfg}
    difs = defaultdict(list)
    for _ in range(a.reps):
        sel = [i for g in rng.choice(gs, len(gs)) for i in idx[g]]
        v = {n: mapa(n, sel) for n in cfg}
        for ens in ("YOLO26s/m + RF-DETR", "+ flip TTA"):
            for ref in ("YOLO26m", "RF-DETR"):
                d = np.array(v[ens]) - np.array(v[ref])
                difs[f"{ens} - {ref}"].append(list(d) + [np.nanmean(d)])
    out = {"tasks": len(gs), "base": {n: dict(zip(list(classes.values()) + ["mAP50"], b + [np.nanmean(b)]))
                                      for n, b in base.items()}, "dif": {}}
    for k, L in difs.items():
        L = np.array(L)
        out["dif"][k] = {nm: [float(np.nanmean(L[:, j])), *map(float, np.nanpercentile(L[:, j], [2.5, 97.5]))]
                         for j, nm in enumerate(list(classes.values()) + ["mAP50"])}
        print(k, {nm: f"{v[0]:+.3f} ({v[1]:+.3f}, {v[2]:+.3f})" for nm, v in out["dif"][k].items()})
    json.dump(out, open(ROOT / "paper/ensemble_bootstrap.json", "w"), indent=1)


if __name__ == "__main__":
    main()
