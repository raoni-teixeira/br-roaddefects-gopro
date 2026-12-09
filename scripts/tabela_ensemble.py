"""Tabela do ensemble do artigo: AP50 no teste e F1 no teste com o limiar de cada
classe escolhido na validação (val_1000), nunca no próprio teste.

    .venv/bin/python scripts/tabela_ensemble.py --n 8000
Saída: paper/ensemble.json e tabela no terminal.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ensemble import carrega, funde  # noqa: E402
from icm.avalia_det import carrega_gt, metricas  # noqa: E402


def preds_de(ms, lista, cache):
    for m in ms:
        if (m, lista) not in cache:
            cache[(m, lista)] = carrega(m, lista)
    por = [cache[(m, lista)] for m in ms]
    paths = sorted(por[0])
    if len(ms) == 1:
        return paths, [por[0].get(p, np.zeros((0, 6))) for p in paths]
    return paths, funde(por, paths, None, 0.55, 0.02)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default="8000")
    a = ap.parse_args()
    N = a.n
    classes = yaml.safe_load(open(ROOT / "data/paper/det/dataset.yaml"))["names"]
    s, m, r = f"paper_det_{N}_y26s@1024", f"paper_det_{N}@1024", f"paper_rfdetr_{N}@704"
    cfg = {
        "YOLO26s": [s], "YOLO26m": [m], "RF-DETR Medium": [r],
        "YOLO26s + YOLO26m": [s, m], "YOLO26m + RF-DETR": [m, r],
        "YOLO26s/m + RF-DETR": [s, m, r],
        "+ flip TTA": [s, m, r, s + "f", m + "f", r + "f"],
    }
    cache, gts, out = {}, {}, {}
    for nome, ms in cfg.items():
        res = {}
        for lista in ("val_1000", "test"):
            paths, P = preds_de(ms, lista, cache)
            if lista not in gts:
                gts[lista] = [carrega_gt(p) for p in paths]
            res[lista] = (P, metricas(P, gts[lista], classes))
        linha = {}
        for c, cn in classes.items():
            thr = res["val_1000"][1][cn]["conf_F1"]
            P = res["test"][0]
            t = metricas([p[(p[:, 0] != c) | (p[:, 5] >= thr)] for p in P], gts["test"], {c: cn},
                         conf_fixo=thr)[cn]
            linha[cn] = {"AP50": res["test"][1][cn]["AP50"], "limiar_val": thr,
                         "F1_val_thr": t[f"F1@{thr}"], "F1_oraculo": res["test"][1][cn]["F1"]}
        linha["mAP50"] = float(np.mean([linha[cn]["AP50"] for cn in classes.values()]))
        out[nome] = linha
        print(f"{nome:22s} " + "  ".join(
            f"{cn}: AP50 {linha[cn]['AP50']:.3f} F1 {linha[cn]['F1_val_thr']:.3f} (thr {linha[cn]['limiar_val']:.2f})"
            for cn in classes.values()) + f"  mAP50 {linha['mAP50']:.3f}")
    json.dump(out, open(ROOT / "paper/ensemble.json", "w"), indent=1)


if __name__ == "__main__":
    main()
