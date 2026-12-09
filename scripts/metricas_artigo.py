"""Métricas e figuras do artigo (TRR) a partir de runs/validacao/<versao>/icm_por_km.csv.

    .venv_detr/bin/python scripts/metricas_artigo.py [--csv runs/validacao/rem140/icm_por_km.csv]

Bootstrap por task (os km de uma mesma task são correlacionados).
Saída: paper/metricas.json, paper/figs/*.pdf
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
COND = ["Bom", "Regular", "Ruim", "Péssimo"]
NIV = ["bom", "regular", "ruim", "pessimo"]
VERSOES = {"modelo": "No confirmation", "modeloconf": "2-frame confirmation (all)",
           "final": "Final (confirmation for potholes only)"}


def metricas(t, v):
    e = t[f"{v}_IP"] - t["gt_IP"]
    r = {"IP_mae": e.abs().mean(), "IP_bias": e.mean(),
         "IP_r": np.corrcoef(t.gt_IP, t[f"{v}_IP"])[0, 1],
         "cond_acc": (t.gt_cond_IP == t[f"{v}_cond_IP"]).mean(),
         "cond_kappa_w": cohen_kappa_score(t.gt_cond_IP, t[f"{v}_cond_IP"], labels=COND, weights="linear")}
    for c, gtc in (("panelas", "gt_panela_faixa_km"), ("remendos", "gt_remendo_faixa_km"),
                   ("trincamento", "gt_trinca_pct")):
        mc = gtc.replace("gt_", f"{v}_")
        r[f"{c}_mae"] = (t[mc] - t[gtc]).abs().mean()
        r[f"{c}_gt_mean"] = t[gtc].mean()
        r[f"{c}_model_mean"] = t[mc].mean()
        r[f"{c}_r"] = np.corrcoef(t[gtc], t[mc])[0, 1] if t[mc].std() > 0 else float("nan")
        r[f"{c}_level_acc"] = (t[f"gt_nivel_{c}"] == t[f"{v}_nivel_{c}"]).mean()
    return r


def bootstrap(t, v, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    tasks = t.task.unique()
    out = []
    for _ in range(n):
        s = pd.concat([t[t.task == k] for k in rng.choice(tasks, len(tasks))])
        m = metricas(s, v)
        out.append([m["IP_mae"], m["IP_bias"], m["cond_acc"]])
    lo, hi = np.percentile(out, [2.5, 97.5], axis=0)
    return {"IP_mae_ci": [lo[0], hi[0]], "IP_bias_ci": [lo[1], hi[1]], "cond_acc_ci": [lo[2], hi[2]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=ROOT / "runs/validacao/rem140/icm_por_km.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "paper")
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    t = d[d.grupo == "teste_limpo"]
    res = {"n_km": len(t), "n_tasks": int(t.task.nunique()),
           "gt_cond_counts": t.gt_cond_IP.value_counts().to_dict(),
           "gt_level_counts": {c: t[f"gt_nivel_{c}"].value_counts().to_dict()
                               for c in ("panelas", "remendos", "trincamento")},
           "gt_potholes_total": float(t.gt_panela_faixa_km.sum()),
           "gt_IP_mean": t.gt_IP.mean()}
    for v in VERSOES:
        res[v] = metricas(t, v) | bootstrap(t, v)
        res[v]["cond_confusion"] = pd.crosstab(t.gt_cond_IP, t[f"{v}_cond_IP"]).reindex(
            index=COND, columns=COND, fill_value=0).values.tolist()
        for c in ("panelas", "remendos", "trincamento"):
            res[v][f"{c}_confusion"] = pd.crosstab(t[f"gt_nivel_{c}"], t[f"{v}_nivel_{c}"]).reindex(
                index=NIV, columns=NIV, fill_value=0).values.tolist()
    json.dump(res, open(a.out / "metricas.json", "w"), indent=1, default=float)
    print(json.dumps({v: {k: round(x, 3) if isinstance(x, float) else x for k, x in res[v].items()
                          if "confusion" not in k} for v in VERSOES}, indent=1, default=str))

    # Figura: IP modelo x anotação por km + componentes
    plt.rcParams.update({"font.size": 9, "font.family": "serif"})
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    lim = [0, max(t.gt_IP.max(), t.final_IP.max()) + 5]
    for x in (30, 50, 70):
        ax[0].axvline(x, c="0.85", lw=0.6); ax[0].axhline(x, c="0.85", lw=0.6)
    ax[0].scatter(t.gt_IP, t.final_IP, s=10, c="k")
    ax[0].plot(lim, lim, "k--", lw=0.7)
    ax[0].set(xlim=lim, ylim=lim, xlabel="IP, annotation", ylabel="IP, system", title="(a) Pavement index")
    ax[1].scatter(t.gt_remendo_faixa_km, t.final_remendo_faixa_km, s=10, c="k")
    m = max(t.gt_remendo_faixa_km.max(), t.final_remendo_faixa_km.max()) + 1
    ax[1].plot([0, m], [0, m], "k--", lw=0.7)
    ax[1].set(xlabel="Patches/km, annotation", ylabel="Patches/km, system", title="(b) Patches")
    ax[2].scatter(t.gt_trinca_pct, t.final_trinca_pct, s=10, c="k")
    m = max(t.gt_trinca_pct.max(), t.final_trinca_pct.max()) * 1.05
    ax[2].plot([0, m], [0, m], "k--", lw=0.7)
    ax[2].set(xlabel="Cracked area %, annotation", ylabel="Cracked area %, system", title="(c) Cracking")
    fig.tight_layout()
    fig.savefig(a.out / "figs/scatter_km.pdf"); fig.savefig(a.out / "figs/scatter_km.png", dpi=200)
    print("->", a.out / "metricas.json")


if __name__ == "__main__":
    main()
