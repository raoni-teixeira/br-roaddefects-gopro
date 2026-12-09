"""Figura da curva de aprendizado do artigo a partir de runs/paper/curva.jsonl.

    .venv/bin/python scripts/fig_curva.py
Saída: paper/figs/curva_aprendizado.{pdf,png}
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
C = {"tot": "#0b0b0b", "panela": "#2a78d6", "remendo": "#eb6834", "caixa": "#1baf7a"}

L = [json.loads(l) for l in open(ROOT / "runs/paper/curva.jsonl")]
L = [l for l in L if l.get("modelo", "yolo26m.pt") in ("yolo26m.pt", "yolo26m-seg.pt")]
det = sorted((l for l in L if l["tarefa"] == "det"), key=lambda l: l["n"])
seg = sorted((l for l in L if l["tarefa"] == "seg"), key=lambda l: l["n"])

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)


def serie(a, xs, ys, cor, rot, estilo="-", mk="o"):
    a.plot(xs, ys, estilo, color=cor, lw=2, marker=mk, ms=5, label=rot)


n = [l["n"] for l in det]
serie(ax[0], n, [l["mAP50"] for l in det], C["tot"], "mAP50 (both classes)")
serie(ax[0], n, [l["AP50_classe"]["panela"] for l in det], C["panela"], "Pothole AP50", "--", "s")
serie(ax[0], n, [l["AP50_classe"]["remendo"] for l in det], C["remendo"], "Patch AP50", "--", "^")
ax[0].set_title("(a) Pothole and patch detection", loc="left", fontsize=9)
n = [l["n"] for l in seg]
serie(ax[1], n, [l["mAP50"] for l in seg], C["tot"], "Mask AP50")
serie(ax[1], n, [l["box_mAP50"] for l in seg], C["caixa"], "Box AP50", "--", "s")
ax[1].set_title("(b) Crack segmentation", loc="left", fontsize=9)
for a, ls in zip(ax, (det, seg)):
    a.set_xscale("log", base=2)
    t = sorted({500, 1000, 2000, 4000, 8000} | {l["n"] for l in ls})
    a.set_xticks(t)
    a.set_xticklabels([str(v) if v < 1000 else f"{v / 1000:.0f}k" for v in t])
    a.minorticks_off()
    a.set_xlabel("Training images")
    a.grid(axis="y", color="#e4e3df", lw=0.6)
    a.legend(frameon=False, fontsize=7.5, loc="lower right")
ax[0].set_ylabel("AP50 on test split")
ax[0].set_ylim(0.3, 0.75)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(ROOT / f"paper/figs/curva_aprendizado.{ext}", dpi=200)
print("ok")
