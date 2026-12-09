"""Figuras do artigo Data in Brief a partir do pacote data/dib/<nome>.

    .venv/bin/python scripts/fig_dib.py
Saída: paper_dib/figs/exemplos.jpg, paper_dib/figs/tamanhos.pdf
"""
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/dib/BR-RoadDefects-GoPro-v1"
OUT = ROOT / "paper_dib/figs"
COR = {1: (214, 120, 42), 2: (52, 104, 235), 3: (122, 175, 27)}   # BGR: pothole azul, patch laranja, crack verde
COR_MPL = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a"}
NOME = {1: "Pothole", 2: "Patch", 3: "Crack"}

C = json.load(open(D / "annotations/train_coco.json"))
por = defaultdict(list)
for a in C["annotations"]:
    por[a["image_id"]].append(a)
imgs = {i["id"]: i for i in C["images"]}

# exemplos: 2 com panela, 2 com trinca, 2 com remendo
rng = random.Random(3)
esc = []
for cat in (1, 3, 2):
    cand = [i for i, A in por.items() if any(a["category_id"] == cat for a in A) and i not in esc]
    esc += rng.sample(cand, 2)
tiles = []
for i in esc:
    im = cv2.imread(str(D / imgs[i]["file_name"]))
    ov = im.copy()
    for a in por[i]:
        if "segmentation" in a and a["category_id"] == 3:
            p = np.array(a["segmentation"][0]).reshape(-1, 2).astype(np.int32)
            cv2.fillPoly(ov, [p], COR[3])
    im = cv2.addWeighted(ov, 0.4, im, 0.6, 0)
    for a in por[i]:
        x, y, w, h = map(int, a["bbox"])
        cv2.rectangle(im, (x, y), (x + w, y + h), COR[a["category_id"]], 4)
    tiles.append(cv2.resize(im, (960, 540)))
grid = np.vstack([np.hstack(tiles[k:k + 2]) for k in range(0, 6, 2)])
cv2.imwrite(str(OUT / "exemplos.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])

# distribuição de tamanho (altura da caixa) e posição vertical por classe, todos os splits
alt, ybase = defaultdict(list), defaultdict(list)
for sp in ("train", "val", "test"):
    Cs = json.load(open(D / f"annotations/{sp}_coco.json"))
    H = {i["id"]: i["height"] for i in Cs["images"]}
    for a in Cs["annotations"]:
        alt[a["category_id"]].append(a["bbox"][3])
        ybase[a["category_id"]].append((a["bbox"][1] + a["bbox"][3]) / H[a["image_id"]])
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax0 = plt.subplots(figsize=(4.5, 2.6))
ax = [ax0]
bins = np.logspace(np.log10(5), np.log10(1080), 30)
for c in (1, 2, 3):
    ax[0].hist(alt[c], bins=bins, histtype="step", lw=2, color=COR_MPL[c], density=True,
               label=f"{NOME[c]} (n = {len(alt[c]):,})")
ax[0].set_xscale("log"); ax[0].set_xlabel("Box height (pixels)"); ax[0].set_ylabel("Density")
ax[0].legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(OUT / "tamanhos.pdf"); fig.savefig(OUT / "tamanhos.png", dpi=200)
print("ok", esc)
