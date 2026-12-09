"""Amostra cega para concordância entre anotadores (Scientific Data / TRR).

300 frames do teste do pacote público: 100 com panela,
100 com remendo e sem panela, 100 sem nenhum dos dois; no máximo 16 por gravação.
As imagens são copiadas com nomes neutros (cNNN.jpg) em ordem embaralhada;
o mapa nome -> image_id fica em runs/dib/concordancia/mapa.csv (não enviar ao CVAT).

    .venv/bin/python scripts/amostra_concordancia.py
"""
import csv
import random
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/dib/BR-RoadDefects-GoPro-v1"
OUT = ROOT / "runs/dib/concordancia"
rng = random.Random(2026)
meta = [r for r in csv.DictReader(open(D / "metadata.csv"))
        if r["split"] == "test"]
rng.shuffle(meta)
estratos = {"panela": lambda r: int(r["potholes"]) > 0,
            "remendo": lambda r: int(r["potholes"]) == 0 and int(r["patches"]) > 0,
            "negativo": lambda r: int(r["potholes"]) == 0 and int(r["patches"]) == 0}
por_grav, sel = Counter(), []
for nome, f in estratos.items():
    k = 0
    for r in meta:
        if k == 100:
            break
        if f(r) and por_grav[r["recording"]] < 16 and r not in sel:
            sel.append(r); por_grav[r["recording"]] += 1; k += 1
    print(nome, k)
rng.shuffle(sel)
img = OUT / "imagens"
img.mkdir(parents=True, exist_ok=True)
with open(OUT / "mapa.csv", "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(["cvat_nome", "image_id", "recording", "estrato"])
    for i, r in enumerate(sel, 1):
        n = f"c{i:03d}.jpg"
        shutil.copy2(D / f"images/test/{r['image_id']}.jpg", img / n)
        est = next(k for k, f in estratos.items() if f(r))
        w.writerow([n, r["image_id"], r["recording"], est])
print(len(sel), "imagens,", len(por_grav), "gravações ->", img)
