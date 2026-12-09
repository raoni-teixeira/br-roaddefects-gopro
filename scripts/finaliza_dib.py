"""Ajustes finais do pacote DiB v1 (depois da conferência visual):
  - remove os frames sem pista (cabine e garagem; sem anotações);
  - acrescenta a coluna `scene` ao metadata.csv: night (céu escuro), urban (CLIP
    zero-shot, runs/dib/urbano/clip.csv: p(urbano) > p(rodovia)) ou highway.
    .venv/bin/python scripts/finaliza_dib.py"""
import csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/dib/BR-RoadDefects-GoPro-v1"
REMOVER = {"004306", "007460"}
urb = set((ROOT / "runs/dib/urbano/urbano_ids.txt").read_text().split())
noi = set((ROOT / "runs/dib/urbano/noite_ids.txt").read_text().split())

rows = list(csv.DictReader(open(D / "metadata.csv")))
campos = [c for c in rows[0] if c != "scene"] + ["scene"]
for r in rows:
    if r["image_id"] in REMOVER:
        assert int(r["potholes"]) == 0 and int(r["patches"]) == 0 and int(r["crack_polygons"]) == 0
        for p in (D / f"images/{r['split']}/{r['image_id']}.jpg", D / f"labels/{r['split']}/{r['image_id']}.txt"):
            p.unlink(missing_ok=True)
    r["scene"] = "night" if r["image_id"] in noi else "urban" if r["image_id"] in urb else "highway"
rows = [r for r in rows if r["image_id"] not in REMOVER]
with open(D / "metadata.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=campos); w.writeheader(); w.writerows(rows)

for sp in ("train", "val", "test"):
    p = D / f"annotations/{sp}_coco.json"; C = json.load(open(p))
    ids = {i["id"] for i in C["images"] if Path(i["file_name"]).stem in REMOVER}
    C["images"] = [i for i in C["images"] if i["id"] not in ids]
    C["annotations"] = [a for a in C["annotations"] if a["image_id"] not in ids]
    json.dump(C, open(p, "w"))
from collections import Counter
print(Counter((r["split"], r["scene"]) for r in rows), len(rows))
