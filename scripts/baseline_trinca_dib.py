"""Baseline de segmentação de trinca SÓ com as imagens do pacote público.

Treino: quadros com crack_annotated = 1 do treino (2.536); val: os da val (492);
teste: os do teste (1.766). Polígonos do COCO -> YOLO-seg. Mesmo protocolo da
curva de aprendizado (YOLO26m-seg, 1024 px, ~150 mil apresentações, semente 0).

    .venv/bin/python scripts/baseline_trinca_dib.py
Saída: runs/dib/seg/ e runs/dib/baseline_trinca.json
"""
import csv
import json
import os
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "data/dib/BR-RoadDefects-GoPro-v1"
D = ROOT / "data/dib/seg_yolo"

ok = {r["image_id"] for r in csv.DictReader(open(PKG / "metadata.csv")) if r["crack_annotated"] == "1"}
for sp in ("train", "val", "test"):
    (D / "images" / sp).mkdir(parents=True, exist_ok=True)
    (D / "labels" / sp).mkdir(parents=True, exist_ok=True)
    C = json.load(open(PKG / f"annotations/{sp}_coco.json"))
    polys = {}
    for a in C["annotations"]:
        if a["category_id"] == 3 and "segmentation" in a:
            polys.setdefault(a["image_id"], []).append(a["segmentation"][0])
    for im in C["images"]:
        iid = Path(im["file_name"]).stem
        if iid not in ok:
            continue
        w, h = im["width"], im["height"]
        dst = D / "images" / sp / f"{iid}.jpg"
        if not dst.exists():
            os.symlink(PKG / im["file_name"], dst)
        lin = ["0 " + " ".join(f"{min(max(v / (w if i % 2 == 0 else h), 0), 1):.6f}" for i, v in enumerate(p))
               for p in polys.get(im["id"], []) if len(p) >= 6]
        (D / "labels" / sp / f"{iid}.txt").write_text("\n".join(lin) + ("\n" if lin else ""))
cfg = D / "dataset.yaml"
yaml.safe_dump({"path": str(D), "train": "images/train", "val": "images/val", "test": "images/test",
                "names": {0: "crack"}}, open(cfg, "w"))
n = len(list((D / "images/train").glob("*.jpg")))
ep = int(min(100, max(25, round(150_000 / n))))
out = ROOT / "runs/dib"
m = YOLO(str(ROOT / "weights/yolo26m-seg.pt"))
m.train(data=str(cfg), epochs=ep, imgsz=1024, batch=8, project=str(out), name="seg", exist_ok=True,
        patience=20, cos_lr=True, close_mosaic=10, fliplr=0.5, degrees=0.0, perspective=0.0,
        workers=4, seed=0)
b = YOLO(out / "seg/weights/best.pt")
r = b.val(data=str(cfg), split="test", imgsz=1024, batch=8, project=str(out), name="seg_teste",
          exist_ok=True, plots=False)
res = {"train": n, "epochs": ep, "mask_AP50": float(r.seg.map50), "mask_AP50_95": float(r.seg.map),
       "box_AP50": float(r.box.map50)}
json.dump(res, open(out / "baseline_trinca.json", "w"), indent=1)
print(res)
