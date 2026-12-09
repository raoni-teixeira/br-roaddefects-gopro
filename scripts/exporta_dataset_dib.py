"""Pacote público do dataset (artigo Data in Brief): as 8.000 imagens de treino do
artigo TRR (train_8000) + as 1.000 de validação (val_1000) + o teste (6.907),
exatamente as mesmas divisões usadas nos experimentos.

Conteúdo por imagem: caixas de panela e remendo (as do treino, YOLO), as formas
originais da anotação (polígonos quando foram polígonos) em COCO e, quando a
trinca foi anotada com polígonos na task, os polígonos de trinca.

    .venv/bin/python scripts/exporta_dataset_dib.py            # só estatísticas
    .venv/bin/python scripts/exporta_dataset_dib.py --copiar   # monta data/dib/<nome>
"""
import argparse
import csv
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_dataset_paper import PANELA, TRINCA, gravacao  # noqa: E402

NOME = "BR-RoadDefects-GoPro"
SPLITS = {"train": "train_8000.txt", "val": "val_1000.txt", "test": "test.txt"}
CATS = [{"id": 1, "name": "pothole"}, {"id": 2, "name": "patch"}, {"id": 3, "name": "crack"}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--copiar", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "data/dib" / NOME)
    a = ap.parse_args()
    inv = {t["id"]: set(t["rotulos"]) for t in
           json.load(open(ROOT / "runs/inventario/140_RDT3.json"))["tasks"]}
    anot = {}
    for f in (ROOT / "data/raw/cvat140").glob("*/*/anotacoes.json"):
        A = json.load(open(f))
        anot[(A["projeto_id"], A["task_id"])] = (f.parent, A, {q["quadro"]: q for q in A["quadros"]})

    det = ROOT / "data/paper/det"
    rec_id, camp_id = {}, {}
    linhas, coco, stats = [], {}, defaultdict(Counter)
    n = 0
    for split, lst in SPLITS.items():
        coco[split] = {"images": [], "annotations": [], "categories": CATS,
                       "info": {"description": NOME, "version": "1.0"}}
        for l in sorted(l.strip() for l in open(det / lst) if l.strip()):
            stem = Path(l).stem
            pj, tk, qd = map(int, re.match(r"p(\d+)_t(\d+)_(\d+)", stem).groups())
            pasta, A, Q = anot[(pj, tk)]
            q = Q[qd]
            n += 1
            iid = f"{n:06d}"
            g = gravacao(q["nome"])
            rec_id.setdefault(g, f"R{len(rec_id) + 1:03d}")
            camp_id.setdefault(pj, "ABCDEFGH"[len(camp_id)])
            w, h = round(q["w0"] * q["escala"]), round(q["h0"] * q["escala"])
            yolo = (det / "labels" / f"{stem}.txt").read_text()
            rt = inv.get(tk, set())
            tr = [f for f in q["formas"] if f["classe"] in TRINCA]
            crack_ok = bool(rt & TRINCA) and pj != 47 and all(f["tipo"] == "polygon" for f in tr)
            c = Counter()
            coco[split]["images"].append({"id": n, "file_name": f"images/{split}/{iid}.jpg",
                                          "width": w, "height": h})
            for f in q["formas"]:
                cat = 1 if f["classe"] in PANELA else 2 if f["classe"] == "remendo" else \
                    3 if (f["classe"] in TRINCA and crack_ok) else None
                if cat is None:
                    continue
                xs, ys = f["pontos"][0::2], f["pontos"][1::2]
                x1, y1 = max(0, min(xs)), max(0, min(ys))
                x2, y2 = min(w, max(xs)), min(h, max(ys))
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                an = {"id": len(coco[split]["annotations"]) + 1, "image_id": n, "category_id": cat,
                      "bbox": [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)],
                      "area": round((x2 - x1) * (y2 - y1), 1), "iscrowd": 0}
                if f["tipo"] == "polygon" and len(f["pontos"]) >= 6:
                    an["segmentation"] = [[round(v, 1) for v in f["pontos"]]]
                coco[split]["annotations"].append(an)
                c[cat] += 1
            linhas.append({"image_id": iid, "split": split, "recording": rec_id[g],
                           "campaign": camp_id[pj], "source_frame": q["nome"].rsplit("frame_", 1)[-1].split(".")[0]
                           if "frame_" in q["nome"] else "",
                           "width": w, "height": h, "potholes": c[1], "patches": c[2],
                           "crack_annotated": int(crack_ok), "crack_polygons": c[3]})
            s = stats[split]
            s["images"] += 1; s["potholes"] += c[1]; s["patches"] += c[2]
            s["crack_annotated_images"] += crack_ok; s["crack_polygons"] += c[3]
            s["negatives"] += (c[1] + c[2] == 0)
            s["rec_" + rec_id[g]] = 1
            if a.copiar:
                for sub in (f"images/{split}", f"labels/{split}"):
                    (a.out / sub).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(pasta / "imagens" / f"{qd:06d}.jpg", a.out / f"images/{split}/{iid}.jpg")
                (a.out / f"labels/{split}/{iid}.txt").write_text(yolo)
    res = {}
    for sp, s in stats.items():
        r = {k: v for k, v in s.items() if not k.startswith("rec_")}
        r["recordings"] = sum(k.startswith("rec_") for k in s)
        res[sp] = r
        print(sp, r)
    print("recordings total", len(rec_id), "campaigns", camp_id)
    if a.copiar:
        (a.out / "annotations").mkdir(exist_ok=True)
        for sp in coco:
            json.dump(coco[sp], open(a.out / f"annotations/{sp}_coco.json", "w"))
        with open(a.out / "metadata.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(linhas[0]))
            wr.writeheader(); wr.writerows(linhas)
        (a.out / "dataset.yaml").write_text(
            "path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: pothole\n  1: patch\n")
    json.dump(res, open(ROOT / "data/dib_stats.json", "w"), indent=1)


if __name__ == "__main__":
    main()
