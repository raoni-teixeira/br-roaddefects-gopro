"""Concordância entre a anotação cega (CVAT task 765) e a referência do pacote público.

Amostra: runs/dib/concordancia/mapa.csv (scripts/amostra_concordancia.py).
Referência: data/dib/BR-RoadDefects-GoPro-v1/annotations/test_coco.json
(1 = pothole, 2 = patch, 3 = crack; crack só vale em quadros com crack_annotated = 1).
Anotação cega: rótulos buraco, remendo, Trincas, Couro de jacare (os dois últimos -> crack).

Métricas
  - por imagem (presença da classe): concordância, kappa de Cohen, PABAK;
  - por objeto (panela, remendo): pareamento guloso por IoU de caixa >= limiar, F1, P e R
    tomando a referência como "verdade" (F1 é simétrico);
  - trinca: presença por imagem + IoU das máscaras (união dos polígonos) por quadro;
  - IC 95 % por bootstrap agrupado por gravação.

    .venv/bin/python scripts/concordancia.py [--excluir 150-199] [--saida runs/dib/concordancia]
"""
import argparse
import collections
import csv
import json
import random
from pathlib import Path

import numpy as np
import requests
from dotenv import dotenv_values
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/dib/BR-RoadDefects-GoPro-v1"
TASK = 765
MAPA_CVAT = {"buraco": "pothole", "remendo": "patch", "Trincas": "crack", "Couro de jacare": "crack"}
MAPA_REF = {1: "pothole", 2: "patch", 3: "crack"}


def baixa_cvat():
    e = dotenv_values(ROOT / ".env")
    H = e["CVAT_HOST"].rstrip("/")
    s = requests.Session()
    s.headers["X-Organization"] = "RDT3"
    r = s.post(H + "/api/auth/login", json={"username": e["CVAT_USER"], "password": e["CVAT_PASS"]})
    r.raise_for_status()
    s.headers["Authorization"] = "Token " + r.json()["key"]
    nomes = [f["name"].split("/")[-1] for f in s.get(f"{H}/api/tasks/{TASK}/data/meta").json()["frames"]]
    lab = {l["id"]: l["name"] for l in
           s.get(f"{H}/api/labels", params={"task_id": TASK, "page_size": 100}).json()["results"]}
    a = s.get(f"{H}/api/tasks/{TASK}/annotations").json()
    if a.get("tracks"):
        print("AVISO: há tracks na task; ignoradas")
    return nomes, lab, a["shapes"]


def caixa(tipo, p):
    xs, ys = p[0::2], p[1::2]
    return [min(xs), min(ys), max(xs), max(ys)]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def pareia(ref, ann, lim):
    """Pareamento guloso pelo maior IoU. Devolve número de pares."""
    pares = sorted(((iou(r, a), i, j) for i, r in enumerate(ref) for j, a in enumerate(ann)), reverse=True)
    ur, ua, n = set(), set(), 0
    for v, i, j in pares:
        if v < lim:
            break
        if i not in ur and j not in ua:
            ur.add(i); ua.add(j); n += 1
    return n


def mascara(polis, w, h):
    im = Image.new("1", (w, h), 0)
    d = ImageDraw.Draw(im)
    for p in polis:
        if len(p) >= 6:
            d.polygon(list(zip(p[0::2], p[1::2])), fill=1)
    return np.asarray(im, dtype=bool)


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n = len(a)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    k = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    return po, k, 2 * po - 1, n


def metricas(linhas):
    """linhas: dicts por quadro. Devolve dict de métricas."""
    m = {}
    for c in ("pothole", "patch"):
        po, k, pabak, n = kappa([l["ref_n"][c] > 0 for l in linhas], [l["ann_n"][c] > 0 for l in linhas])
        m[f"{c}_img_acordo"], m[f"{c}_img_kappa"], m[f"{c}_img_pabak"] = po, k, pabak
        for lim in (0.5, 0.3):
            tp = sum(l[f"tp{lim}"][c] for l in linhas)
            nr = sum(l["ref_n"][c] for l in linhas)
            na = sum(l["ann_n"][c] for l in linhas)
            m[f"{c}_obj{lim}_P"] = tp / na if na else float("nan")
            m[f"{c}_obj{lim}_R"] = tp / nr if nr else float("nan")
            m[f"{c}_obj{lim}_F1"] = 2 * tp / (na + nr) if na + nr else float("nan")
        m[f"{c}_n_ref"] = sum(l["ref_n"][c] for l in linhas)
        m[f"{c}_n_ann"] = sum(l["ann_n"][c] for l in linhas)
    lc = [l for l in linhas if l["crack_annotated"]]
    po, k, pabak, n = kappa([l["ref_n"]["crack"] > 0 for l in lc], [l["ann_n"]["crack"] > 0 for l in lc])
    m["crack_img_acordo"], m["crack_img_kappa"], m["crack_img_pabak"], m["crack_n_quadros"] = po, k, pabak, n
    inter = sum(l["crack_inter"] for l in lc)
    uni = sum(l["crack_uniao"] for l in lc)
    m["crack_mask_IoU_agregado"] = inter / uni if uni else float("nan")
    soma = sum(l["crack_ref_px"] + l["crack_ann_px"] for l in lc)
    m["crack_mask_Dice_agregado"] = 2 * inter / soma if soma else float("nan")
    m["n_quadros"] = len(linhas)
    return m


def bootstrap(linhas, B=2000, seed=0):
    rng = random.Random(seed)
    por = collections.defaultdict(list)
    for l in linhas:
        por[l["recording"]].append(l)
    gr = list(por)
    amostras = collections.defaultdict(list)
    for _ in range(B):
        s = [l for g in (rng.choice(gr) for _ in gr) for l in por[g]]
        for k, v in metricas(s).items():
            amostras[k].append(v)
    return {k: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) for k, v in amostras.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--excluir", default="150-199", help="faixas de quadros do CVAT a excluir, ex. 150-199,170-179")
    ap.add_argument("--saida", default=str(ROOT / "runs/dib/concordancia"))
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--min-lado", type=float, default=0,
                    help="ignora caixas de panela/remendo com sqrt(área) menor que isto (px), nos dois lados")
    args = ap.parse_args()
    excl = set()
    for faixa in filter(None, args.excluir.split(",")):
        a, b = map(int, faixa.split("-"))
        excl |= set(range(a, b + 1))

    mapa = {r["cvat_nome"]: r for r in csv.DictReader(open(ROOT / "runs/dib/concordancia/mapa.csv"))}
    meta = {r["image_id"]: r for r in csv.DictReader(open(D / "metadata.csv"))}
    coco = json.load(open(D / "annotations/test_coco.json"))
    ref = collections.defaultdict(list)
    for an in coco["annotations"]:
        ref[an["image_id"]].append(an)

    nomes, lab, shapes = baixa_cvat()
    ann = collections.defaultdict(list)
    tipos = collections.Counter()
    for s in shapes:
        tipos[(lab[s["label_id"]], s["type"])] += 1
        ann[s["frame"]].append(s)
    print("formas na task:", dict(tipos))

    linhas = []
    for f, nome in enumerate(nomes):
        if f in excl:
            continue
        m = mapa[nome]
        md = meta[m["image_id"]]
        w, h = int(md["width"]), int(md["height"])
        r_obj = collections.defaultdict(list)
        r_pol = []
        for an in ref[int(m["image_id"])]:
            c = MAPA_REF[an["category_id"]]
            x, y, bw, bh = an["bbox"]
            if c == "crack" or (bw * bh) ** 0.5 >= args.min_lado:
                r_obj[c].append([x, y, x + bw, y + bh])
            if c == "crack":
                r_pol += [p for p in an.get("segmentation") or [] if isinstance(p, list)]
        a_obj = collections.defaultdict(list)
        a_pol = []
        for s in ann.get(f, []):
            c = MAPA_CVAT[lab[s["label_id"]]]
            b = caixa(s["type"], s["points"])
            if c == "crack" or ((b[2] - b[0]) * (b[3] - b[1])) ** 0.5 >= args.min_lado:
                a_obj[c].append(b)
            if c == "crack":
                p = s["points"]
                if s["type"] == "rectangle":
                    p = [p[0], p[1], p[2], p[1], p[2], p[3], p[0], p[3]]
                a_pol.append(p)
        l = {"frame": f, "cvat_nome": nome, "image_id": m["image_id"], "recording": m["recording"],
             "estrato": m["estrato"], "crack_annotated": md["crack_annotated"] == "1",
             "ref_n": {c: len(r_obj[c]) for c in ("pothole", "patch", "crack")},
             "ann_n": {c: len(a_obj[c]) for c in ("pothole", "patch", "crack")}}
        for lim in (0.5, 0.3):
            l[f"tp{lim}"] = {c: pareia(r_obj[c], a_obj[c], lim) for c in ("pothole", "patch")}
        if l["crack_annotated"]:
            mr, ma = mascara(r_pol, w, h), mascara(a_pol, w, h)
            l["crack_inter"], l["crack_uniao"] = int((mr & ma).sum()), int((mr | ma).sum())
            l["crack_ref_px"], l["crack_ann_px"] = int(mr.sum()), int(ma.sum())
        linhas.append(l)

    m = metricas(linhas)
    ic = bootstrap(linhas, args.B)
    out = Path(args.saida)
    with open(out / "concordancia_por_quadro.csv", "w", newline="") as fo:
        wr = csv.writer(fo)
        wr.writerow(["frame", "cvat_nome", "image_id", "recording", "estrato", "crack_annotated",
                     "ref_pothole", "ann_pothole", "tp05_pothole", "ref_patch", "ann_patch", "tp05_patch",
                     "ref_crack", "ann_crack", "crack_iou"])
        for l in linhas:
            ci = l["crack_inter"] / l["crack_uniao"] if l.get("crack_uniao") else ""
            wr.writerow([l["frame"], l["cvat_nome"], l["image_id"], l["recording"], l["estrato"],
                         int(l["crack_annotated"]), l["ref_n"]["pothole"], l["ann_n"]["pothole"],
                         l["tp0.5"]["pothole"], l["ref_n"]["patch"], l["ann_n"]["patch"], l["tp0.5"]["patch"],
                         l["ref_n"]["crack"], l["ann_n"]["crack"], ci])
    res = {k: {"valor": v, "ic95": ic.get(k)} for k, v in m.items()}
    res["_config"] = {"excluir": args.excluir, "min_lado": args.min_lado, "B": args.B, "n_gravacoes": len({l["recording"] for l in linhas})}
    json.dump(res, open(out / "concordancia.json", "w"), indent=1, default=float)
    print(f"\nquadros: {m['n_quadros']}  gravações: {res['_config']['n_gravacoes']}  excluídos: {args.excluir}")
    for k, v in m.items():
        lo, hi = ic[k]
        print(f"  {k:28s} {v:7.3f}   [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main()
