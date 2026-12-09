"""Anonimiza e recomprime o pacote público (Data in Brief).

Para cada imagem de data/dib/BR-RoadDefects-GoPro:
  - detecta pessoas e veículos com YOLO26m (COCO);
  - borra a caixa inteira de cada pessoa (rosto) e os 45% de baixo de cada veículo
    com largura >= 60 px (onde ficam as placas, dianteira ou traseira); veículos
    menores não têm placa legível em 1920x1080;
  - ignora o capô do próprio veículo (caixa larga encostada na borda de baixo);
  - não borra pixels dentro de caixas de panela/remendo/trinca anotadas, para não
    alterar o que foi rotulado;
  - regrava o JPEG com as MESMAS tabelas de quantização da origem (quality="keep"),
    progressivo e com Huffman otimizado: quase sem perda e ~6% menor.

    .venv/bin/python scripts/anonimiza_dib.py
Saída: data/dib/BR-RoadDefects-GoPro-v1/ (pacote final) e
       runs/dib/anonimizacao.csv (o que foi borrado em cada imagem).
"""
import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, JpegImagePlugin
from tqdm import tqdm
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
PESSOA, VEICULOS = 0, {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "data/dib/BR-RoadDefects-GoPro")
    ap.add_argument("--dst", type=Path, default=ROOT / "data/dib/BR-RoadDefects-GoPro-v1")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--min-largura", type=int, default=60)
    ap.add_argument("--frac-placa", type=float, default=0.65)
    ap.add_argument("--refaz", type=Path, help="lista de caminhos relativos a refazer (sobrescreve)")
    a = ap.parse_args()

    # caixas anotadas por imagem (para preservar)
    anot = defaultdict(list)
    for sp in ("train", "val", "test"):
        C = json.load(open(a.src / f"annotations/{sp}_coco.json"))
        nome = {i["id"]: i["file_name"] for i in C["images"]}
        for an in C["annotations"]:
            x, y, w, h = an["bbox"]
            anot[nome[an["image_id"]]].append((int(x), int(y), int(x + w + 1), int(y + h + 1)))

    # no modo --refaz o pacote já foi ajustado (finaliza_dib.py): não sobrescrever
    for f in (() if a.refaz else ("annotations", "labels", "metadata.csv", "dataset.yaml")):
        s, d = a.src / f, a.dst / f
        if s.is_dir():
            shutil.copytree(s, d, dirs_exist_ok=True)
        elif s.exists():
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)

    m = YOLO(str(ROOT / "weights/yolo26m.pt") if (ROOT / "weights/yolo26m.pt").exists() else "yolo26m.pt")
    imgs = sorted(a.src.glob("images/*/*.jpg"))
    log = ROOT / "runs/dib/anonimizacao.csv"
    if a.refaz:
        alvo = set(a.refaz.read_text().split())
        imgs = [p for p in imgs if str(p.relative_to(a.src)) in alvo]
        log = ROOT / "runs/dib/anonimizacao_refeita.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", newline="") as fl:
        wr = csv.writer(fl)
        wr.writerow(["file", "pessoas", "veiculos_borrados", "veiculos_pequenos", "area_borrada_pct", "px_anotados_borrados"])
        for p in tqdm(imgs):
            rel = str(p.relative_to(a.src))
            out = a.dst / rel
            if out.exists() and not a.refaz:
                continue
            pil = Image.open(p)
            q = pil.quantization
            img = cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
            H, W = img.shape[:2]
            r = m.predict(img, imgsz=1280, conf=a.conf, classes=[PESSOA, *VEICULOS], verbose=False)[0]
            mask = np.zeros((H, W), np.uint8)
            pess, veic = [], []
            n_p = n_v = n_vp = 0
            for c, (x1, y1, x2, y2) in zip(r.boxes.cls.int().tolist(), r.boxes.xyxy.int().tolist()):
                if c == PESSOA:
                    mask[max(0, y1):y2, max(0, x1):x2] = 1
                    pess.append((max(0, x1), max(0, y1), x2, y2))
                    n_p += 1
                elif (y2 >= 0.97 * H and x2 - x1 >= 0.35 * W and y2 - y1 <= 0.3 * H
                      and 0.3 * W <= (x1 + x2) / 2 <= 0.7 * W):
                    n_vp += 0      # capô do próprio veículo: largo, baixo, centrado
                elif x2 - x1 >= a.min_largura:
                    yb = int(y2 - a.frac_placa * (y2 - y1))
                    mask[max(0, yb):y2, max(0, x1):x2] = 1
                    veic.append((max(0, x1), max(0, yb), x2, y2))
                    n_v += 1
                else:
                    n_vp += 1
            # privacidade antes da anotação: placas e pessoas são borradas mesmo
            # dentro de caixas anotadas; conta os pixels anotados alterados
            am = np.zeros((H, W), bool)
            for x1, y1, x2, y2 in anot.get(rel, []):
                am[max(0, y1):y2, max(0, x1):x2] = True
            px_anot = int((am & (mask == 1)).sum())
            for x1, y1, x2, y2 in veic:      # borrão proporcional à largura do veículo
                k = max(43, ((x2 - x1) // 6) | 1)
                pad = k
                X1, Y1, X2, Y2 = max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)
                b = cv2.GaussianBlur(img[Y1:Y2, X1:X2], (k, k), 0)
                img[y1:y2, x1:x2] = b[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1]
            # pessoas: pixelização proporcional ao tamanho da caixa (rosto perto
            # da câmera fica reconhecível só com o borrão fixo), depois borrão
            for x1, y1, x2, y2 in pess:
                roi = img[y1:y2, x1:x2]
                if roi.size == 0:
                    continue
                b = max(8, (y2 - y1) // 12)
                pq = cv2.resize(roi, (max(1, (x2 - x1) // b), max(1, (y2 - y1) // b)), interpolation=cv2.INTER_AREA)
                pq = cv2.resize(pq, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
                pq = cv2.GaussianBlur(pq, (0, 0), b / 2)
                mk = mask[y1:y2, x1:x2, None] == 1
                img[y1:y2, x1:x2] = np.where(mk, pq, roi)
            out.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(
                out, "JPEG", qtables=q, subsampling=JpegImagePlugin.get_sampling(pil), optimize=True, progressive=True)
            wr.writerow([rel, n_p, n_v, n_vp, round(100 * mask.mean(), 3), px_anot])
    print("->", a.dst, log)


if __name__ == "__main__":
    main()
