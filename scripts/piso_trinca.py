"""Piso de área trincada do modelo (% por km): ruído de fundo da segmentação em
quadros SEM trinca de outras gravações (negativas da val e do teste de
data/paper/seg; nunca o proj. 43). Simula km de 200 quadros sorteados e devolve
o percentil 95 da área trincada, com a mesma faixa de contagem, faixa do veículo
e pesos Z^3 da avaliação por km (calibração conjunta).

    .venv/bin/python scripts/piso_trinca.py --weights runs/paper/seg_2000/weights/best.pt
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from icm.faixa import ajusta, faixa  # noqa: E402
from avalia_icm_validacao import ESC, pares_gt, peso_linhas  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--config", default=ROOT / "configs/validacao.yaml")
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    dados = ROOT / "data/validacao/validacao_pavimento"
    tasks = sorted(p for p in dados.iterdir() if (p / "anotacoes.json").exists())
    P = np.vstack([pares_gt(json.load(open(t / "anotacoes.json"))["formas"], cfg["rotulos"]) for t in tasks])
    calib = ajusta(P)   # só geometria da câmera (pares de caixas), não usa rótulos de trinca
    w, h = 1920, 1080
    y_perto = cfg["y_perto"] * h
    y_longe, _ = faixa(calib, y_perto, cfg["espacamento_m"])
    hm, wm = h // ESC, w // ESC
    reg = np.zeros((hm, wm), np.uint8)
    cv2.fillPoly(reg, [(np.array(cfg["faixa_veiculo"]) * [wm, hm]).astype(np.int32)], 1)
    reg[: int(y_longe / ESC)] = 0
    reg[int(y_perto / ESC):] = 0
    pesos = peso_linhas(calib, h)[:, None] * reg

    d = ROOT / "data/paper/seg"
    imgs = []
    for s in ("val", "test"):
        for l in open(d / f"{s}.txt"):
            p = Path(l.strip())
            if p.name and (d / "labels" / f"{p.stem}.txt").read_text().strip() == "":
                imgs.append(p)
    m = YOLO(a.weights)
    areas, ref = [], pesos.sum()
    for p in tqdm(imgs):
        img = cv2.resize(cv2.imread(str(p)), (w, h))
        r = m.predict(img, imgsz=1024, conf=a.conf, verbose=False)[0]
        mask = np.zeros((hm, wm), np.uint8)
        if r.masks is not None:
            for poly in r.masks.xy:
                if len(poly) >= 3:
                    cv2.fillPoly(mask, [(poly / ESC).astype(np.int32)], 1)
        areas.append((pesos * mask).sum())
    areas = np.array(areas)
    rng = np.random.default_rng(0)
    km = [100 * areas[rng.integers(0, len(areas), 200)].sum() / (200 * ref) for _ in range(10000)]
    res = {"quadros": len(areas), "quadros_com_falso_positivo": int((areas > 0).sum()),
           "p50": float(np.percentile(km, 50)), "p95": float(np.percentile(km, 95))}
    print(json.dumps(res))
    json.dump(res, open(ROOT / "runs/paper/piso_trinca.json", "w"))


if __name__ == "__main__":
    main()
