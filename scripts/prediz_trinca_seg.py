"""Máscaras de trinca (YOLO-seg) em todos os quadros de validação.

    .venv/bin/python scripts/prediz_trinca_seg.py --weights runs/detect/trinca_y26m_seg/weights/best.pt

Saída: runs/validacao/trinca_seg/<task>.npz, uma máscara por quadro em 1/4 da
resolução (a mesma grade do avaliador), compactada com packbits, mais o
formato original em "_forma".
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
ESC = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--dados", type=Path, default=ROOT / "data/validacao/validacao_pavimento")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/validacao/trinca_seg")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1024)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    m = YOLO(a.weights)
    for d in sorted(p for p in a.dados.iterdir() if p.is_dir()):
        dst = a.out / f"{d.name}.npz"
        if dst.exists():
            continue
        res = {}
        for p in tqdm(sorted((d / "imagens").glob("*.jpg")), desc=d.name):
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            hm, wm = h // ESC, w // ESC
            r = m.predict(img, imgsz=a.imgsz, conf=a.conf, verbose=False, retina_masks=False)[0]
            mask = np.zeros((hm, wm), np.uint8)
            if r.masks is not None:
                for poly in r.masks.xy:  # polígonos em pixels da imagem original
                    if len(poly) >= 3:
                        cv2.fillPoly(mask, [(poly / ESC).astype(np.int32)], 1)
            res[p.stem] = np.packbits(mask.ravel())
        res["_forma"] = np.array([hm, wm])
        np.savez_compressed(dst, **res)
        print("->", dst)


if __name__ == "__main__":
    main()
