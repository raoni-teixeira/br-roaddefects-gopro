"""Predições de um membro do ensemble numa lista de imagens, com cache.

Cada variante de TTA é gravada como um membro separado, para o ensemble.py
poder testar combinações sem rodar os modelos de novo:

    python scripts/prediz.py --modelo yolo:runs/detect/icm_y26m/weights/best.pt \
        --nome y26m --listas data/yolo/test_cvat.txt --escalas 1024 1280 --flip
    python scripts/prediz.py --modelo rfdetr:runs/rfdetr/checkpoint_best_ema.pth \
        --nome rfdetr --listas data/yolo/test_cvat.txt --escalas 704

Saída: runs/preds/<nome>@<escala>[f]/<lista>.npz  (um array (K,6) por imagem:
cls, x1, y1, x2, y2 normalizados, conf).
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
CONF_MIN = 0.01  # baixo de propósito: AP e fusão precisam da cauda


class Yolo:
    def __init__(self, peso):
        from ultralytics import YOLO
        self.m = YOLO(peso)

    def __call__(self, img, escala):
        r = self.m.predict(img, imgsz=escala, conf=CONF_MIN, verbose=False, max_det=300)[0]
        b = r.boxes
        return np.column_stack([b.cls.cpu().numpy(), b.xyxyn.cpu().numpy(), b.conf.cpu().numpy()])


class RfDetr:
    def __init__(self, peso, tamanho="medium", offset=0):
        import rfdetr
        cls = getattr(rfdetr, f"RFDETR{tamanho.capitalize()}")
        self.m = cls(pretrain_weights=peso)
        self.offset = offset  # id da categoria COCO -> id da classe unificada

    def __call__(self, img, escala):
        w, h = img.size
        d = self.m.predict(img, threshold=CONF_MIN)
        if len(d) == 0:
            return np.zeros((0, 6))
        xy = d.xyxy / [w, h, w, h]
        return np.column_stack([d.class_id - self.offset, xy, d.confidence])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True, help="yolo:<pt> ou rfdetr:<pth>")
    ap.add_argument("--nome", required=True)
    ap.add_argument("--listas", nargs="+", type=Path, required=True)
    ap.add_argument("--escalas", nargs="+", type=int, default=[1024])
    ap.add_argument("--flip", action="store_true", help="também a imagem espelhada")
    ap.add_argument("--rfdetr-tamanho", default="medium")
    ap.add_argument("--rfdetr-offset", type=int, default=0,
                    help="o RF-DETR treinado aqui numera as classes a partir de 0 (conferido)")
    a = ap.parse_args()

    tipo, peso = a.modelo.split(":", 1)
    modelo = Yolo(peso) if tipo == "yolo" else RfDetr(peso, a.rfdetr_tamanho, a.rfdetr_offset)
    variantes = [(s, f) for s in a.escalas for f in ([False, True] if a.flip else [False])]
    for lista in a.listas:
        imgs = [l.strip() for l in open(lista) if l.strip()]
        outs = {}
        for s, f in variantes:
            dst = ROOT / "runs/preds" / f"{a.nome}@{s}{'f' if f else ''}" / f"{lista.stem}.npz"
            if not dst.exists():
                outs[(s, f)] = (dst, {})
        if not outs:
            print(f"{lista.stem}: já em cache")
            continue
        for p in tqdm(imgs, desc=f"{a.nome} {lista.stem}"):
            img = Image.open(p).convert("RGB")
            for (s, f), (_, res) in outs.items():
                im = img.transpose(Image.FLIP_LEFT_RIGHT) if f else img
                d = modelo(im, s)
                if f and len(d):
                    d[:, [1, 3]] = 1 - d[:, [3, 1]]  # desfaz o espelhamento
                res[p] = d.astype(np.float32)
        for dst, res in outs.values():
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dst, **{str(i): v for i, v in enumerate(res.values())},
                                _paths=np.array(list(res.keys())))
            print("->", dst)


if __name__ == "__main__":
    main()
