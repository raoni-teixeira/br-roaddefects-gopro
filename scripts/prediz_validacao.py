"""Roda os detectores em todos os quadros de validação e guarda as predições.

Panela e trinca: ensemble yolo26s + yolo26m + RF-DETR (WBF). Remendo: RF-DETR
de remendo. Guarda tudo com confiança baixa (o limiar é aplicado na avaliação).

    .venv_detr/bin/python scripts/prediz_validacao.py

Saída: runs/validacao/preds/<task>.npz  (por quadro: array (K,6)
cls[0 panela, 1 trinca, 2 remendo], x1, y1, x2, y2 normalizados, conf)
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from icm.ensemble_det import EnsembleDetector  # noqa: E402
from video_ensemble import DetectorRemendo  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", type=Path, default=ROOT / "data/validacao/validacao_pavimento")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/validacao/preds")
    ap.add_argument("--peso-remendo", default=None, help="checkpoint do RF-DETR de remendo")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    ens = EnsembleDetector()           # panela + trinca
    rem = DetectorRemendo(a.peso_remendo) if a.peso_remendo else DetectorRemendo()
    for d in sorted(p for p in a.dados.iterdir() if p.is_dir()):
        dst = a.out / f"{d.name}.npz"
        if dst.exists():
            continue
        imgs = sorted((d / "imagens").glob("*.jpg"))
        esperado = len(json.load(open(d / "anotacoes.json"))["quadros"])
        if len(imgs) < esperado:
            print(f"{d.name}: download incompleto ({len(imgs)}/{esperado}), pulando")
            continue
        res = {}
        for p in tqdm(imgs, desc=d.name):
            f = cv2.imread(str(p))
            e = ens(f)
            r = rem(f)
            if len(r):
                r[:, 0] = 2
            res[p.stem] = np.vstack([e.reshape(-1, 6), r.reshape(-1, 6)]).astype(np.float32)
        np.savez_compressed(dst, **res)
        print("->", dst)


if __name__ == "__main__":
    main()
