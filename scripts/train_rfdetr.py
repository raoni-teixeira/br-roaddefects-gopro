"""Treina o RF-DETR (Apache-2.0) no mesmo dataset do YOLO, para o ensemble.

Roda no venv separado:
    .venv_detr/bin/python scripts/train_rfdetr.py --tamanho medium --resolucao 704 --epocas 30
"""
import argparse
from pathlib import Path

import rfdetr

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", type=Path, default=ROOT / "data/rfdetr")
    ap.add_argument("--tamanho", default="medium", choices=["nano", "small", "medium", "large"])
    ap.add_argument("--resolucao", type=int, default=704, help="múltiplo de 32")
    ap.add_argument("--epocas", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--nome", default="rfdetr_m")
    ap.add_argument("--pesos", default=None, help="checkpoint inicial (ajuste fino)")
    a = ap.parse_args()

    kw = {"resolution": a.resolucao}
    if a.pesos:
        kw["pretrain_weights"] = a.pesos
    modelo = getattr(rfdetr, f"RFDETR{a.tamanho.capitalize()}")(**kw)
    modelo.train(
        dataset_dir=str(a.dados),
        output_dir=str(ROOT / "runs/rfdetr" / a.nome),
        epochs=a.epocas, batch_size=a.batch, grad_accum_steps=a.grad_accum,
        lr=1e-4, early_stopping=True, early_stopping_patience=8,
        num_workers=8,
    )


if __name__ == "__main__":
    main()
