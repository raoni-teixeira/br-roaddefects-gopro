"""Curva de aprendizado na base do artigo (data/paper): treina YOLO26m com
subconjuntos aninhados do treino e avalia sempre no mesmo teste.

Orçamento de treino ~150 mil imagens vistas (épocas = 150000/N, entre 25 e 100),
para que bases pequenas não fiquem subtreinadas nem as grandes levem dias.
A validação durante o treino usa 1000 imagens fixas da val (a val inteira custaria
mais que o treino nas bases pequenas).

    .venv/bin/python scripts/curva_aprendizado.py --tarefa det --n 500
    .venv/bin/python scripts/curva_aprendizado.py --tarefa seg --n todos
Saída: runs/paper/<tarefa>_<n>/ e uma linha em runs/paper/curva.jsonl
"""
import argparse
import json
import random
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
ORCAMENTO = 150_000
MODELO = {"det": "yolo26m.pt", "seg": "yolo26m-seg.pt"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tarefa", choices=["det", "seg"], required=True)
    ap.add_argument("--n", required=True, help="tamanho do treino (500, 1000, ...) ou 'todos'")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--modelo", default=None, help="pesos iniciais (padrão: yolo26m da tarefa)")
    ap.add_argument("--sufixo", default="", help="sufixo do nome do treino (ex. _y26s)")
    ap.add_argument("--semente", type=int, default=0, help="semente do treino (o subconjunto não muda)")
    a = ap.parse_args()

    d = ROOT / "data/paper" / a.tarefa
    treino = d / ("train.txt" if a.n == "todos" else f"train_{a.n}.txt")
    n = sum(1 for l in open(treino) if l.strip())
    val_p = d / "val_1000.txt"
    if not val_p.exists():
        v = [l.strip() for l in open(d / "val.txt") if l.strip()]
        random.Random(0).shuffle(v)
        val_p.write_text("\n".join(sorted(v[:1000])) + "\n")
    nome = f"{a.tarefa}_{a.n}{a.sufixo}" + (f"_s{a.semente}" if a.semente else "")
    out = ROOT / "runs/paper"
    names = yaml.safe_load(open(d / "dataset.yaml"))["names"]
    cfg = out / f"{nome}.yaml"
    out.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump({"path": str(d), "train": treino.name, "val": val_p.name, "test": "test.txt",
                    "names": names}, open(cfg, "w"), sort_keys=False)

    epocas = int(min(100, max(25, round(ORCAMENTO / n))))
    inicial = a.modelo or MODELO[a.tarefa]
    pesos = ROOT / "weights" / inicial
    model = YOLO(pesos if pesos.exists() else inicial)
    model.train(data=str(cfg), epochs=epocas, imgsz=a.imgsz, batch=a.batch,
                project=str(out), name=nome, exist_ok=True, patience=20, cos_lr=True,
                close_mosaic=10, fliplr=0.5, degrees=0.0, perspective=0.0, workers=8, seed=a.semente, deterministic=True)

    best = YOLO(out / nome / "weights/best.pt")
    m = best.val(data=str(cfg), split="test", imgsz=a.imgsz, batch=a.batch,
                 project=str(out), name=f"{nome}_teste", exist_ok=True, plots=False)
    r = m.seg if a.tarefa == "seg" else m.box
    linha = {"tarefa": a.tarefa, "modelo": inicial, "n": n, "epocas": epocas, "semente": a.semente,
             "mAP50": float(r.map50), "mAP50_95": float(r.map),
             "AP50_classe": {names[int(c)]: float(v) for c, v in zip(m.ap_class_index, r.ap50)},
             "P": float(r.mp), "R": float(r.mr)}
    if a.tarefa == "seg":
        linha["box_mAP50"] = float(m.box.map50)
    with open(out / "curva.jsonl", "a") as f:
        f.write(json.dumps(linha) + "\n")
    print(json.dumps(linha, ensure_ascii=False))


if __name__ == "__main__":
    main()
