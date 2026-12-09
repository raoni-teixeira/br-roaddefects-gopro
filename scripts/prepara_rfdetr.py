"""Converte as listas do YOLO (data/yolo/*.txt) no layout de pastas que o
RF-DETR lê em formato YOLO: <saida>/{train,valid,test}/{images,labels} + data.yaml.

Imagens e labels viram symlinks; repetições do treino (cvat x3, mendeley x2)
viram links com sufixo _r<n>, então o RF-DETR vê o mesmo balanceamento que o YOLO.
"""
import argparse
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"train": "train.txt", "valid": "val.txt", "test": "test.txt"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", type=Path, default=ROOT / "data/yolo")
    ap.add_argument("--saida", type=Path, default=ROOT / "data/rfdetr")
    ap.add_argument("--treino", default=SPLITS["train"], help="lista de treino (ex. train_2000.txt)")
    ap.add_argument("--val", default=SPLITS["valid"], help="lista de validação")
    a = ap.parse_args()

    listas = {"train": a.treino, "valid": a.val, "test": SPLITS["test"]}
    for split, lista in listas.items():
        (a.saida / split / "images").mkdir(parents=True, exist_ok=True)
        (a.saida / split / "labels").mkdir(parents=True, exist_ok=True)
        vistos = {}
        for linha in open(a.yolo / lista):
            img = Path(linha.strip())
            if not linha.strip():
                continue
            # nome único: fonte + nome original (+ repetição)
            fonte = (img.parts[img.parts.index("interim") + 1] if "interim" in img.parts
                     else img.parent.parent.name)
            base = f"{fonte}__{img.stem}"
            n = vistos.get(base, 0)
            vistos[base] = n + 1
            nome = base + (f"_r{n}" if n else "")
            lbl = Path(str(img).replace("/images/", "/labels/")).with_suffix(".txt")
            for src, dst in ((img, a.saida / split / "images" / f"{nome}{img.suffix}"),
                             (lbl, a.saida / split / "labels" / f"{nome}.txt")):
                if not dst.exists() and src.exists():
                    os.symlink(src.resolve(), dst)
        print(split, sum(vistos.values()), "imagens")

    names = yaml.safe_load(open(a.yolo / "dataset.yaml"))["names"]
    yaml.safe_dump({"path": str(a.saida), "train": "train/images", "val": "valid/images",
                    "test": "test/images", "nc": len(names),
                    "names": [names[i] for i in sorted(names)]},
                   open(a.saida / "data.yaml", "w"), allow_unicode=True)
    print("->", a.saida / "data.yaml")


if __name__ == "__main__":
    main()
