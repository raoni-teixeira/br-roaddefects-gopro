"""Compara, nos 300 quadros da amostra de concordância, a anotadora cega e os modelos de referência.

Para cada classe (panela, remendo): F1/P/R contra a referência do pacote (IoU de caixa >= 0,5,
pareamento guloso por IoU, o mesmo de scripts/concordancia.py), com os modelos no limiar escolhido
na validação (runs/dib/baseline_det.txt). Também modelo contra a anotadora. IC 95 % por bootstrap
agrupado por gravação.

    .venv/bin/python scripts/concordancia_modelo.py
"""
import collections
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import concordancia as C  # noqa: E402

PRED = C.ROOT / "runs/dib/preds"
LIMIARES = {  # de runs/dib/baseline_det.txt (limiar de F1 máximo na validação)
    "YOLO26m": {"pothole": 0.384, "patch": 0.393},
    "Ensemble_(3_models_+_flip)": {"pothole": 0.184, "patch": 0.246},
}
CLS = {0: "pothole", 1: "patch"}


def le_pred(modelo, image_id, w, h):
    p = PRED / modelo / "test" / f"{image_id}.txt"
    out = collections.defaultdict(list)
    if p.exists():
        for ln in open(p):
            v = ln.split()
            if len(v) < 6 or int(v[0]) not in CLS:
                continue
            c, cx, cy, bw, bh, s = int(v[0]), *map(float, v[1:6])
            if s >= LIMIARES[modelo][CLS[c]]:
                out[CLS[c]].append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return out


def f1(linhas, a, b, c):
    tp = sum(l[(a, b)][c] for l in linhas)
    na, nb = sum(l[a][c] for l in linhas), sum(l[b][c] for l in linhas)
    # (F1, precisão de a, revocação de a), tomando b como referência
    return 2 * tp / (na + nb) if na + nb else float("nan"), tp / na if na else float("nan"), tp / nb if nb else float("nan")


def main():
    mapa = {r["cvat_nome"]: r for r in csv.DictReader(open(C.ROOT / "runs/dib/concordancia/mapa.csv"))}
    meta = {r["image_id"]: r for r in csv.DictReader(open(C.D / "metadata.csv"))}
    coco = json.load(open(C.D / "annotations/test_coco.json"))
    ref = collections.defaultdict(list)
    for an in coco["annotations"]:
        ref[an["image_id"]].append(an)
    nomes, lab, shapes = C.baixa_cvat()
    ann = collections.defaultdict(list)
    for s in shapes:
        ann[s["frame"]].append(s)

    fontes = ["ref", "humana"] + list(LIMIARES)
    linhas = []
    for f, nome in enumerate(nomes):
        m = mapa[nome]
        md = meta[m["image_id"]]
        w, h = int(md["width"]), int(md["height"])
        caixas = {"ref": collections.defaultdict(list), "humana": collections.defaultdict(list)}
        for an in ref[int(m["image_id"])]:
            c = C.MAPA_REF[an["category_id"]]
            x, y, bw, bh = an["bbox"]
            caixas["ref"][c].append([x, y, x + bw, y + bh])
        for s in ann.get(f, []):
            caixas["humana"][C.MAPA_CVAT[lab[s["label_id"]]]].append(C.caixa(s["type"], s["points"]))
        for mod in LIMIARES:
            caixas[mod] = le_pred(mod, m["image_id"], w, h)
        l = {"recording": m["recording"]}
        for a in fontes:
            l[a] = {c: len(caixas[a][c]) for c in ("pothole", "patch")}
        for a in fontes:
            for b in fontes:
                if a < b:
                    l[(a, b)] = l[(b, a)] = {c: C.pareia(caixas[a][c], caixas[b][c], 0.5) for c in ("pothole", "patch")}
        linhas.append(l)

    pares = [("humana", "ref")] + [(mod, "ref") for mod in LIMIARES] + [(mod, "humana") for mod in LIMIARES]
    por = collections.defaultdict(list)
    for l in linhas:
        por[l["recording"]].append(l)
    rng = random.Random(0)
    boots = [[l for g in (rng.choice(list(por)) for _ in por) for l in por[g]] for _ in range(2000)]
    res = {}
    print(f"{'comparação':45s} {'classe':8s}  F1 [IC95]            P      R")
    for a, b in pares:
        for c in ("pothole", "patch"):
            v = f1(linhas, a, b, c)
            bs = [f1(s, a, b, c)[0] for s in boots]
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            res[f"{a}_vs_{b}_{c}"] = {"F1": v[0], "P": v[1], "R": v[2], "ic95_F1": [lo, hi]}
            print(f"{a + ' vs ' + b:45s} {c:8s}  {v[0]:.3f} [{lo:.3f}, {hi:.3f}]  {v[1]:.3f}  {v[2]:.3f}")
    # diferença pareada humana - ensemble (contra a referência)
    ens = "Ensemble_(3_models_+_flip)"
    for c in ("pothole", "patch"):
        d = [f1(s, "humana", "ref", c)[0] - f1(s, ens, "ref", c)[0] for s in boots]
        dv = f1(linhas, "humana", "ref", c)[0] - f1(linhas, ens, "ref", c)[0]
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        res[f"dif_humana_menos_ensemble_{c}"] = {"valor": dv, "ic95": [lo, hi]}
        print(f"diferença humana − ensemble ({c}): {dv:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    json.dump(res, open(C.ROOT / "runs/dib/concordancia/concordancia_modelo.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
