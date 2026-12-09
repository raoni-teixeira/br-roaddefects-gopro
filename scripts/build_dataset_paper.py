"""Base compacta do artigo, só com dados GoPro da concessão (data/raw/cvat140).

Não usa RDD2022, Mendeley nem os conjuntos do relatório do projeto: escolhe uma
combinação de quadros revisados (jobs em aceitação/validação) do download do
servidor 140 e divide POR GRAVAÇÃO (vídeo GoPro), para que quadros vizinhos
nunca fiquem em lados diferentes da divisão.

Duas tarefas:
  det  panela (0) e remendo (1), caixas (polígonos viram caixas). Só tasks em que
       buraco E remendo são rótulos da task (no projeto 89 só há trinca).
  seg  trinca (0), polígonos. Só quadros em que TODA trinca é polígono; fora o
       projeto 47, onde a trinca foi anotada com caixas.

Para a curva de aprendizado, o treino recebe subconjuntos aninhados
train_<N>.txt (o menor está contido no maior), sorteados com semente fixa.
Imagens quase iguais ao teste do ICM (data/excluir_sobreposicao.txt) ficam de fora.

    python scripts/build_dataset_paper.py
Saída: data/paper/{det,seg}/{images,labels,*.txt,dataset.yaml}, data/paper/divisao.json
"""
import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
JOB_OK = {"acceptance", "validation"}
PANELA = {"buraco", "buraco_desgaste", "buraco_menor_que_faixa", "buraco_trincamento"}
TRINCA = {"Trincas", "Couro de jacare"}
ALVO = {"train": 0.75, "val": 0.10, "test": 0.15}
TAMANHOS = [250, 500, 1000, 2000, 4000, 8000]
_EXCL = ROOT / "data/excluir_sobreposicao.txt"
EXCLUIR = {l.strip() for l in open(_EXCL) if l.strip()} if _EXCL.exists() else set()


def gravacao(nome):
    """Identificador da gravação de origem a partir do nome do quadro."""
    m = re.search(r"G[HX]\d\d(\d{4})", nome)          # GoPro: GX010549 -> vídeo 0549
    if m:
        return "v" + m.group(1)
    m = re.match(r"task_(\d+)_", nome)                 # task de origem no CVAT antigo
    if m:
        return "t" + m.group(1)
    return "h" + re.split(r"[_.]", nome)[0][:12]       # hash do vídeo (projeto 91)


def chave_quadro(nome):
    """Mesmo quadro de vídeo em projetos diferentes (ex.: 89 = 85 com CLAHE)."""
    m = re.search(r"(G[HX]\d{6}).*?frame_(\d+)", nome)
    return f"{m.group(1)}_{m.group(2)}" if m else nome


def caixa(f, w, h, cls):
    xs, ys = f["pontos"][0::2], f["pontos"][1::2]
    x1, x2 = max(0, min(xs)), min(w, max(xs))
    y1, y2 = max(0, min(ys)), min(h, max(ys))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def poligono(f, w, h):
    p = f["pontos"]
    if len(p) < 6:
        return None
    return "0 " + " ".join(f"{min(max(v / (w if i % 2 == 0 else h), 0), 1):.6f}" for i, v in enumerate(p))


def divide(por_grupo, semente):
    """Gravações -> split, aproximando ALVO em quadros e espalhando as panelas."""
    gs = sorted(por_grupo)
    random.Random(semente).shuffle(gs)
    gs.sort(key=lambda g: -por_grupo[g]["panela"])     # as com mais panela primeiro
    tot = {k: sum(v[k] for v in por_grupo.values()) for k in ("quadros", "panela")}
    tam = {s: Counter() for s in ALVO}
    split = {}
    for g in gs:
        k = "panela" if por_grupo[g]["panela"] else "quadros"
        s = max(ALVO, key=lambda s: (ALVO[s] * tot[k] - tam[s][k]) / ALVO[s])
        split[g] = s
        tam[s].update(por_grupo[g])
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw/cvat140")
    ap.add_argument("--inventario", type=Path, default=ROOT / "runs/inventario/140_RDT3.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data/paper")
    ap.add_argument("--semente", type=int, default=0)
    a = ap.parse_args()
    rotulos = {t["id"]: set(t["rotulos"]) for t in json.load(open(a.inventario))["tasks"]}

    itens = {}  # chave do quadro -> dict (o primeiro visto ganha; projetos em ordem)
    desc = Counter()
    for af in sorted(a.raw.glob("*/*/anotacoes.json")):
        A = json.load(open(af))
        rt = rotulos.get(A["task_id"], set())
        tem_det = bool(rt & PANELA) and "remendo" in rt
        # no projeto 47 a trinca foi anotada com caixas: não serve para segmentação
        tem_seg = bool(rt & TRINCA) and A["projeto_id"] != 47
        for q in A["quadros"]:
            if q["job"][1] not in JOB_OK:
                desc["job não revisado"] += 1
                continue
            img = af.parent / "imagens" / f"{q['quadro']:06d}.jpg"
            if not img.exists():
                desc["imagem ausente"] += 1
                continue
            if str(img) in EXCLUIR or str(img.relative_to(ROOT)) in EXCLUIR:
                desc["sobreposição com o teste do ICM"] += 1
                continue
            k = chave_quadro(q["nome"])
            if k in itens:
                desc["quadro repetido em outro projeto"] += 1
                it = itens[k]       # completa a tarefa que faltava (ex.: seg do 89)
            else:
                it = itens[k] = {"grupo": gravacao(q["nome"]), "det": None, "seg": None,
                                 "stem": f"p{A['projeto_id']}_t{A['task_id']}_{q['quadro']:06d}"}
            w, h = round(q["w0"] * q["escala"]), round(q["h0"] * q["escala"])
            fs = q["formas"]
            if tem_det and it["det"] is None:
                lin = [caixa(f, w, h, 0) for f in fs if f["classe"] in PANELA]
                lin += [caixa(f, w, h, 1) for f in fs if f["classe"] == "remendo"]
                it["det"] = (str(img), [l for l in lin if l])
            tr = [f for f in fs if f["classe"] in TRINCA]
            if tem_seg and it["seg"] is None and all(f["tipo"] == "polygon" for f in tr):
                it["seg"] = (str(img), [p for p in (poligono(f, w, h) for f in tr) if p])

    por_grupo = defaultdict(Counter)
    for it in itens.values():
        g = por_grupo[it["grupo"]]
        g["quadros"] += 1
        if it["det"]:
            g["panela"] += sum(l.startswith("0 ") for l in it["det"][1])
    split = divide(por_grupo, a.semente)

    resumo = {}
    for tarefa in ("det", "seg"):
        d = a.out / tarefa
        for sub in ("images", "labels"):
            (d / sub).mkdir(parents=True, exist_ok=True)
        listas = defaultdict(list)
        cont = defaultdict(Counter)
        for it in itens.values():
            if it[tarefa] is None:
                continue
            img, lin = it[tarefa]
            di, dl = d / "images" / f"{it['stem']}.jpg", d / "labels" / f"{it['stem']}.txt"
            if not di.exists():
                os.symlink(Path(img).resolve(), di)
            dl.write_text("\n".join(lin) + ("\n" if lin else ""))
            s = split[it["grupo"]]
            listas[s].append(str(di.absolute()))
            c = cont[s]
            c["imagens"] += 1
            c["gravacoes_" + it["grupo"]] = 1
            if tarefa == "det":
                c["panela"] += sum(l.startswith("0 ") for l in lin)
                c["remendo"] += sum(l.startswith("1 ") for l in lin)
            else:
                c["poligonos"] += len(lin)
            c["negativas"] += not lin
        for s in ALVO:
            listas[s].sort()
            (d / f"{s}.txt").write_text("\n".join(listas[s]) + "\n")
        ordem = listas["train"][:]
        random.Random(a.semente).shuffle(ordem)
        for n in TAMANHOS:
            if n < len(ordem):
                (d / f"train_{n}.txt").write_text("\n".join(sorted(ordem[:n])) + "\n")
        names = {0: "panela", 1: "remendo"} if tarefa == "det" else {0: "trinca"}
        yaml.safe_dump({"path": str(d.absolute()), "train": "train.txt", "val": "val.txt",
                        "test": "test.txt", "names": names}, open(d / "dataset.yaml", "w"),
                       allow_unicode=True, sort_keys=False)
        resumo[tarefa] = {}
        for s in ALVO:
            c = cont[s]
            r = {k: v for k, v in c.items() if not k.startswith("gravacoes_")}
            r["gravacoes"] = sum(k.startswith("gravacoes_") for k in c)
            resumo[tarefa][s] = r
            print(tarefa, s, r)
    print("descartes:", dict(desc))
    json.dump({"divisao": split, "resumo": resumo, "descartes": desc}, open(a.out / "divisao.json", "w"),
              indent=1)
    print("->", a.out)


if __name__ == "__main__":
    main()
