"""Procura quadros de validação que sejam (quase) iguais a quadros de treino.

Hash perceptual de diferença (dHash 16x16 = 256 bits) em tons de cinza;
pares com distância de Hamming <= --limiar são suspeitos e vão para um
mosaico para conferência visual.

    python scripts/checa_sobreposicao.py
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]


def dhash(p, n=16):
    g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(g, (n + 1, n), interpolation=cv2.INTER_AREA)
    return np.packbits((g[:, 1:] > g[:, :-1]).ravel())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validacao", type=Path, default=ROOT / "data/validacao/validacao_pavimento")
    ap.add_argument("--treino", type=Path, nargs="+",
                    default=[ROOT / "data/interim/cvat/images", ROOT / "data/interim/remendo/images"])
    ap.add_argument("--limiar", type=int, default=30, help="bits diferentes (de 256)")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/validacao/sobreposicao.jpg")
    ap.add_argument("--lista", type=Path, default=None,
                    help="grava as imagens de TREINO a <= --limiar-lista bits de algum quadro de teste")
    ap.add_argument("--limiar-lista", type=int, default=45)
    a = ap.parse_args()

    tr = [p for d in a.treino for p in sorted(d.glob("*.jpg"))]
    va = sorted(a.validacao.glob("*/imagens/*.jpg"))
    H_tr = np.stack([dhash(p) for p in tqdm(tr, desc="treino")])
    H_va = np.stack([dhash(p) for p in tqdm(va, desc="validação")])
    bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)

    melhores = []
    perto_tr = np.full(len(H_tr), 999)             # menor distância de cada imagem de treino ao teste
    for i in tqdm(range(0, len(H_va), 256), desc="comparando"):
        x = np.bitwise_xor(H_va[i:i + 256, None, :], H_tr[None, :, :])
        dist = bits[x].sum(-1)                     # (lote, n_treino)
        perto_tr = np.minimum(perto_tr, dist.min(0))
        j = dist.argmin(1)
        melhores += [(int(dist[k, j[k]]), i + k, int(j[k])) for k in range(len(j))]
    melhores.sort()
    d = np.array([m[0] for m in melhores])
    print(f"{len(va)} quadros de validação x {len(tr)} de treino")
    print("distância mínima ao treino (bits de 256): p0 %d  p1 %d  p5 %d  p50 %d" %
          tuple(np.percentile(d, [0, 1, 5, 50])))
    susp = [m for m in melhores if m[0] <= a.limiar]
    print(f"suspeitos (<= {a.limiar} bits): {len(susp)}")
    tiles = []
    for dist, i, j in melhores[:8]:
        par = [cv2.resize(cv2.imread(str(p)), (480, 270)) for p in (va[i], tr[j])]
        cv2.putText(par[0], f"{dist} bits {va[i].parent.parent.name[-10:]}/{va[i].stem}", (6, 20), 0, 0.5, (0, 255, 255), 1)
        cv2.putText(par[1], tr[j].stem[:40], (6, 20), 0, 0.5, (0, 255, 255), 1)
        tiles.append(np.hstack(par))
    if a.lista:
        excl = [str(tr[j]) for j in np.where(perto_tr <= a.limiar_lista)[0]]
        a.lista.write_text("\n".join(excl) + "\n")
        print(f"{len(excl)} imagens de treino a <= {a.limiar_lista} bits do teste -> {a.lista}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), np.vstack(tiles))
    print("8 pares mais parecidos ->", a.out)


if __name__ == "__main__":
    main()
