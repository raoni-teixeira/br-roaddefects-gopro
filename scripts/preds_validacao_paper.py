"""Funde (WBF) as predições em cache do ensemble do artigo nos quadros do teste por
km (proj. 43) e grava no formato do avalia_icm_validacao.py.

Classes do artigo: 0 panela, 1 remendo -> formato da validação: 0 panela, 2 remendo.

    .venv/bin/python scripts/preds_validacao_paper.py --n 8000
Saída: runs/validacao/preds_paper/<task>.npz
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ensemble import carrega, funde  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default="8000")
    ap.add_argument("--lista", default="validacao_km")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/validacao/preds_paper")
    a = ap.parse_args()
    N = a.n
    ms = [f"paper_det_{N}_y26s@1024", f"paper_det_{N}@1024", f"paper_rfdetr_{N}@704"]
    ms += [m + "f" for m in ms]
    por = [carrega(m, a.lista) for m in ms]
    paths = sorted(por[0])
    P = funde(por, paths, None, 0.55, 0.02)
    tasks = defaultdict(dict)
    for p, d in zip(paths, P):
        d = d.astype(np.float32).reshape(-1, 6)
        d[d[:, 0] == 1, 0] = 2
        tasks[Path(p).parent.parent.name][Path(p).stem] = d
    a.out.mkdir(parents=True, exist_ok=True)
    for t, res in tasks.items():
        np.savez_compressed(a.out / f"{t}.npz", **res)
        print("->", a.out / f"{t}.npz", len(res))


if __name__ == "__main__":
    main()
