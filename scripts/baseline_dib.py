"""Baselines de detecção no pacote público final (imagens anonimizadas).

Usa as predições em cache (prediz.py) nas listas dib_val/dib_test, funde (WBF) e
grava no formato do evaluate.py do pacote; roda o evaluate.py para cada modelo.

    .venv/bin/python scripts/baseline_dib.py
Saída: runs/dib/baseline_det.txt
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ensemble import carrega, funde  # noqa: E402

PKG = ROOT / "data/dib/BR-RoadDefects-GoPro-v1"
N = "8000"
s, m, r = f"paper_det_{N}_y26s@1024", f"paper_det_{N}@1024", f"paper_rfdetr_{N}@704"
CFG = {"YOLO26s": [s], "YOLO26m": [m], "RF-DETR Medium": [r],
       "Ensemble (3 models + flip)": [s, m, r, s + "f", m + "f", r + "f"]}
out_txt = []
for nome, ms in CFG.items():
    for lista, sub in (("dib_test", "test"), ("dib_val", "val")):
        por = [carrega(x, lista) for x in ms]
        paths = sorted(por[0])
        P = [por[0].get(p) for p in paths] if len(ms) == 1 else funde(por, paths, None, 0.55, 0.02)
        d = ROOT / "runs/dib/preds" / nome.replace(" ", "_") / sub
        d.mkdir(parents=True, exist_ok=True)
        for p, x in zip(paths, P):
            with open(d / f"{Path(p).stem}.txt", "w") as f:
                for c, x1, y1, x2, y2, sc in x:
                    f.write(f"{int(c)} {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {x2-x1:.6f} {y2-y1:.6f} {sc:.5f}\n")
    base = ROOT / "runs/dib/preds" / nome.replace(" ", "_")
    res = subprocess.run([sys.executable, "-I", str(PKG / "evaluate.py"), "--labels", str(PKG / "labels/test"),
                          "--preds", str(base / "test"), "--val-labels", str(PKG / "labels/val"),
                          "--val-preds", str(base / "val")], capture_output=True, text=True).stdout
    out_txt.append(f"== {nome}\n{res}")
    print(out_txt[-1])
(ROOT / "runs/dib/baseline_det.txt").write_text("\n".join(out_txt))
