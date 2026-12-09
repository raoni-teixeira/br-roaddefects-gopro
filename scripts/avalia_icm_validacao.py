"""Compara o IP/ICM por km calculado pelo modelo com o calculado pela anotação.

Projeto 43 (validacao_pavimento): 1 quadro a cada 5 m. Para cada task:
  1. calibra a geometria (horizonte y_h e escala k) com os pares de caixas da
     anotação em quadros consecutivos (icm/faixa.py) — é só geometria da
     câmera, e vale igual para anotação e modelo;
  2. em cada quadro, a FAIXA DE CONTAGEM cobre exatamente os 5 m até o
     próximo quadro: panela/remendo contam se a borda inferior da caixa estiver
     nela; trinca soma área dentro dela, ponderada pela área de chão de cada
     pixel (proporcional a Z^3);
  3. agrega por km (200 quadros) e calcula níveis (Tabela 1A) e IP
     (Resolução nº 6/2025-DIR). O IC não é medido pelo modelo; com o mesmo IC
     nos dois lados, a diferença de ICM é 0,7 x a diferença de IP.

Contagem em duas versões: "faixa" (faixa do veículo, configs/validacao.yaml)
e "pista" (largura toda).

    python scripts/avalia_icm_validacao.py
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from matplotlib.path import Path as Poligono

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from icm.faixa import ajusta, faixa  # noqa: E402
from icm.index import compute, load_config  # noqa: E402

CLS_PRED = {0: "panela", 1: "trinca", 2: "remendo"}
NIVEIS = ["bom", "regular", "ruim", "pessimo"]
ESC = 4  # máscaras de trinca em 1/4 da resolução


def pares_gt(formas, rotulos):
    """Pares (y_base no quadro i, y_base no quadro i+1) do mesmo objeto."""
    por = {}
    for f in formas:
        if rotulos.get(f["classe"]) in ("panela", "remendo") and f["tipo"] == "rectangle":
            x1, y1, x2, y2 = f["pontos"]
            por.setdefault(f["quadro"], []).append(((x1 + x2) / 2, y2, x2 - x1))
    pares = []
    for q, bs in por.items():
        for cx, yb, wd in bs:
            c = [yb2 for cx2, yb2, wd2 in por.get(q + 1, [])
                 if yb2 > yb + 2 and abs(cx2 - cx) < 1.5 * max(wd, wd2) + 40]
            if len(c) == 1:
                pares.append((yb, c[0]))
    return np.array(pares).reshape(-1, 2)


def confirmado(c, x, y, anteriores, calib, w, d=5.0):
    """Há detecção da mesma classe no quadro anterior onde a geometria prevê?

    O objeto estava d metros mais longe: y_prev = y_h + k / (Z + d), e x se
    aproxima do ponto de fuga (assumido no centro da imagem) na mesma razão.
    """
    yh, k = calib["y_h"], calib["k"]
    z = k / max(y - yh, 1)
    y_prev = yh + k / (z + d)
    x_prev = w / 2 + (x - w / 2) * (y_prev - yh) / max(y - yh, 1)
    tol_y = max(12, 0.35 * (y - y_prev))
    for cc, xa, ya, _ in anteriores:
        if cc == c and abs(ya - y_prev) <= tol_y and abs(xa - x_prev) <= max(40, 0.15 * w * (y_prev - yh) / max(y - yh, 1)):
            return True
    return False


def peso_linhas(calib, h):
    """Área de chão por pixel em cada linha (relativa), 0 acima do horizonte."""
    y = (np.arange(h // ESC) + 0.5) * ESC
    z = np.where(y > calib["y_h"] + 1, calib["k"] / np.maximum(y - calib["y_h"], 1), 0)
    return z ** 3


def avalia_task(d, preds, cfg, calib_global, seg=None):
    A = json.load(open(d / "anotacoes.json"))
    w, h = A["tamanho"]
    rot = cfg["rotulos"]
    P = pares_gt(A["formas"], rot)
    calib = ajusta(P) if len(P) >= cfg["min_pares_calibracao"] else calib_global
    y_perto = cfg["y_perto"] * h
    y_longe, z_perto = faixa(calib, y_perto, cfg["espacamento_m"])
    faixa_v = Poligono(np.array(cfg["faixa_veiculo"]) * [w, h])

    # região da faixa do veículo dentro da faixa de contagem, em 1/ESC
    hm, wm = h // ESC, w // ESC
    regiao = np.zeros((hm, wm), np.uint8)
    cv2.fillPoly(regiao, [(np.array(cfg["faixa_veiculo"]) * [wm, hm]).astype(np.int32)], 1)
    regiao[: int(y_longe / ESC)] = 0
    regiao[int(y_perto / ESC):] = 0
    pesos = peso_linhas(calib, h)[:, None] * regiao
    area_reg = pesos.sum()

    gt_por_q = {}
    for f in A["formas"]:
        c = rot.get(f["classe"])
        if c:
            gt_por_q.setdefault(f["quadro"], []).append((c, f["tipo"], f["pontos"]))

    linhas, anteriores = [], []
    for q in range(len(A["quadros"])):
        reg = {"quadro": q}
        for fonte in ("gt", "modelo"):
            objs = []  # (classe, x_base, y_base, forma para trinca)
            if fonte == "gt":
                for c, tipo, p in gt_por_q.get(q, []):
                    xs, ys = np.array(p[0::2]), np.array(p[1::2])
                    objs.append((c, xs.mean() if tipo != "rectangle" else (xs[0] + xs[1]) / 2,
                                 ys.max(), (tipo, p)))
            else:
                for cl, x1, y1, x2, y2, s in preds.get(f"{q:04d}", np.zeros((0, 6))):
                    c = CLS_PRED[int(cl)]
                    if s >= cfg["conf"][c]:
                        objs.append((c, (x1 + x2) / 2 * w, y2 * h,
                                     ("rectangle", [x1 * w, y1 * h, x2 * w, y2 * h])))
            for c in ("panela", "remendo"):
                na = [(x, y) for cc, x, y, _ in objs if cc == c and y_longe <= y < y_perto]
                reg[f"{fonte}_{c}_pista"] = len(na)
                reg[f"{fonte}_{c}_faixa"] = int(sum(faixa_v.contains_point(p) for p in na))
                if fonte == "modelo":  # versão com confirmação no quadro anterior
                    nc = [p for p in na if confirmado(c, p[0], p[1], anteriores, calib, w)]
                    reg[f"modeloconf_{c}_pista"] = len(nc)
                    reg[f"modeloconf_{c}_faixa"] = int(sum(faixa_v.contains_point(p) for p in nc))
            if fonte == "modelo":
                anteriores_prox = objs
            m = np.zeros((hm, wm), np.uint8)
            for c, _, _, (tipo, p) in objs:
                if c != "trinca":
                    continue
                pts = (np.array(p).reshape(-1, 2) / ESC)
                if tipo == "rectangle":
                    cv2.rectangle(m, tuple(pts[0].astype(int)), tuple(pts[1].astype(int)), 1, -1)
                elif tipo == "polygon":
                    cv2.fillPoly(m, [pts.astype(np.int32)], 1)
                else:  # polilinha: traço fino
                    cv2.polylines(m, [pts.astype(np.int32)], False, 1, 2)
            reg[f"{fonte}_trinca_area"] = float((pesos * m).sum())
        if seg is not None:  # trinca pela segmentação
            ms = np.unpackbits(seg[f"{q:04d}"])[: hm * wm].reshape(hm, wm)
            reg["modelo_trinca_area"] = float((pesos * ms).sum())
        reg["modeloconf_trinca_area"] = reg["modelo_trinca_area"]
        anteriores = anteriores_prox
        linhas.append(reg)
    df = pd.DataFrame(linhas)
    df["area_regiao"] = area_reg
    info = {"task": d.name, "y_h": calib["y_h"], "k": calib["k"], "pares": len(P),
            "calib": "propria" if len(P) >= cfg["min_pares_calibracao"] else "conjunta",
            "faixa_px": [round(y_longe), round(y_perto)],
            "faixa_m": [round(z_perto, 1), round(z_perto + cfg["espacamento_m"], 1)]}
    return df, info


def por_km(df, task, cfg, icm_cfg):
    n = cfg["quadros_por_km"]
    out = []
    for i in range(0, len(df), n):
        s = df.iloc[i:i + n]
        if len(s) < cfg["km_minimo_quadros"]:
            continue
        esc = n / len(s)  # normaliza para 1 km
        r = {"task": task, "km": i // n, "quadros": len(s)}
        conf = cfg.get("confirmacao", {})
        for fonte in ("gt", "modelo", "modeloconf", "final"):
            for c in ("panela", "remendo"):
                for onde in ("faixa", "pista"):
                    src = fonte if fonte != "final" else ("modeloconf" if conf.get(c) else "modelo")
                    r[f"{fonte}_{c}_{onde}_km"] = s[f"{src}_{c}_{onde}"].sum() * esc
            src_t = "modelo" if fonte == "final" else fonte
            r[f"{fonte}_trinca_pct"] = 100 * s[f"{src_t}_trinca_area"].sum() / s.area_regiao.sum()
            if fonte != "gt" and r[f"{fonte}_trinca_pct"] < cfg.get("trinca_area_minima_pct", 0):
                r[f"{fonte}_trinca_pct"] = 0.0  # abaixo do ruído de fundo do modelo
            res = compute(r[f"{fonte}_panela_faixa_km"], r[f"{fonte}_trinca_pct"],
                          r[f"{fonte}_remendo_faixa_km"], cfg=icm_cfg)
            r[f"{fonte}_IP"] = res["IP"]
            r[f"{fonte}_cond_IP"] = res["condicao_IP"]
            for k in ("panelas", "remendos", "trincamento"):
                r[f"{fonte}_nivel_{k}"] = res[f"nivel_{k}"]
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", type=Path, default=ROOT / "data/validacao/validacao_pavimento")
    ap.add_argument("--preds", type=Path, default=ROOT / "runs/validacao/preds")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/validacao.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/validacao")
    ap.add_argument("--trinca-seg", type=Path, default=None,
                    help="pasta com máscaras de trinca (prediz_trinca_seg.py) no lugar das caixas")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    icm_cfg = load_config()

    tasks = sorted(p for p in a.dados.iterdir() if (p / "anotacoes.json").exists())
    P = np.vstack([pares_gt(json.load(open(t / "anotacoes.json"))["formas"], cfg["rotulos"])
                   for t in tasks])
    calib_global = ajusta(P)
    print("calibração conjunta:", {k: round(v, 2) if isinstance(v, float) else v
                                   for k, v in calib_global.items()})

    kms, infos, quadros = [], [], []
    for t in tasks:
        f = a.preds / f"{t.name}.npz"
        if not f.exists():
            print("sem predições:", t.name)
            continue
        preds = dict(np.load(f))
        seg = dict(np.load(a.trinca_seg / f"{t.name}.npz")) if a.trinca_seg else None
        df, info = avalia_task(t, preds, cfg, calib_global, seg)
        infos.append(info)
        df.insert(0, "task", t.name)
        quadros.append(df)
        kms += por_km(df, t.name, cfg, icm_cfg)
    print(pd.DataFrame(infos).to_string(index=False))
    K = pd.DataFrame(kms)
    a.out.mkdir(parents=True, exist_ok=True)
    K.to_csv(a.out / "icm_por_km.csv", index=False)
    pd.concat(quadros).to_csv(a.out / "por_quadro.csv", index=False)

    excl = {tuple(x) for x in cfg.get("km_sobreposicao", [])}
    K["grupo"] = ["dev" if t in cfg.get("tasks_dev", []) else
                  "sobreposicao" if (t, k) in excl else "teste_limpo" for t, k in zip(K.task, K.km)]
    K.to_csv(a.out / "icm_por_km.csv", index=False)
    print(K.grupo.value_counts().to_string())
    K = K[K.grupo == "teste_limpo"]
    print(f"\n{len(K)} km no TESTE LIMPO")
    for mod, nome in (("modelo", "MODELO (sem confirmação)"), ("modeloconf", "MODELO + confirmação em 2 quadros"),
                      ("final", "MODELO FINAL (confirmação só para panela; regra escolhida após ver o teste)")):
        relatorio(K, mod, nome)
    print("->", a.out / "icm_por_km.csv")


def relatorio(K, mod, nome):
    print(f"\n===== {nome} =====")
    for item, col in (("panelas", "panela_faixa_km"), ("remendos", "remendo_faixa_km"),
                      ("trincamento", "trinca_pct")):
        g, m = K[f"gt_{col}"], K[f"{mod}_{col}"]
        acerto = (K[f"gt_nivel_{item}"] == K[f"{mod}_nivel_{item}"]).mean()
        print(f"{item:12s} anotação média {g.mean():6.2f}  modelo média {m.mean():6.2f}  "
              f"erro abs. médio {np.abs(g - m).mean():6.2f}  correlação {g.corr(m):5.2f}  "
              f"nível igual em {acerto:.0%} dos km")
        print(pd.crosstab(K[f"gt_nivel_{item}"], K[f"{mod}_nivel_{item}"],
                          rownames=["anotação"], colnames=["modelo"]).reindex(
            index=NIVEIS, columns=NIVEIS, fill_value=0).to_string())
    dIP = K[f"{mod}_IP"] - K.gt_IP
    print(f"IP: anotação média {K.gt_IP.mean():.1f}  modelo média {K[f'{mod}_IP'].mean():.1f}  "
          f"erro abs. médio {dIP.abs().mean():.1f}  viés {dIP.mean():+.1f}  "
          f"(no ICM: x0,7 = {0.7 * dIP.abs().mean():.1f})")
    print(f"condição pelo IP igual em {(K.gt_cond_IP == K[f'{mod}_cond_IP']).mean():.0%} dos km")


if __name__ == "__main__":
    main()
