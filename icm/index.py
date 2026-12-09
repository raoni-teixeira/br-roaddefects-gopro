"""Cálculo do ICM de rodovia pavimentada por segmento de 1 km.

DNIT, Resolução nº 6/2025-DIR, Anexo I. Parâmetros em configs/icm.yaml.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

# Tabela 1C — (eixo, bordo) -> nível da sinalização horizontal
_SINAL_HORIZONTAL = {
    ("ausente", "ausente"): "pessimo",
    ("ausente", "satisfatorio"): "ruim",
    ("ausente", "desgastado"): "ruim",
    ("desgastado", "ausente"): "ruim",
    ("desgastado", "desgastado"): "ruim",
    ("desgastado", "satisfatorio"): "regular",
    ("satisfatorio", "ausente"): "ruim",
    ("satisfatorio", "desgastado"): "regular",
    ("satisfatorio", "satisfatorio"): "bom",
}


def load_config(path=None):
    return yaml.safe_load(open(path or ROOT / "configs/icm.yaml"))


def sinalizacao_horizontal(eixo, bordo):
    """Nível pela Tabela 1C (condições: satisfatorio, desgastado, ausente)."""
    return _SINAL_HORIZONTAL[(eixo.lower(), bordo.lower())]


def nivel_quantidade(n, thr):
    """Panela/remendo por km (Tabela 1A)."""
    if n is None:
        return None
    if n <= 0:
        return "bom"
    if n <= thr["regular_ate"]:
        return "regular"
    if n <= thr["ruim_ate"]:
        return "ruim"
    return "pessimo"


def nivel_trincamento(pct, thr):
    """% de área trincada por km (Tabela 1A; 10% e 50% exatos sobem de nível)."""
    if pct is None:
        return None
    if pct <= 0:
        return "bom"
    if pct < thr["regular_abaixo_de"]:
        return "regular"
    if pct < thr["ruim_abaixo_de"]:
        return "ruim"
    return "pessimo"


def classify(icm, cfg):
    for upper, name in cfg["classification"]:
        if icm < float(upper):
            return name
    return cfg["classification"][-1][1]


def _niveis_ic(ic_levels, cfg):
    out = {}
    for k, v in ic_levels.items():
        if isinstance(v, dict):  # sinalização horizontal por eixo/bordo
            v = sinalizacao_horizontal(v["eixo"], v["bordo"])
        if v == "regular" and k in cfg.get("niveis_sem_regular", []):
            raise ValueError(f"{k} não tem nível 'regular' (Tabela 2B)")
        out[k] = v
    faltam = set(cfg["weights"]["ic"]) - set(out)
    if faltam:
        raise ValueError(f"ic_levels incompleto, faltam: {sorted(faltam)}")
    return out


def compute(panelas_km, trincamento_pct, remendos_km=None, cfg=None, ic_levels=None):
    """ICM de um segmento.

    panelas_km / remendos_km: quantidade por km (remendos=None -> não medido,
    entra como P=0 e o resultado é marcado como parcial).
    trincamento_pct: % da área do pavimento com trincas.
    ic_levels: níveis do IC do segmento; se None usa cfg["ic_levels"].
    """
    cfg = cfg or load_config()
    lv = cfg["level_values"]
    thr = cfg["thresholds"]
    w = cfg["weights"]

    niveis = {
        "panelas": nivel_quantidade(panelas_km, thr["panelas"]),
        "remendos": nivel_quantidade(remendos_km, thr["remendos"]),
        "trincamento": nivel_trincamento(trincamento_pct, thr["trincamento"]),
    }
    ip = sum(w["ip"][k] * (lv[v] if v else 0.0) for k, v in niveis.items())

    ic_levels = ic_levels if ic_levels is not None else cfg.get("ic_levels")
    nic = _niveis_ic(ic_levels, cfg) if ic_levels else {}
    ic = sum(w["ic"][k] * lv[v] for k, v in nic.items())
    icm = w["icm"]["ip"] * ip + w["icm"]["ic"] * ic

    return {
        **{f"nivel_{k}": v for k, v in niveis.items()},
        **{f"nivel_{k}": v for k, v in nic.items()},
        "IP": ip, "IC": ic if nic else None, "ICM": icm,
        "condicao": classify(icm, cfg),
        # sem IC o ICM fica limitado a 70; a condição só do pavimento usa as
        # mesmas faixas aplicadas ao IP
        "condicao_IP": classify(ip, cfg),
        "parcial": remendos_km is None or not nic,
    }
