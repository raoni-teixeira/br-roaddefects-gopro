"""Testes do cálculo do ICM contra a Resolução nº 6/2025-DIR, Anexo I.

    .venv/bin/python -m pytest tests/   (ou: .venv/bin/python tests/test_index.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from icm.index import compute, load_config, nivel_quantidade, nivel_trincamento  # noqa: E402

CFG = load_config()


def test_exemplo_da_norma_br365():
    # Item 4: sem panela; remendos "Ruim"; trincamento < 10%; roçada Bom;
    # sem drenagem (Bom); sinalização vertical e horizontal Péssimo.
    r = compute(0, 5.0, remendos_km=4, cfg=CFG, ic_levels={
        "rocada": "bom", "drenagem": "bom", "sinalizacao_vertical": "pessimo",
        "sinalizacao_horizontal": {"eixo": "ausente", "bordo": "ausente"}})
    assert r["IP"] == 20 and r["IC"] == 50 and round(r["ICM"], 6) == 29
    assert r["condicao"] == "Bom" and not r["parcial"]


def test_faixas_tabela_1a():
    t = CFG["thresholds"]
    assert [nivel_quantidade(n, t["panelas"]) for n in (0, 1, 2, 3, 5, 6)] == \
        ["bom", "regular", "regular", "ruim", "ruim", "pessimo"]
    # 10% e 50% exatos já pertencem ao nível de cima
    assert [nivel_trincamento(p, t["trincamento"]) for p in (0, 9.9, 10, 49.9, 50)] == \
        ["bom", "regular", "ruim", "ruim", "pessimo"]


def test_rocada_nao_tem_regular():
    try:
        compute(0, 0, 0, cfg=CFG, ic_levels={"rocada": "regular", "drenagem": "bom",
                                              "sinalizacao_vertical": "bom",
                                              "sinalizacao_horizontal": "bom"})
    except ValueError:
        return
    raise AssertionError("roçada 'regular' deveria ser recusada")


def test_sem_ic_e_parcial():
    r = compute(7, 60, remendos_km=7, cfg=CFG)
    assert r["IP"] == 100 and r["IC"] is None and r["ICM"] == 70 and r["parcial"]
    assert r["condicao_IP"] == "Péssimo"


if __name__ == "__main__":
    for nome, f in list(globals().items()):
        if nome.startswith("test_"):
            f()
            print("ok", nome)
