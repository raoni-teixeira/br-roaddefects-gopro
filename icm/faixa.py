"""Faixa de contagem para quadros espaçados por distância (ex.: 1 quadro / 5 m).

Com a pista plana e a câmera fixa, a linha y da imagem e a distância Z até a
câmera seguem  y - y_h = k / Z  (y_h = linha do horizonte, k = f * altura).
Um ponto da pista visto na linha y1 no quadro i aparece na linha y2 no quadro
i+1, com Z2 = Z1 - d. Casando pontos da pista entre quadros consecutivos,
estimamos y_h e k (por task, pois a montagem pode mudar entre levantamentos).

A faixa de contagem [y_longe, y_perto) cobre exatamente os d metros entre dois
quadros: cada ponto da pista passa por ela em um único quadro. Contar só o que
tem centro na faixa elimina a dupla contagem sem rastreador, e soma de área
dentro da faixa cobre a pista uma vez só.
"""
import cv2
import numpy as np


def pares_de_pontos(img_a, img_b, y_min=0.5, x_rel=(0.2, 0.8), n_feat=3000):
    """Pontos casados (ya, yb) da pista entre dois quadros consecutivos."""
    ga = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
    h, w = ga.shape
    mask = np.zeros_like(ga)
    mask[int(y_min * h):int(0.97 * h), int(x_rel[0] * w):int(x_rel[1] * w)] = 255
    orb = cv2.ORB_create(n_feat)
    ka, da = orb.detectAndCompute(ga, mask)
    kb, db = orb.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 20:
        return np.zeros((0, 2))
    m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    bons = [p[0] for p in m if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(bons) < 15:
        return np.zeros((0, 2))
    pa = np.float32([ka[x.queryIdx].pt for x in bons])
    pb = np.float32([kb[x.trainIdx].pt for x in bons])
    H, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 4.0)  # plano da pista
    if H is None:
        return np.zeros((0, 2))
    inl = inl.ravel().astype(bool)
    # o ponto tem de "descer" na imagem (o carro avançou)
    ok = inl & (pb[:, 1] > pa[:, 1] + 1)
    return np.column_stack([pa[ok, 1], pb[ok, 1]])


def ajusta(pares, d=5.0):
    """Estima (y_h, k) de  1/(y2-y_h) = 1/(y1-y_h) - d/k  por busca em y_h."""
    y1, y2 = pares[:, 0], pares[:, 1]
    melhor = None
    for yh in np.arange(0, min(y1.min(), y2.min()) - 1, 1.0):
        a, b = 1 / (y1 - yh), 1 / (y2 - yh)
        dk = np.median(a - b)            # = d / k
        if dk <= 0:
            continue
        res = np.median(np.abs((a - b) - dk) / dk)
        if melhor is None or res < melhor[0]:
            melhor = (res, yh, d / dk)
    if melhor is None:
        raise ValueError("não foi possível ajustar o horizonte")
    res, yh, k = melhor
    return {"y_h": float(yh), "k": float(k), "residuo_rel": float(res), "n_pares": int(len(y1))}


def faixa(calib, y_perto, d=5.0):
    """Linha y_longe tal que [y_longe, y_perto) cubra d metros de pista."""
    yh, k = calib["y_h"], calib["k"]
    z_perto = k / (y_perto - yh)
    return yh + k / (z_perto + d), z_perto


def distancia(calib, y):
    """Distância (m) até o ponto da pista na linha y."""
    return calib["k"] / (np.asarray(y, float) - calib["y_h"])
