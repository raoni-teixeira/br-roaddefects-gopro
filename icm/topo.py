"""Retificação da pista para vista de cima (inverse perspective mapping).

Por enquanto usa um trapézio genérico em coordenadas normalizadas, sem
calibração métrica: a escala (mm/px) varia com a montagem da câmera. A
calibração por montagem (largura da faixa, tracejado) substitui `TRAPEZIO`
quando houver vídeos com montagem conhecida.
"""
import cv2
import numpy as np

# pista de y=0.55 a 0.93 do quadro; topo x 0.30-0.70, base 0.0-1.0
TRAPEZIO = ((0.30, 0.55), (0.70, 0.55), (1.0, 0.93), (0.0, 0.93))
SAIDA = (1536, 2048)  # largura, altura da vista de cima (px)


def homografia(w, h, trapezio=TRAPEZIO, saida=SAIDA):
    src = (np.float32(trapezio) * [w, h]).astype(np.float32)
    W, H = saida
    dst = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    return cv2.getPerspectiveTransform(src, dst)


def vista_de_cima(img, trapezio=TRAPEZIO, saida=SAIDA):
    """Retorna (imagem retificada, homografia quadro->topo)."""
    h, w = img.shape[:2]
    M = homografia(w, h, trapezio, saida)
    return cv2.warpPerspective(img, M, saida, flags=cv2.INTER_AREA), M
