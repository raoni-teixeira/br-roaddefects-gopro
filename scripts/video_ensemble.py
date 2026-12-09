"""Detecção de panelas e remendos num vídeo inteiro, com rastreamento,
contagem e vídeo anotado.

    .venv_detr/bin/python scripts/video_ensemble.py --video videos_teste/Videoteca.mp4

Panela: ensemble yolo26s + yolo26m + RF-DETR (WBF, limiar 0,22).
Remendo: RF-DETR de remendo sozinho (melhor que o ensemble no teste; limiar 0,55).

Detecta a --fps quadros/s; o vídeo de saída tem ~30 quadros/s e mostra, entre
dois quadros detectados, as caixas do último. Um defeito é CONTADO quando o
seu track dura >= --min-dur s e passa com o centro pelo ROI. Para remendo
registra também o tempo em que a caixa toca a borda inferior (o remendo está
passando sob o veículo): com GPS, esse tempo x velocidade dá a extensão usada
na regra do recapeamento (> remendo_max_extensao_m fica fora do ICM).

Saída em runs/video/ensemble/<video>/:
    anotado.mp4               H.264
    deteccoes.csv             uma linha por caixa rastreada (coluna classe)
    panelas.csv, remendos.csv uma linha por defeito contado
    resumo.json
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import supervision as sv
import yaml
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from icm.ensemble_det import CONF_FUSAO, CONF_MEMBRO, EnsembleDetector  # noqa: E402

BRANCO, CIANO = (255, 255, 255), (255, 255, 0)
PESO_REMENDO = ROOT / "runs/rfdetr/rfdetr_m_remendo/checkpoint_best_total.pth"
CONF_REMENDO = 0.55  # melhor F1 de remendo no teste (P 0,89, R 0,86)


class DetectorRemendo:
    def __init__(self, peso=PESO_REMENDO):
        from rfdetr import RFDETRMedium
        self.m = RFDETRMedium(pretrain_weights=str(peso))
        try:
            self.m.optimize_for_inference()
        except Exception:
            pass

    def __call__(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        d = self.m.predict(Image.fromarray(frame_bgr[:, :, ::-1]), threshold=CONF_MEMBRO)
        if not len(d):
            return np.zeros((0, 6))
        return np.column_stack([d.class_id, d.xyxy / [w, h, w, h], d.confidence])


class Contador:
    """Rastreia e conta um tipo de defeito."""

    def __init__(self, nome, detector, conf, cor_roi, cor_fora, fps_det, min_dur, borda):
        self.nome, self.det, self.conf = nome, detector, conf
        self.cor_roi, self.cor_fora, self.borda = cor_roi, cor_fora, borda
        # o ByteTrack do supervision só cria track com score >= ativação + 0,1:
        # ativação = conf - 0,1 faz o track nascer exatamente em conf.
        # matching 0,9 = casa com IoU > 0,1 (objeto rápido perto da câmera).
        self.tracker = sv.ByteTrack(track_activation_threshold=max(conf - 0.1, 0.01),
                                    lost_track_buffer=int(fps_det), minimum_matching_threshold=0.9,
                                    frame_rate=int(round(fps_det)))
        self.min_hits = max(2, int(round(min_dur * fps_det)))
        self.hits, self.roi_visto, self.contados, self.borda_t = {}, {}, {}, {}
        self.linhas, self.atual = [], []

    def atualiza(self, frame, t, mask):
        h, w = frame.shape[:2]
        f = self.det(frame)
        f = f[f[:, 5] >= min(0.1, self.conf)] if len(f) else f  # faixa baixa: 2ª etapa do ByteTrack
        dets = sv.Detections(xyxy=(f[:, 1:5] * [w, h, w, h]).astype(np.float32),
                             confidence=f[:, 5].astype(np.float32),
                             class_id=np.zeros(len(f), int)) if len(f) else sv.Detections.empty()
        tr = self.tracker.update_with_detections(dets)
        self.atual = []
        for (x1, y1, x2, y2), conf, tid in zip(tr.xyxy, tr.confidence, tr.tracker_id):
            cx, cy = min(int((x1 + x2) / 2), w - 1), min(int((y1 + y2) / 2), h - 1)
            in_roi, tid = bool(mask[cy, cx]), int(tid)
            self.hits[tid] = self.hits.get(tid, 0) + 1
            self.roi_visto[tid] = self.roi_visto.get(tid, False) or in_roi
            if tid not in self.contados and self.hits[tid] >= self.min_hits and self.roi_visto[tid]:
                self.contados[tid] = t
            if y2 >= self.borda * h:  # passando sob o veículo
                ini, _ = self.borda_t.get(tid, (t, t))
                self.borda_t[tid] = (ini, t)
            self.atual.append((x1, y1, x2, y2, float(conf), tid, in_roi))
            self.linhas.append(dict(classe=self.nome, t=t, track=tid, conf=float(conf),
                                    in_roi=in_roi, x1=x1, y1=y1, x2=x2, y2=y2))

    def desenha(self, img):
        for x1, y1, x2, y2, conf, tid, in_roi in self.atual:
            cor = self.cor_roi if in_roi else self.cor_fora
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(img, p1, p2, cor, 2 if in_roi else 1, cv2.LINE_AA)
            txt = f"{self.nome} {conf:.2f} #{tid}" + (" *" if tid in self.contados else "")
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            y = max(th + 4, p1[1] - 3)
            cv2.rectangle(img, (p1[0], y - th - 4), (p1[0] + tw + 4, y + 2), cor, -1)
            cv2.putText(img, txt, (p1[0] + 2, y - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42, BRANCO, 1,
                        cv2.LINE_AA)

    def tabela(self):
        d = pd.DataFrame(self.linhas)
        out = []
        for tid, t0 in self.contados.items():
            s = d[d.track == tid]
            b0, b1 = self.borda_t.get(tid, (np.nan, np.nan))
            out.append(dict(track=tid, t_contada=t0, t_ini=s.t.min(), t_fim=s.t.max(),
                            conf_max=s.conf.max(), quadros=len(s), t_sob_veiculo_s=b1 - b0))
        return pd.DataFrame(out)


def mmss(t):
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def hud(img, t, contadores):
    txt = f"{mmss(t)}   contados na faixa: " + "   ".join(
        f"{c.nome}s {len(c.contados)}" for c in contadores)
    cv2.rectangle(img, (0, 0), (len(txt) * 9 + 16, 26), (0, 0, 0), -1)
    cv2.putText(img, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, BRANCO, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--config", default=ROOT / "configs/pipeline_videoteca.yaml")
    ap.add_argument("--fps", type=float, default=30,
                    help="quadros detectados por segundo (a 10 q/s a panela perto do carro anda "
                         "~2 m entre quadros e o rastreador não confirma o track)")
    ap.add_argument("--min-dur", type=float, default=0.2,
                    help="duração mínima do track (s) para contar o defeito")
    ap.add_argument("--fps-saida", type=float, default=30)
    ap.add_argument("--conf", type=float, default=CONF_FUSAO, help="limiar de panela (fusão)")
    ap.add_argument("--conf-remendo", type=float, default=CONF_REMENDO)
    ap.add_argument("--sem-remendo", action="store_true")
    ap.add_argument("--ate", type=float, default=0, help="só os primeiros N s (teste)")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    base = yaml.safe_load(open(ROOT / "configs/pipeline.yaml"))
    out = ROOT / "runs/video/ensemble" / a.video.stem
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(a.video))
    vfps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if a.ate:
        n = min(n, int(a.ate * vfps))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    det_stride = max(1, round(vfps / a.fps))
    out_stride = max(1, round(vfps / a.fps_saida))
    fps_det = vfps / det_stride
    roi_px = (np.array(cfg["roi"]) * [w, h]).astype(np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [roi_px], 1)

    borda = base.get("remendo_borda_inferior", 0.95)
    contadores = [Contador("panela", EnsembleDetector(classes=[0]), a.conf,
                           (40, 40, 230), (0, 150, 255), fps_det, a.min_dur, borda)]
    if not a.sem_remendo:
        contadores.append(Contador("remendo", DetectorRemendo(), a.conf_remendo,
                                   (200, 40, 200), (230, 160, 230), fps_det, a.min_dur, borda))

    tmp = out / "anotado_tmp.mp4"
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), vfps / out_stride, (w, h))
    for fi in tqdm(range(n), desc=a.video.name, unit="f", mininterval=5):
        if fi % det_stride and fi % out_stride:
            if not cap.grab():
                break
            continue
        ok, frame = cap.read()
        if not ok:
            break
        t = fi / vfps
        if fi % det_stride == 0:
            for c in contadores:
                c.atualiza(frame, t, mask)
        if fi % out_stride == 0:
            img = frame.copy()
            cv2.polylines(img, [roi_px], True, CIANO, 1, cv2.LINE_AA)
            for c in reversed(contadores):  # remendo por baixo, panela por cima
                c.desenha(img)
            hud(img, t, contadores)
            writer.write(img)
    writer.release()
    cap.release()

    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264", "-crf", "23",
                    "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(out / "anotado.mp4")], check=True)
    tmp.unlink()

    pd.DataFrame([l for c in contadores for l in c.linhas]).to_csv(out / "deteccoes.csv", index=False)
    resumo = {"video": a.video.name, "duracao_s": n / vfps, "fps_deteccao": fps_det,
              "min_dur_s": a.min_dur, "roi": cfg["roi"]}
    for c in contadores:
        c.tabela().to_csv(out / f"{c.nome}s.csv", index=False)
        resumo[f"{c.nome}s_contados_faixa"] = len(c.contados)
        resumo[f"conf_{c.nome}"] = c.conf
    resumo["modelos"] = {"panela": ["yolo26s", "yolo26m", "rfdetr_m"],
                         "remendo": [] if a.sem_remendo else ["rfdetr_m_remendo"]}
    json.dump(resumo, open(out / "resumo.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(resumo, ensure_ascii=False))
    print("->", out / "anotado.mp4")


if __name__ == "__main__":
    main()
