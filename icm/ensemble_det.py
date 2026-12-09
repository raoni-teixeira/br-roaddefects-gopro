"""Detector em ensemble: YOLO26 s + YOLO26 m + RF-DETR, fundidos por WBF.

Melhor combinação no teste (panela, CVAT GoPro): AP50 0,816 / F1 0,783, contra
0,753 / 0,749 do melhor modelo isolado. Roda no .venv_detr (que tem
ultralytics, rfdetr e ensemble_boxes).
"""
from pathlib import Path

import numpy as np
from ensemble_boxes import weighted_boxes_fusion
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PESOS = {
    "y26s": ROOT / "runs/detect/icm_y26s/weights/best.pt",
    "y26m": ROOT / "runs/detect/icm_y26m/weights/best.pt",
    "rfdetr": ROOT / "runs/rfdetr/rfdetr_m/checkpoint_best_total.pth",
}
CONF_MEMBRO = 0.01   # baixo: a fusão precisa da cauda
CONF_FUSAO = 0.22    # melhor F1 de panela do ensemble no test_cvat


class EnsembleDetector:
    def __init__(self, pesos=PESOS, imgsz_yolo=1024, classes=None, iou_thr=0.55, skip=0.02):
        from rfdetr import RFDETRMedium
        from ultralytics import YOLO
        self.yolos = [YOLO(str(pesos["y26s"])), YOLO(str(pesos["y26m"]))]
        self.rf = RFDETRMedium(pretrain_weights=str(pesos["rfdetr"]))
        try:
            self.rf.optimize_for_inference()
        except Exception:
            pass
        self.imgsz = imgsz_yolo
        self.classes = classes  # ex. [0] = só panela
        self.iou_thr, self.skip = iou_thr, skip

    def membros(self, frame_bgr):
        """Lista (por modelo) de arrays (K,6): cls, x1, y1, x2, y2 normalizados, conf."""
        out = []
        for y in self.yolos:
            r = y.predict(frame_bgr, imgsz=self.imgsz, conf=CONF_MEMBRO, classes=self.classes,
                          verbose=False, max_det=100)[0]
            b = r.boxes
            out.append(np.column_stack([b.cls.cpu().numpy(), b.xyxyn.cpu().numpy(),
                                        b.conf.cpu().numpy()]))
        h, w = frame_bgr.shape[:2]
        d = self.rf.predict(Image.fromarray(frame_bgr[:, :, ::-1]), threshold=CONF_MEMBRO)
        a = np.column_stack([d.class_id, d.xyxy / [w, h, w, h], d.confidence]) if len(d) \
            else np.zeros((0, 6))
        if self.classes is not None and len(a):
            a = a[np.isin(a[:, 0], self.classes)]
        out.append(a)
        return out

    def __call__(self, frame_bgr):
        """Detecções fundidas (K,6) em coordenadas normalizadas."""
        ms = self.membros(frame_bgr)
        if not any(len(m) for m in ms):
            return np.zeros((0, 6))
        b, s, l = weighted_boxes_fusion(
            [np.clip(m[:, 1:5], 0, 1).tolist() for m in ms], [m[:, 5].tolist() for m in ms],
            [m[:, 0].tolist() for m in ms], iou_thr=self.iou_thr, skip_box_thr=self.skip,
            conf_type="avg")
        return np.column_stack([l, b, s])
