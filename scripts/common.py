from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_classes(cfg_path=None):
    return yaml.safe_load(open(cfg_path or ROOT / "configs/classes.yaml"))


def class_map(source, cfg_path=None):
    """Rótulo da fonte -> id unificado (None = descartar)."""
    cfg = load_classes(cfg_path)
    name_to_id = {v: k for k, v in cfg["names"].items()}
    return {k: (name_to_id[v] if v else None) for k, v in cfg["sources"][source].items()}


def write_yolo(path, objs, w, h):
    """objs: [(cls, x1, y1, x2, y2)] em pixels."""
    lines = []
    for c, x1, y1, x2, y2 in objs:
        x1, x2 = max(0, min(x1, x2)), min(w, max(x1, x2))
        y1, y2 = max(0, min(y1, y2)), min(h, max(y1, y2))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        lines.append(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                     f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""))


def write_yolo_seg(path, objs, w, h):
    """objs: [(cls, [x0, y0, x1, y1, ...])] em pixels -> formato YOLO-seg."""
    lines = []
    for c, pts in objs:
        xy = [min(max(v / (w if i % 2 == 0 else h), 0.0), 1.0) for i, v in enumerate(pts)]
        if len(xy) >= 6:
            lines.append(f"{c} " + " ".join(f"{v:.6f}" for v in xy))
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""))
