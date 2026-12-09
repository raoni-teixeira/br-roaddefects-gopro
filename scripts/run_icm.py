"""Calcula o ICM por segmento a partir de vídeos GoPro com GPS.

Exemplo:
    python scripts/run_icm.py --weights runs/detect/icm/weights/best.pt \
        --videos /videos/GX010123.MP4 /videos/GX020123.MP4 --name br364_km435

Passe os capítulos de uma mesma gravação em ordem. Saídas em runs/icm/<name>/:
    deteccoes.csv    todas as detecções (frame, tempo, posição, classe, track)
    panelas.csv/.geojson   uma linha por panela (track único)
    trincas.csv      % de trincamento por amostra (a cada crack_step_m)
    segmentos.csv/.geojson ICM por segmento de 1 km
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from icm import gopro  # noqa: E402
from icm.index import compute, load_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def roi_mask(roi, w, h):
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [(np.array(roi) * [w, h]).astype(np.int32)], 1)
    return m


def detect(videos, gps, model, cfg, save_every=0, out=None):
    """Roda detecção + tracking em todos os vídeos (em sequência)."""
    names = model.names
    conf_min = min(cfg["conf"].values())
    rows, t_off, frame_id = [], 0.0, 0
    crack_samples, next_crack = [], 0.0
    mask = None
    for vi, video in enumerate(videos):
        cap = cv2.VideoCapture(str(video))
        vfps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stride = max(1, round(vfps / cfg["fps"]))
        for fi in tqdm(range(n), desc=Path(video).name, unit="f"):
            if fi % stride:
                if not cap.grab():
                    break
                continue
            ok, frame = cap.read()
            if not ok:
                break
            t = t_off + fi / vfps
            if t < gps["t_global"].iloc[0] or t > gps["t_global"].iloc[-1]:
                continue  # sem GPS válido
            pos = gopro.interp(gps, t)
            speed = np.interp(t, gps["t_global"], gps["speed"])
            if speed < cfg["min_speed"]:
                continue
            h, w = frame.shape[:2]
            if mask is None:
                mask = roi_mask(cfg["roi"], w, h)
            r = model.track(frame, persist=True, conf=conf_min, imgsz=cfg["imgsz"],
                            tracker=cfg["tracker"], verbose=False)[0]
            boxes = r.boxes
            dets = []
            for b in range(len(boxes)):
                cls = names[int(boxes.cls[b])]
                conf = float(boxes.conf[b])
                if conf < cfg["conf"].get(cls, conf_min):
                    continue
                x1, y1, x2, y2 = boxes.xyxy[b].tolist()
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                in_roi = bool(mask[min(cy, h - 1), min(cx, w - 1)])
                tid = int(boxes.id[b]) if boxes.id is not None else -1
                dets.append((cls, conf, x1, y1, x2, y2, in_roi, tid))
                rows.append(dict(frame=frame_id, video=vi, t=t, lat=pos["lat"], lon=pos["lon"],
                                 dist=pos["dist"], cls=cls, conf=conf, track=tid, in_roi=in_roi,
                                 x1=x1, y1=y1, x2=x2, y2=y2))
            # amostra de trincamento a cada crack_step_m
            if pos["dist"] >= next_crack:
                cm = np.zeros_like(mask)
                for cls, _, x1, y1, x2, y2, _, _ in dets:
                    if cls == "trinca":
                        cm[int(y1):int(y2), int(x1):int(x2)] = 1
                pct = 100.0 * (cm & mask).sum() / mask.sum()
                crack_samples.append(dict(frame=frame_id, t=t, lat=pos["lat"], lon=pos["lon"],
                                          dist=pos["dist"], trinca_pct=pct))
                next_crack = pos["dist"] + cfg["crack_step_m"]
            if save_every and out and frame_id % save_every == 0:
                _save_preview(frame, dets, cfg["roi"], out / "frames" / f"{frame_id:07d}.jpg")
            frame_id += 1
        t_off += gopro._duration(video)
        cap.release()
    return pd.DataFrame(rows), pd.DataFrame(crack_samples)


def _save_preview(frame, dets, roi, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frame.shape[:2]
    img = frame.copy()
    cv2.polylines(img, [(np.array(roi) * [w, h]).astype(np.int32)], True, (255, 255, 0), 3)
    for cls, conf, x1, y1, x2, y2, in_roi, tid in dets:
        c = (0, 0, 255) if cls == "panela" else (0, 200, 0)
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), c, 3 if in_roi else 1)
        cv2.putText(img, f"{cls} {conf:.2f} #{tid}", (int(x1), int(y1) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, c, 2)
    cv2.imwrite(str(path), cv2.resize(img, (w // 2, h // 2)))


def potholes(det, min_hits):
    p = det[(det.cls == "panela") & (det.track >= 0)]
    if p.empty:
        return pd.DataFrame(columns=["track", "hits", "conf", "lat", "lon", "dist", "t"])
    hits = p.groupby("track").size().rename("hits")
    any_roi = p.groupby("track")["in_roi"].any()
    best = p.loc[p.groupby("track")["conf"].idxmax()].set_index("track")
    best = best.join(hits)
    keep = (best["hits"] >= min_hits) & any_roi.reindex(best.index)
    return best[keep].reset_index()[["track", "hits", "conf", "lat", "lon", "dist", "t", "frame"]]


def segments(gps, pots, cracks, seg_len, icm_cfg, km0=0.0, min_frac=0.5):
    total = gps["dist"].iloc[-1]
    rows, feats = [], []
    for s in range(int(np.ceil(total / seg_len))):
        a, b = s * seg_len, min((s + 1) * seg_len, total)
        length_km = (b - a) / 1000
        if length_km <= 0:
            continue
        n_pot = int(((pots["dist"] >= a) & (pots["dist"] < b)).sum()) if len(pots) else 0
        cs = cracks[(cracks["dist"] >= a) & (cracks["dist"] < b)] if len(cracks) else cracks
        crack = float(cs["trinca_pct"].mean()) if len(cs) else float("nan")
        pan_km = n_pot / length_km
        res = compute(pan_km, crack if not np.isnan(crack) else None, None, icm_cfg)
        seg = gps[(gps["dist"] >= a) & (gps["dist"] <= b)]
        row = dict(segmento=s, km_ini=km0 + a / 1000, km_fim=km0 + b / 1000,
                   extensao_m=b - a, panelas=n_pot, panelas_km=pan_km,
                   trincamento_pct=crack, amostras_trinca=len(cs),
                   completo=(b - a) >= min_frac * seg_len, **res)
        rows.append(row)
        coords = seg[["lon", "lat"]].to_numpy()[::max(1, len(seg) // 200)].tolist()
        feats.append({"type": "Feature", "properties": _jsonable(row),
                      "geometry": {"type": "LineString", "coordinates": coords}})
    return pd.DataFrame(rows), {"type": "FeatureCollection", "features": feats}


def _jsonable(d):
    return {k: (None if isinstance(v, float) and np.isnan(v) else
                v.item() if hasattr(v, "item") else v) for k, v in d.items()}


def points_geojson(df, props):
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": _jsonable({k: r[k] for k in props}),
         "geometry": {"type": "Point", "coordinates": [r["lon"], r["lat"]]}}
        for _, r in df.iterrows()]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True, type=Path)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--config", default=ROOT / "configs/pipeline.yaml")
    ap.add_argument("--icm-config", default=ROOT / "configs/icm.yaml")
    ap.add_argument("--km-inicial", type=float, default=0.0)
    ap.add_argument("--save-every", type=int, default=0,
                    help="salva 1 frame anotado a cada N processados (0 = não)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    icm_cfg = load_config(args.icm_config)
    out = ROOT / "runs/icm" / (args.name or args.videos[0].stem)
    out.mkdir(parents=True, exist_ok=True)

    print("lendo GPS...")
    gps = gopro.track(args.videos)
    print(f"{len(gps)} amostras GPS, {gps['dist'].iloc[-1] / 1000:.2f} km")
    gps.to_csv(out / "gps.csv", index=False)

    model = YOLO(args.weights)
    det, cracks = detect(args.videos, gps, model, cfg, args.save_every, out)
    det.to_csv(out / "deteccoes.csv", index=False)
    cracks.to_csv(out / "trincas.csv", index=False)

    pots = potholes(det, cfg["pothole_min_hits"]) if len(det) else potholes(
        pd.DataFrame(columns=["cls", "track"]), 1)
    pots.to_csv(out / "panelas.csv", index=False)
    json.dump(points_geojson(pots, ["track", "hits", "conf", "dist"]),
              open(out / "panelas.geojson", "w"))

    seg, geo = segments(gps, pots, cracks, icm_cfg["segment_length_m"], icm_cfg, args.km_inicial)
    seg.to_csv(out / "segmentos.csv", index=False)
    json.dump(geo, open(out / "segmentos.geojson", "w"), ensure_ascii=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(seg[["km_ini", "km_fim", "panelas", "trincamento_pct", "IP", "ICM",
                   "condicao", "condicao_IP"]].round(2).to_string(index=False))
    print("->", out)


if __name__ == "__main__":
    main()
