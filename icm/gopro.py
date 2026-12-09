"""Leitura do GPS embutido (telemetria GPMF) nos MP4 da GoPro.

Suporta GPS5 (HERO5-HERO10) e GPS9 (HERO11+). Usa ffprobe/ffmpeg para obter a
trilha `gpmd` e o tempo de cada pacote; as amostras de GPS dentro de um pacote
são distribuídas uniformemente na duração do pacote.
"""
import json
import struct
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

# tipo GPMF -> (formato struct, tamanho)
_TYPES = {"b": "b", "B": "B", "c": "c", "s": "h", "S": "H", "l": "i", "L": "I",
          "f": "f", "d": "d", "j": "q", "J": "Q", "q": "i", "Q": "q"}


def _iter_klv(buf, off=0, end=None):
    end = len(buf) if end is None else end
    while off + 8 <= end:
        key = buf[off:off + 4].decode("latin1")
        typ = chr(buf[off + 4])
        size = buf[off + 5]
        rep = struct.unpack(">H", buf[off + 6:off + 8])[0]
        n = size * rep
        data_off = off + 8
        yield key, typ, size, rep, data_off
        off = data_off + ((n + 3) & ~3)


def _values(buf, typ, size, rep, off, complex_type=None):
    """Decodifica o payload como matriz (rep x campos)."""
    if typ == "?":
        fmt = ">" + "".join(_TYPES[t] for t in complex_type)
    else:
        f = _TYPES[typ]
        fmt = ">" + f * (size // struct.calcsize(f))
    step = struct.calcsize(fmt)
    return [struct.unpack_from(fmt, buf, off + i * step) for i in range(rep)]


def _parse_strm(buf, off, end):
    """Extrai GPS de um STRM. Retorna (array Nx>=5, fix, dop) ou None."""
    scal, ctype, fix, dop, gps = None, None, None, None, None
    for key, typ, size, rep, doff in _iter_klv(buf, off, end):
        if key == "SCAL":
            scal = np.array([v[0] for v in _values(buf, typ, size, rep, doff)], float) \
                if size <= 4 else np.array(_values(buf, typ, size, rep, doff)[0], float)
        elif key == "TYPE":
            ctype = buf[doff:doff + size * rep].decode("latin1").rstrip("\0")
        elif key == "GPSF":
            fix = _values(buf, typ, size, rep, doff)[0][0]
        elif key == "GPSP":
            dop = _values(buf, typ, size, rep, doff)[0][0] / 100.0
        elif key in ("GPS5", "GPS9"):
            raw = np.array(_values(buf, typ, size, rep, doff, ctype), float)
            gps = (key, raw)
    if gps is None:
        return None
    key, raw = gps
    if scal is not None:
        raw = raw / scal[:raw.shape[1]] if scal.size > 1 else raw / scal
    if key == "GPS9":  # lat lon alt s2d s3d days secs dop fix
        return raw[:, :5], raw[:, 8], raw[:, 7]
    n = len(raw)
    return raw, np.full(n, fix if fix is not None else 3), np.full(n, dop if dop else np.nan)


def _gpmd_stream(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "stream=index,codec_tag_string", "-of", "json", str(video)],
                         capture_output=True, check=True, text=True)
    for s in json.loads(out.stdout)["streams"]:
        if s.get("codec_tag_string") == "gpmd":
            return s["index"]
    raise ValueError(f"{video}: sem trilha GPMF (gpmd)")


def read_gps(video):
    """DataFrame com t (s desde o início do vídeo), lat, lon, alt, speed (m/s), fix, dop."""
    idx = _gpmd_stream(video)
    pk = subprocess.run(["ffprobe", "-v", "error", "-select_streams", str(idx),
                         "-show_entries", "packet=pts_time,duration_time,size",
                         "-of", "json", str(video)], capture_output=True, check=True, text=True)
    packets = json.loads(pk.stdout)["packets"]
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-map", f"0:{idx}",
                          "-c", "copy", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    rows, off = [], 0
    for p in packets:
        size = int(p["size"])
        buf = raw[off:off + size]
        off += size
        t0, dur = float(p["pts_time"]), float(p.get("duration_time") or 1.0)
        for key, typ, _, _, doff in _iter_klv(buf):
            if key != "DEVC":
                continue
            devc_end = doff + struct.unpack(">H", buf[doff - 2:doff])[0] * buf[doff - 3]
            for k2, _, _, _, soff in _iter_klv(buf, doff, devc_end):
                if k2 != "STRM":
                    continue
                strm_end = soff + struct.unpack(">H", buf[soff - 2:soff])[0] * buf[soff - 3]
                r = _parse_strm(buf, soff, strm_end)
                if r is None:
                    continue
                g, fix, dop = r
                ts = t0 + dur * np.arange(len(g)) / len(g)
                rows.append(np.column_stack([ts, g[:, :5], fix, dop]))
    if not rows:
        raise ValueError(f"{video}: nenhuma amostra de GPS encontrada")
    df = pd.DataFrame(np.vstack(rows), columns=["t", "lat", "lon", "alt", "speed", "speed3d", "fix", "dop"])
    return df.drop(columns="speed3d").sort_values("t").reset_index(drop=True)


def haversine(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def track(videos, min_fix=3, max_dop=5.0, max_speed=50.0, outlier_m=30.0):
    """GPS de vários capítulos (GH01xxxx, GH02xxxx...) concatenados.

    Remove amostras sem fix, com DOP alto ou saltos implausíveis, e adiciona
    `video` (índice), `dist` (m acumulados) e `t_global`.
    """
    parts, t_off = [], 0.0
    for i, v in enumerate(videos):
        g = read_gps(v)
        g["video"] = i
        g["t_global"] = g["t"] + t_off
        t_off += _duration(v)
        parts.append(g)
    g = pd.concat(parts, ignore_index=True)
    ok = (g["fix"] >= min_fix) & ~(g["dop"] > max_dop) & (g["lat"].abs() > 1e-6)
    g = g[ok].reset_index(drop=True)
    # outliers de posição (comuns logo após reaquisição do sinal)
    med_lat = g["lat"].rolling(9, center=True, min_periods=1).median()
    med_lon = g["lon"].rolling(9, center=True, min_periods=1).median()
    g = g[haversine(g["lat"], g["lon"], med_lat, med_lon) < outlier_m].reset_index(drop=True)
    # Distância pela integral da velocidade Doppler (a posição a 18 Hz tem
    # jitter de metros, que somado infla a distância). Em lacunas sem GPS usa
    # a distância em linha reta entre as amostras válidas.
    dt = g["t_global"].diff().fillna(0).to_numpy()
    v = g["speed"].clip(upper=max_speed).to_numpy()
    step = 0.5 * (v + np.roll(v, 1)) * dt
    gap = dt > 2.0
    hv = haversine(g["lat"].shift(), g["lon"].shift(), g["lat"], g["lon"]).fillna(0).to_numpy()
    step[gap] = np.minimum(hv[gap], max_speed * dt[gap])
    step[0] = 0
    g["dist"] = np.cumsum(step)
    return g


def _duration(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", str(video)], capture_output=True, check=True, text=True)
    return float(out.stdout.strip())


def interp(g, t_global):
    """Interpola lat, lon, dist no(s) instante(s) t_global."""
    t = g["t_global"].to_numpy()
    return {c: np.interp(t_global, t, g[c].to_numpy()) for c in ("lat", "lon", "dist")}


if __name__ == "__main__":
    import sys
    df = track([Path(p) for p in sys.argv[1:]])
    print(df.head(), "\n...", len(df), "amostras,", f"{df['dist'].iloc[-1]:.0f} m")
