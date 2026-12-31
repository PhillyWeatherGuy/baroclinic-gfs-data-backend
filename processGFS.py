import os
import shutil
import datetime
import glob
import json
import math
import sys
import re
import time
import threading
import contextlib
import functools
import concurrent.futures
import numpy as np
import xarray as xr
import cv2
import requests
import rioxarray
from rasterio.enums import Resampling
import boto3
import contourpy
import gzip
import struct
import diagnostics as diag

os.environ["GDAL_NUM_THREADS"] = "ALL_CPUS"
os.environ.setdefault("TQDM_DISABLE", "1")
sys.stdout.reconfigure(line_buffering=True)

# GFS 0.25 degree: 3-hourly to 144h, then 6-hourly to 384h for ALL runs (00/06/12/18z).
FORECAST_STEPS = list(range(0, 145, 3)) + list(range(150, 385, 6))

# =============================================================
# ⚙️ MANUAL RUN CONFIGURATION (Leave as None for automatic latest)
# =============================================================
TARGET_DATE = None  # Format: "YYYYMMDD" or None (e.g. "20261231")
TARGET_RUN  = None  # Format: "00", "06", "12", "18" (or "18z") or None
# =============================================================

# Wait up to 10 minutes per missing forecast hour while a run is still disseminating.
STEP_WAIT_TIMEOUT_SEC = int(os.environ.get("STEP_WAIT_TIMEOUT_SEC", "600"))
STEP_POLL_INTERVAL_SEC = int(os.environ.get("STEP_POLL_INTERVAL_SEC", "15"))

MAX_TEXTURE_SIZE = 4096
MAX_CONCURRENT_WORKERS = int(os.environ.get("MAX_WORKERS", "12"))
GZIP_LEVEL = 6
GZIP_THREADS = 4
MAX_CONCURRENT_PARAMS = 2

# ===========================================================================
# 🌟 PRIORITY ORDER BOX — Pick which parameter PAIRS run & go live first!
# Any parameters in config/parametersGFS.json not listed here run right after.
# ===========================================================================
PRIORITY_PARAM_PAIRS = [
    ["2t", "prate"],
    ["pva", "z500_anom"],
    ["asnow", "tp"],
    ["w250", "w500"],
    ["t925", "t850"],
    ["pwat", "t50_anom"],
]

CLIM_HF_REPO = "PhillyWeatherGuy/baroclinic-climatology"
CLIM_CACHE_DIR = os.path.join("/tmp", "baroclinic_clim_cache")
_CLIM_LOCK = threading.Lock()
CLIMATOLOGY_CACHE = {}

_IDX_LOCK = threading.Lock()
_IDX_CACHE = {}

CONFIG_FILE_PATH = os.path.join("config", "parametersGFS.json")
CONTOUR_COORD_SCALE = 1000
CONTOUR_FORMAT = "CTV2"
INT16_MAX = 32767

TIMINGS = {}
_T_LOCK = threading.Lock()


class StepNotAvailableError(Exception):
    """Raised when a forecast-hour .idx file is not published on AWS S3 yet (HTTP 404)."""


@contextlib.contextmanager
def tm(key):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        dt = time.perf_counter() - t0
        with _T_LOCK:
            t = TIMINGS.setdefault(key, [0.0, 0])
            t[0] += dt
            t[1] += 1


def timed(key):
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **k):
            with tm(key):
                return fn(*a, **k)
        return wrapper
    return deco


def _gzip_to_file(path, raw_bytes):
    with open(path, "wb") as f:
        f.write(gzip.compress(raw_bytes, compresslevel=GZIP_LEVEL))


def _print_timing(pid, phases, total):
    ph = " | ".join(f"{k} {v:.1f}s" for k, v in phases.items())
    work = " | ".join(f"{k} {v[0]:.1f}s/{v[1]}x" for k, v in sorted(TIMINGS.items()))
    print(f"⏱️ [{pid}] total {total:.1f}s || phases: {ph} || thread-summed: {work}", flush=True)


def load_parameter_config(param_key="2t"):
    if os.path.exists(CONFIG_FILE_PATH):
        with open(CONFIG_FILE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            params = data.get("parameters", {})
            if param_key in params:
                return params[param_key]
    raise FileNotFoundError(f"Parameter '{param_key}' not found in {CONFIG_FILE_PATH}")


def resolve_run_cycle(custom_run=None, custom_date=None):
    chosen_r = custom_run if custom_run is not None else TARGET_RUN
    chosen_d = custom_date if custom_date is not None else TARGET_DATE

    now_utc = datetime.datetime.now(datetime.timezone.utc)
    current_hour = now_utc.hour

    if chosen_r is not None:
        run_str = str(chosen_r).lower().replace("z", "").zfill(2)
        if chosen_d is not None:
            return run_str, str(chosen_d)
        if int(run_str) > current_hour:
            return run_str, (now_utc - datetime.timedelta(days=1)).strftime("%Y%m%d")
        return run_str, now_utc.strftime("%Y%m%d")

    # Matches AIFS cron schedule: 04:30, 10:30, 16:30, 22:30 UTC (12:30/6:30 EDT)
    if current_hour >= 22:
        return "18", now_utc.strftime("%Y%m%d")
    elif current_hour >= 16:
        return "12", now_utc.strftime("%Y%m%d")
    elif current_hour >= 10:
        return "06", now_utc.strftime("%Y%m%d")
    elif current_hour >= 4:
        return "00", now_utc.strftime("%Y%m%d")
    else:
        return "18", (now_utc - datetime.timedelta(days=1)).strftime("%Y%m%d")


# ---------------------------------------------------------------------------
# Contours: vectorized extraction + CTV2 binary packing
# ---------------------------------------------------------------------------

def _pack_level(cont_gen, level):
    pts_list, off_list = cont_gen.lines(level)
    pts, off = pts_list[0], off_list[0]
    if pts is None or off is None or len(off) < 2:
        return None

    off = off.astype(np.intp)
    lens = np.diff(off)
    starts = off[:-1]

    x = np.minimum(pts[:, 0], 180.0)
    seam = (np.maximum.reduceat(x, starts) < -179.99) | (np.minimum.reduceat(x, starts) > 179.99)

    q = np.empty((len(pts), 2), dtype=np.int32)
    q[:, 0] = np.rint(x * CONTOUR_COORD_SCALE)
    q[:, 1] = np.rint(pts[:, 1] * CONTOUR_COORD_SCALE)

    keep_line = ~seam
    if not keep_line.all():
        q = q[np.repeat(keep_line, lens)]
        lens = lens[keep_line]
    if len(lens) == 0:
        return None

    n = len(q)
    is_start = np.zeros(n, dtype=bool)
    is_start[np.cumsum(lens) - lens] = True

    if n > 1:
        is_start[1:] |= (np.abs(np.diff(q, axis=0)) > INT16_MAX).any(axis=1)

    seg_starts = np.flatnonzero(is_start)
    seg_lens = np.diff(np.append(seg_starts, n))

    keep_seg = seg_lens >= 2
    if not keep_seg.all():
        q = q[np.repeat(keep_seg, seg_lens)]
        seg_lens = seg_lens[keep_seg]
        seg_starts = np.cumsum(seg_lens) - seg_lens
        if len(seg_lens) == 0:
            return None
        is_start = np.zeros(len(q), dtype=bool)
        is_start[seg_starts] = True

    deltas = np.diff(q, axis=0)
    inner = ~is_start[1:]
    dx = deltas[inner, 0].astype("<i2")
    dy = deltas[inner, 1].astype("<i2")

    return b"".join((
        struct.pack("<I", len(seg_lens)),
        seg_lens.astype("<u4").tobytes(),
        q[seg_starts, 0].astype("<i4").tobytes(),
        q[seg_starts, 1].astype("<i4").tobytes(),
        dx.tobytes(),
        dy.tobytes(),
    ))


def _level_style(level, contours_config):
    name = str(level)
    unit = None
    for c_def in contours_config:
        if c_def.get("dynamic") and c_def.get("unit") in {"dam", "mb", "hPa"}:
            unit = c_def.get("unit")
            name = str(int(level)) if float(level).is_integer() else str(level)
            break

    match = next(
        (c for c in contours_config if c.get("dynamic") or c.get("target") == level),
        {},
    )
    return {
        "name": name,
        "unit": unit or match.get("unit", ""),
        "color": match.get("color", "#000000"),
        "width": match.get("width", 1.6),
        "opacity": match.get("opacity", 0.9),
    }


@timed("contour_math")
def extract_contour_levels(raw_arr_k, contours_config=None, contour_settings=None):
    if not contours_config:
        return []

    try:
        contour_settings = contour_settings or {}
        coarsen_stride = max(1, int(contour_settings.get("coarsen_stride", 1)))
        blur_kernel = tuple(contour_settings.get("blur_kernel", (5, 5)))
        blur_sigma = float(contour_settings.get("blur_sigma", 1.2))

        working_arr = raw_arr_k.astype(np.float32)
        if coarsen_stride > 1:
            working_arr = cv2.resize(
                working_arr,
                (max(1, working_arr.shape[1] // coarsen_stride), max(1, working_arr.shape[0] // coarsen_stride)),
                interpolation=cv2.INTER_AREA,
            )

        frame_h, frame_w = working_arr.shape
        smoothed = cv2.GaussianBlur(working_arr, blur_kernel, blur_sigma)
        smoothed_flipped = np.flipud(smoothed)
        smoothed_cyclic = np.hstack([smoothed_flipped, smoothed_flipped[:, :1]])

        lon_step = 360.0 / frame_w
        lons = np.linspace(-180.0, 180.0 + lon_step, frame_w + 1)
        lats = np.linspace(-90.0, 90.0, frame_h)
        cont_gen = contourpy.contour_generator(
            x=lons, y=lats, z=smoothed_cyclic,
            line_type=contourpy.LineType.ChunkCombinedOffset,
        )

        interval = 6.0
        explicit_levels = []

        for c_def in contours_config:
            if c_def.get("dynamic"):
                interval = float(c_def.get("interval", 6.0))
                valid_mask = np.isfinite(working_arr) & (working_arr > 0)
                if not np.any(valid_mask):
                    explicit_levels = []
                    break

                valid_values = working_arr[valid_mask]
                data_min = float(np.nanmin(valid_values))
                data_max = float(np.nanmax(valid_values))
                if np.isfinite(data_min) and np.isfinite(data_max) and data_max > data_min:
                    if "start" in c_def:
                        min_start = float(c_def["start"])
                        if data_max >= min_start:
                            end = math.floor(data_max / interval) * interval + (interval * 0.5)
                            explicit_levels = [float(v) for v in np.arange(min_start, end, interval) if v <= data_max]
                    else:
                        start = math.ceil(data_min / interval) * interval
                        end = math.floor(data_max / interval) * interval
                        explicit_levels = [float(v) for v in np.arange(start, end + (interval * 0.5), interval)]
                break
            if "target" in c_def:
                explicit_levels.append(float(c_def["target"]))

        if not explicit_levels:
            return []

        levels = []
        for target_val in sorted(set(explicit_levels)):
            payload = _pack_level(cont_gen, target_val)
            if payload is not None:
                levels.append({"props": _level_style(target_val, contours_config), "payload": payload})

        return levels
    except Exception as e:
        print(f"  ❌ Contour extraction exception: {e}")
        return []


@timed("pack")
def pack_step(levels):
    return {
        "blob": b"".join(l["payload"] for l in levels),
        "props": [l["props"] for l in levels],
    }


def assemble_contour_file(steps):
    parts = [CONTOUR_FORMAT.encode("ascii"), struct.pack("<I", len(steps))]
    for step in sorted(steps):
        entry = steps[step]
        parts.append(struct.pack("<III", int(step), len(entry["props"]), len(entry["blob"])))
        parts.append(entry["blob"])
    return b"".join(parts)


# ---------------------------------------------------------------------------
# Normalization & HF ERA5 Valid-Time Climatology (All 20 Anomaly Baselines)
# ---------------------------------------------------------------------------

def normalize_array(raw_arr, param_config):
    scaling = param_config.get("scaling", {})
    mode = scaling.get("mode", "linear")

    if mode == "piecewise" and "val_points" in scaling and "byte_points" in scaling:
        multiplier = scaling.get("unit_multiplier", 1.0)
        v = np.nan_to_num(raw_arr, nan=0.0) * multiplier
        val_pts = scaling["val_points"]
        byte_pts = scaling["byte_points"]
        return np.interp(v, val_pts, byte_pts).astype(np.uint8)
    else:
        min_v = scaling.get("min_val", param_config.get("min_val", 0.0))
        max_v = scaling.get("max_val", param_config.get("max_val", 255.0))
        multiplier = scaling.get("unit_multiplier", 1.0)

        arr = np.array(raw_arr, dtype=np.float32, copy=True)
        if multiplier != 1.0:
            arr *= multiplier
        np.nan_to_num(arr, copy=False, nan=min_v)
        np.clip(arr, min_v, max_v, out=arr)
        arr -= min_v
        arr /= (max_v - min_v)
        arr *= 255.0
        return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def _load_clim_month_npz(clim_key, month):
    cache_key = f"npz_{clim_key}_{month:02d}"
    with _CLIM_LOCK:
        if cache_key in CLIMATOLOGY_CACHE:
            return CLIMATOLOGY_CACHE[cache_key]

        os.makedirs(CLIM_CACHE_DIR, exist_ok=True)
        fname = f"era5_{clim_key}_clim_{month:02d}.npz"
        local_path = os.path.join(CLIM_CACHE_DIR, fname)

        if not os.path.exists(local_path):
            from huggingface_hub import hf_hub_download
            local_path = hf_hub_download(
                repo_id=CLIM_HF_REPO,
                filename=fname,
                repo_type="dataset",
                local_dir=CLIM_CACHE_DIR,
            )

        with np.load(local_path) as zf:
            arr_data = zf["data"].astype(np.float32)
            if arr_data.ndim == 4 and arr_data.shape[0] <= 8 and arr_data.shape[1] >= 28:
                arr_data = np.transpose(arr_data, (1, 0, 2, 3))
            entry = {
                "data": arr_data,
                "doys": zf["doys"].astype(np.int32),
                "hours": zf["hours"].astype(np.int32),
            }
        CLIMATOLOGY_CACHE[cache_key] = entry
        print(f"  📖 Loaded HF climatology: {fname}")
        return entry


def _sample_clim_at_dt(clim_key, dt_utc, target_shape=(721, 1440)):
    leap_doy = datetime.date(2020, dt_utc.month, dt_utc.day).timetuple().tm_yday
    entry = _load_clim_month_npz(clim_key, dt_utc.month)
    data = entry["data"]
    doys = entry["doys"]
    hours = entry["hours"]

    d_matches = np.where(doys == leap_doy)[0]
    d_idx = int(d_matches[0]) if len(d_matches) > 0 else 0

    if data.ndim == 3:
        grid = data[d_idx]
    elif data.ndim == 4 and len(hours) <= 1:
        grid = data[d_idx, (dt_utc.hour // 6) % data.shape[1]]
    else:
        hr = dt_utc.hour
        h_idx = int(np.argmin(np.abs(hours - hr)))
        if hours[h_idx] == hr:
            grid = data[d_idx, h_idx]
        else:
            h0 = (hr // 6) * 6
            h1_dt = dt_utc + datetime.timedelta(hours=(h0 + 6 - hr))
            h0_idx = int(np.where(hours == h0)[0][0])
            g0 = data[d_idx, h0_idx]

            next_doy = datetime.date(2020, h1_dt.month, h1_dt.day).timetuple().tm_yday
            next_entry = _load_clim_month_npz(clim_key, h1_dt.month)
            nd_matches = np.where(next_entry["doys"] == next_doy)[0]
            nd_idx = int(nd_matches[0]) if len(nd_matches) > 0 else 0
            h1_idx = int(np.where(next_entry["hours"] == h1_dt.hour)[0][0])
            g1 = next_entry["data"][nd_idx, h1_idx]

            w = (hr - h0) / 6.0
            grid = (1.0 - w) * g0 + w * g1

    if grid.shape != target_shape:
        grid = cv2.resize(grid, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR)
    return grid.astype(np.float32)


def get_climatology_grid(clim_key, target_date=None, chosen_run=0, step=0, target_shape=(721, 1440)):
    if target_date and len(str(target_date)) >= 8:
        td = str(target_date)
        init_dt = datetime.datetime(
            int(td[:4]), int(td[4:6]), int(td[6:8]), int(chosen_run), 0, tzinfo=datetime.timezone.utc
        )
    else:
        init_dt = datetime.datetime.now(datetime.timezone.utc).replace(minute=0, second=0, microsecond=0)

    valid_dt = init_dt + datetime.timedelta(hours=int(step))
    return _sample_clim_at_dt(clim_key, valid_dt, target_shape=target_shape)


# ---------------------------------------------------------------------------
# AWS S3 GFS .idx Byte-Range Downloader (with Thread-Safe .idx Cache)
# ---------------------------------------------------------------------------

def _gfs_base_urls(target_date, chosen_run, step):
    run_s = str(chosen_run).zfill(2)
    base_pgrb2 = (
        f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{target_date}/{run_s}/atmos/"
        f"gfs.t{run_s}z.pgrb2.0p25.f{step:03d}"
    )
    base_pgrb2b = (
        f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{target_date}/{run_s}/atmos/"
        f"gfs.t{run_s}z.pgrb2b.0p25.f{step:03d}"
    )
    return [base_pgrb2, base_pgrb2b]


def _get_gfs_search_list(param, levtype, levelist=None):
    """Returns a list of exact GFS .idx search substrings for one param across scalar or list levelist."""
    p = param.lower()
    if levtype == "pl":
        name_map = {
            "t": "TMP",
            "u": "UGRD",
            "v": "VGRD",
            "gh": "HGT",
            "z": "HGT",
            "absv": "ABSV",
            "relv": "ABSV",
            "vo": "ABSV",
            "r": "RH",
            "rh": "RH",
            "w": "VVEL",
            "vvel": "VVEL",
            "q": "SPFH",
            "spfh": "SPFH",
        }
        name = name_map.get(p, p.upper())
        levels = levelist if isinstance(levelist, list) else [levelist]
        return [f":{name}:{int(lvl)} mb:" for lvl in levels if lvl is not None]

    # Surface / entire-atmosphere / cloud-layer search keys
    if p in ["asnow", "weasd"]:
        return [":WEASD:surface:"]
    if p in ["tp", "apcp"]:
        return [":APCP:surface:0-"]

    name_map = {
        "2t": ":TMP:2 m above ground:",
        "t2m": ":TMP:2 m above ground:",
        "2d": ":DPT:2 m above ground:",
        "d2m": ":DPT:2 m above ground:",
        "aptmp": ":APTMP:2 m above ground:",
        "feels_like": ":APTMP:2 m above ground:",
        "10u": ":UGRD:10 m above ground:",
        "u10": ":UGRD:10 m above ground:",
        "10v": ":VGRD:10 m above ground:",
        "v10": ":VGRD:10 m above ground:",
        "gust": ":GUST:surface:",
        "10fg": ":GUST:surface:",
        "snod": ":SNOD:surface:",
        "sd": ":SNOD:surface:",
        "prate": ":PRATE:surface:",
        "pwat": ":PWAT:entire atmosphere",
        "cape": ":CAPE:surface:",
        "msl": ":PRMSL:mean sea level:",
        "tcc": ":TCDC:entire atmosphere",
        "lcc": ":LCDC:low cloud layer:",
        "mcc": ":MCDC:middle cloud layer:",
        "hcc": ":HCDC:high cloud layer:",
        "crain": ":CRAIN:surface:",
        "csnow": ":CSNOW:surface:",
        "cfrzr": ":CFRZR:surface:",
        "cicep": ":CICEP:surface:",
    }
    return [name_map.get(p, f":{p.upper()}")]


def _fetch_idx_lines(url_base, session):
    """Fetches and caches HTTP 200 .idx lines; never caches 404/errors so wait retries work."""
    idx_url = f"{url_base}.idx"
    with _IDX_LOCK:
        cached = _IDX_CACHE.get(idx_url)
    if cached is not None:
        return cached, 200

    try:
        r_idx = session.get(idx_url, timeout=12)
    except requests.RequestException:
        return None, 0

    if r_idx.status_code == 200:
        lines = [ln for ln in r_idx.text.strip().split("\n") if ln]
        with _IDX_LOCK:
            _IDX_CACHE[idx_url] = lines
        return lines, 200

    return None, r_idx.status_code


def _find_byte_range(lines, search_str):
    for i, line in enumerate(lines):
        if search_str in line:
            parts = line.split(":")
            start_byte = int(parts[1])
            if i + 1 < len(lines):
                end_byte = int(lines[i + 1].split(":")[1]) - 1
            else:
                end_byte = ""
            return start_byte, end_byte
    return None, None


def download_gfs_search_list(base_urls, search_strs, out_file, session, require_all=True):
    """
    Downloads one or more byte ranges from GFS S3 objects into out_file.
    Raises StepNotAvailableError if no base_url .idx exists yet (HTTP 404).
    """
    idx_entries = []
    saw_404 = False
    for url_base in base_urls:
        lines, status = _fetch_idx_lines(url_base, session)
        if lines is not None:
            idx_entries.append((url_base, lines))
        elif status == 404:
            saw_404 = True

    if not idx_entries:
        if saw_404:
            raise StepNotAvailableError(f"GFS step not published yet: {base_urls[0]}.idx")
        return False

    if os.path.exists(out_file):
        try:
            os.remove(out_file)
        except Exception:
            pass

    downloaded = 0
    for s in search_strs:
        got_this = False
        for url_base, lines in idx_entries:
            start_byte, end_byte = _find_byte_range(lines, s)
            if start_byte is None:
                continue
            headers = {"Range": f"bytes={start_byte}-{end_byte}"}
            for _attempt in range(2):
                try:
                    r_grib = session.get(url_base, headers=headers, timeout=25)
                    if r_grib.status_code in (200, 206) and r_grib.content:
                        with open(out_file, "ab") as f:
                            f.write(r_grib.content)
                        got_this = True
                        downloaded += 1
                        break
                except requests.RequestException:
                    time.sleep(0.5)
            if got_this:
                break

        if require_all and not got_this:
            return False

    return downloaded > 0


def _normalize_ds_coords(ds):
    if "lon" in ds.coords:
        ds = ds.rename({"lon": "longitude"})
    if "lat" in ds.coords:
        ds = ds.rename({"lat": "latitude"})
    ds = ds.sortby("latitude", ascending=False)
    if ds.longitude.max() > 180:
        ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180)).sortby("longitude")
    return ds


def _open_sorted_pl_dict(grib_path, levels):
    with xr.open_dataset(grib_path, engine="cfgrib", backend_kwargs={"errors": "ignore"}) as ds:
        if not ds.data_vars:
            raise ValueError("Empty pressure-level GRIB dataset")
        ds = _normalize_ds_coords(ds)
        lats = ds.latitude.values.astype(np.float32)
        lons = ds.longitude.values.astype(np.float32)
        vname = list(ds.data_vars)[0]
        da = ds[vname]
        lvl_coord = next((c for c in da.coords if "isobaric" in c.lower() or "level" in c.lower()), None)

        out = {}
        if lvl_coord and da[lvl_coord].ndim >= 1 and da[lvl_coord].size > 1:
            for l in levels:
                out[int(l)] = np.squeeze(da.sel({lvl_coord: int(l)}).values).astype(np.float32)
        else:
            out[int(levels[0])] = np.squeeze(da.values).astype(np.float32)
        return out, lats, lons


def _retrieve_pl_dict_gfs(base_urls, param_name, levels, tmp_path, session):
    lvls = [int(l) for l in (levels if isinstance(levels, list) else [levels])]
    search_strs = _get_gfs_search_list(param_name, "pl", lvls)
    try:
        with tm("download"):
            ok = download_gfs_search_list(base_urls, search_strs, tmp_path, session, require_all=True)
        if ok and os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
            return _open_sorted_pl_dict(tmp_path, lvls)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
    return None, None, None


def _retrieve_sfc_arr_gfs(base_urls, param_name, tmp_path, session, filter_keys=None):
    search_strs = _get_gfs_search_list(param_name, "sfc")
    try:
        with tm("download"):
            ok = download_gfs_search_list(base_urls, search_strs, tmp_path, session, require_all=True)
        if ok and os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
            try:
                ds = xr.open_dataset(tmp_path, engine="cfgrib", backend_kwargs={"errors": "ignore"})
            except ValueError as e:
                if "multiple values for unique key" in str(e) and filter_keys:
                    ds = xr.open_dataset(
                        tmp_path,
                        engine="cfgrib",
                        backend_kwargs={"errors": "ignore", "filter_by_keys": filter_keys},
                    )
                else:
                    raise
            with ds:
                if not ds.data_vars:
                    return None
                ds = _normalize_ds_coords(ds)
                vname = list(ds.data_vars)[0]
                return np.nan_to_num(np.squeeze(ds[vname].values), nan=0.0).astype(np.float32)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
    return None


# ---------------------------------------------------------------------------
# GRIB Decoding & Derived Diagnostics
# ---------------------------------------------------------------------------

@timed("decode_all")
def process_thickness_grib(grib_path, contour_config):
    try:
        ds = xr.open_dataset(
            grib_path, engine="cfgrib", backend_kwargs={"errors": "ignore", "filter_by_keys": {"stepType": "instant"}}
        )
    except ValueError:
        ds = xr.open_dataset(grib_path, engine="cfgrib", backend_kwargs={"errors": "ignore"})

    if not ds.data_vars:
        raise ValueError("Empty GRIB dataset for thickness")

    ds = _normalize_ds_coords(ds)
    target_var = "gh" if "gh" in ds else "z" if "z" in ds else list(ds.data_vars)[0]
    da = ds[target_var]
    level_coord = next((c for c in da.coords if "isobaric" in c.lower() or "level" in c.lower()), None)

    if level_coord:
        z500 = da.sel({level_coord: 500}).values.squeeze()
        z1000 = da.sel({level_coord: 1000}).values.squeeze()
    else:
        raw_vals = da.values
        z500, z1000 = raw_vals[0].squeeze(), raw_vals[1].squeeze()

    ds.close()

    if target_var == "gh":
        thickness_dam = (z500 - z1000) / 10.0
    else:
        thickness_dam = (z500 - z1000) / 98.0665

    return extract_contour_levels(
        thickness_dam,
        contour_config.get("contours", []),
        contour_config.get("contours_settings"),
    )


@timed("decode_all")
def process_grib_to_array(
    grib_path, param_config, want_raster=True, target_date=None, chosen_run=0, step=0, want_raw=False
):
    param_id = param_config.get("id", "").lower()
    grib_var = param_config.get("grib_param", "")
    grib_var_s = str(grib_var).lower()

    filter_keys = {}
    if param_id == "prate" or grib_var_s == "prate":
        filter_keys["stepType"] = "avg"
    elif grib_var_s in ["tp", "weasd", "apcp"] or param_id in [
        "tp", "tp_6h", "tp_24h", "tp_5d_anom", "tp_7d_anom", "tp_10d_anom",
        "asnow", "asnow_6h", "asnow_24h", "asnow_48h",
    ]:
        filter_keys["stepType"] = "accum"

    try:
        ds = xr.open_dataset(grib_path, engine="cfgrib", backend_kwargs={"errors": "ignore"})
    except ValueError as e:
        if "multiple values for unique key" in str(e) and filter_keys:
            ds = xr.open_dataset(
                grib_path, engine="cfgrib", backend_kwargs={"errors": "ignore", "filter_by_keys": filter_keys}
            )
        else:
            raise e

    if not ds.data_vars:
        raise ValueError("Empty GRIB dataset")

    ds = _normalize_ds_coords(ds)

    target_var = None
    if param_id.startswith("lr700_500") and "t" in ds and ("gh" in ds or "z" in ds):
        z_key = "gh" if "gh" in ds else "z"
        level_coord = next(
            (c for c in ds["t"].coords if "isobaric" in c.lower() or "level" in c.lower()),
            "isobaricInhPa",
        )
        t7 = np.squeeze(ds["t"].sel({level_coord: 700}).values)
        t5 = np.squeeze(ds["t"].sel({level_coord: 500}).values)
        z7 = np.squeeze(ds[z_key].sel({level_coord: 700}).values)
        z5 = np.squeeze(ds[z_key].sel({level_coord: 500}).values)
        if z_key == "z":
            z7 = z7 / 9.80665
            z5 = z5 / 9.80665
        dz_km = np.maximum(0.5, (z5 - z7) / 1000.0)
        raw_arr_k = -(t5 - t7) / dz_km
    elif "u" in ds and "v" in ds:
        raw_arr_k = np.hypot(np.squeeze(ds["u"].values), np.squeeze(ds["v"].values))
    elif ("10u" in ds and "10v" in ds) or ("u10" in ds and "v10" in ds):
        u_k = "10u" if "10u" in ds else "u10"
        v_k = "10v" if "10v" in ds else "v10"
        raw_arr_k = np.hypot(np.squeeze(ds[u_k].values), np.squeeze(ds[v_k].values))
    else:
        target_var = grib_var if (isinstance(grib_var, str) and grib_var in ds) else list(ds.data_vars)[0]
        raw_arr_k = np.squeeze(ds[target_var].values)
        if raw_arr_k.ndim == 3 and param_id.startswith("omega"):
            raw_arr_k = np.mean(raw_arr_k, axis=0)

    # 🌪️ Derive Relative Vorticity from GFS ABSV: zeta = (eta - f) * sign(lat)
    if (
        param_id in {"pva", "vo850", "vo700"}
        or grib_var_s in {"absv", "relv"}
        or (target_var is not None and str(target_var).lower() in {"absv", "relv"})
    ):
        lats = ds["latitude"].values
        omega = 7.292115e-5
        f = 2.0 * omega * np.sin(np.deg2rad(lats))[:, np.newaxis]
        raw_arr_k = (raw_arr_k - f) * np.sign(lats)[:, np.newaxis]

    ds.close()

    if param_config.get("category_mode"):
        return np.nan_to_num(raw_arr_k, nan=0.0).clip(0, 255).astype(np.uint8), []

    # Cloud cover safety guard: GFS outputs % (0-100); only scale if fractional (0-1)
    if param_id in {"tcc", "lcc", "mcc", "hcc"}:
        finite_vals = raw_arr_k[np.isfinite(raw_arr_k)]
        if finite_vals.size > 0 and float(np.nanmax(finite_vals)) <= 1.5:
            raw_arr_k = raw_arr_k * 100.0

    # 🌟 Universal Valid-Time Anomaly Subtraction (All 20 HF ERA5 Baselines)
    if param_config.get("is_anomaly") or param_id.endswith("_anom"):
        clim_key = param_config.get("clim_key")
        anom_kind = param_config.get("anom_kind", "height")

        if anom_kind == "precip_window":
            # GFS APCP is already in mm (kg/m^2) for interval differencing inside run_master_pipeline
            raw_arr_k = np.nan_to_num(raw_arr_k, nan=0.0).astype(np.float32)
        elif clim_key:
            clim = get_climatology_grid(clim_key, target_date, chosen_run, step, raw_arr_k.shape)
            if anom_kind == "height":
                # GFS HGT (gh) is already in meters (gpm); HF clim is in meters
                val = raw_arr_k if grib_var_s in {"gh", "hgt"} else (raw_arr_k / 9.80665)
                raw_arr_k = val - clim
            elif anom_kind == "mslp":
                val = raw_arr_k / 100.0    # Pa -> hPa (mb)
                raw_arr_k = val - clim
            elif anom_kind == "pwat":
                raw_arr_k = (raw_arr_k - clim) * 0.0393701  # mm -> inches
            elif anom_kind == "wind":
                raw_arr_k = (raw_arr_k - clim) * 1.943844   # m/s -> kts
            else:
                # Temperature (K - K = ΔK/ΔC) & Lapse Rate (°C/km)
                raw_arr_k = raw_arr_k - clim

    # 🌟 Unit Conversions for Height (dam) & Pressure (mb)
    elif param_config.get("unit") == "dam" or grib_var_s in {"z", "gh", "hgt"}:
        if grib_var_s in {"gh", "hgt"} or str(target_var).lower() in {"gh", "hgt"}:
            raw_arr_k = raw_arr_k / 10.0
        else:
            raw_arr_k = raw_arr_k / 98.0665
    elif param_config.get("unit") in {"mb", "hPa"} or grib_var_s in {"msl", "mslp"}:
        raw_arr_k = raw_arr_k / 100.0

    contour_levels = extract_contour_levels(
        raw_arr_k,
        param_config.get("contours", []),
        param_config.get("contours_settings"),
    )

    if want_raw:
        return np.nan_to_num(raw_arr_k, nan=0.0).astype(np.float32), contour_levels

    arr_8bit = normalize_array(raw_arr_k, param_config) if want_raster else None
    return arr_8bit, contour_levels


def fetch_and_process_derived_step(target_date, chosen_run, step, param_config, model_name, quiet_404=False):
    pid = param_config["id"]
    kind = param_config["derived"]
    levels = param_config.get("levelist", [])
    pref = f"{model_name}_{pid}_{step:03d}"
    base_urls = _gfs_base_urls(target_date, chosen_run, step)

    # Freezing rain uses APCP which does not exist at F000
    if kind == "fzra" and step == 0:
        return (
            step,
            {"tp_in": np.zeros((721, 1440), dtype=np.float32), "is_fzra": np.zeros((721, 1440), dtype=np.uint8)},
            pack_step([]),
            None,
            "ok",
        )

    try:
        with requests.Session() as session:
            if kind == "temp_adv_fronto":
                lvl = int(levels[0] if isinstance(levels, list) else levels)
                t_d, lats, lons = _retrieve_pl_dict_gfs(base_urls, "t", [lvl], f"{pref}_t.grib2", session)
                u_d, _, _ = _retrieve_pl_dict_gfs(base_urls, "u", [lvl], f"{pref}_u.grib2", session)
                v_d, _, _ = _retrieve_pl_dict_gfs(base_urls, "v", [lvl], f"{pref}_v.grib2", session)
                if not (t_d and u_d and v_d):
                    return step, None, None, None, "error"
                adv, fronto = diag.compute_temp_advection_and_frontogenesis(t_d[lvl], u_d[lvl], v_d[lvl], lats, lons)
                frame_arr = normalize_array(adv, param_config)
                c_levels = extract_contour_levels(
                    fronto, param_config.get("contours", []), param_config.get("contours_settings")
                )
                print(f"  ⚡ [{pid}] Processed F{step:03d}")
                return step, frame_arr, pack_step(c_levels), None, "ok"

            elif kind == "q_vector":
                lvl = int(levels[0] if isinstance(levels, list) else levels)
                t_d, lats, lons = _retrieve_pl_dict_gfs(base_urls, "t", [lvl], f"{pref}_t.grib2", session)
                h_d, _, _ = _retrieve_pl_dict_gfs(base_urls, "gh", [lvl], f"{pref}_gh.grib2", session)
                if not (t_d and h_d):
                    return step, None, None, None, "error"
                # GFS HGT is in gpm; convert to geopotential (m^2/s^2) for compute_q_vector
                q_mag, _ = diag.compute_q_vector(t_d[lvl], h_d[lvl] * diag.GRAVITY, lvl, lats, lons)
                print(f"  ⚡ [{pid}] Processed F{step:03d}")
                return step, normalize_array(q_mag, param_config), pack_step([]), None, "ok"

            elif kind == "q_div_layer":
                t_d, lats, lons = _retrieve_pl_dict_gfs(base_urls, "t", levels, f"{pref}_t.grib2", session)
                h_d, _, _ = _retrieve_pl_dict_gfs(base_urls, "gh", levels, f"{pref}_gh.grib2", session)
                if not (t_d and h_d):
                    return step, None, None, None, "error"
                divs = [
                    diag.compute_q_vector(t_d[int(l)], h_d[int(l)] * diag.GRAVITY, int(l), lats, lons)[1]
                    for l in levels
                ]
                mean_div = np.mean(np.stack(divs, axis=0), axis=0)
                print(f"  ⚡ [{pid}] Processed F{step:03d}")
                return step, normalize_array(mean_div, param_config), pack_step([]), None, "ok"

            elif kind in ("ivt", "moisture_transport"):
                q_d, _, _ = _retrieve_pl_dict_gfs(base_urls, "q", levels, f"{pref}_q.grib2", session)
                u_d, _, _ = _retrieve_pl_dict_gfs(base_urls, "u", levels, f"{pref}_u.grib2", session)
                v_d, _, _ = _retrieve_pl_dict_gfs(base_urls, "v", levels, f"{pref}_v.grib2", session)
                if not (q_d and u_d and v_d):
                    return step, None, None, None, "error"
                val = diag.compute_ivt_or_layer_transport(q_d, u_d, v_d, levels, as_mean_gkg_ms=False)
                print(f"  ⚡ [{pid}] Processed F{step:03d}")
                return step, normalize_array(val, param_config), pack_step([]), None, "ok"

            elif kind == "sepv_layer":
                p_bot, p_top = max(levels), min(levels)
                t_d, lats, lons = _retrieve_pl_dict_gfs(base_urls, "t", [p_bot, p_top], f"{pref}_t.grib2", session)
                u_d, _, _ = _retrieve_pl_dict_gfs(base_urls, "u", [p_bot, p_top], f"{pref}_u.grib2", session)
                v_d, _, _ = _retrieve_pl_dict_gfs(base_urls, "v", [p_bot, p_top], f"{pref}_v.grib2", session)
                if not (t_d and u_d and v_d):
                    return step, None, None, None, "error"
                sepv = diag.compute_layer_sepv(
                    t_d[p_bot], u_d[p_bot], v_d[p_bot], p_bot,
                    t_d[p_top], u_d[p_top], v_d[p_top], p_top,
                    lats, lons,
                )
                print(f"  ⚡ [{pid}] Processed F{step:03d}")
                return step, normalize_array(sepv, param_config), pack_step([]), None, "ok"

            elif kind == "theta_2pvu":
                t_d, lats, lons = _retrieve_pl_dict_gfs(base_urls, "t", levels, f"{pref}_t.grib2", session)
                u_d, _, _ = _retrieve_pl_dict_gfs(base_urls, "u", levels, f"{pref}_u.grib2", session)
                v_d, _, _ = _retrieve_pl_dict_gfs(base_urls, "v", levels, f"{pref}_v.grib2", session)
                if not (t_d and u_d and v_d):
                    return step, None, None, None, "error"
                th = diag.compute_2pvu_theta(t_d, u_d, v_d, levels, lats, lons, target_pvu=2.0)
                print(f"  ⚡ [{pid}] Processed F{step:03d}")
                return step, normalize_array(th, param_config), pack_step([]), None, "ok"

            elif kind == "kuchera_snow":
                # Uses the exact same GFS WEASD basis (kg/m^2 = mm SWE -> * 0.0393701 = inches SWE)
                # including F000 baseline so existing snowpack isn't treated as new snow.
                weasd_mm = _retrieve_sfc_arr_gfs(base_urls, "weasd", f"{pref}_weasd.grib2", session)
                t_d, _, _ = _retrieve_pl_dict_gfs(
                    base_urls, "t", [1000, 925, 850, 700, 600, 500], f"{pref}_t.grib2", session
                )
                if weasd_mm is None or not t_d:
                    return step, None, None, None, "error"
                slr = diag.compute_kuchera_slr(t_d)
                print(f"  ⚡ [{pid}] Processed F{step:03d}")
                return step, {"weasd_in": weasd_mm * 0.0393701, "slr": slr}, pack_step([]), None, "ok"

            elif kind == "snow_depth":
                # Native GFS physical snow depth SNOD (meters -> inches)
                snod_m = _retrieve_sfc_arr_gfs(base_urls, "snod", f"{pref}_snod.grib2", session)
                if snod_m is None:
                    return step, None, None, None, "error"
                depth_in = np.maximum(0.0, snod_m) * 39.3701
                print(f"  ⚡ [{pid}] Processed F{step:03d}")
                return step, depth_in.astype(np.float32), pack_step([]), None, "ok"

            elif kind == "fzra":
                tp_mm = _retrieve_sfc_arr_gfs(
                    base_urls, "tp", f"{pref}_tp.grib2", session, filter_keys={"stepType": "accum"}
                )
                cfrzr = _retrieve_sfc_arr_gfs(base_urls, "cfrzr", f"{pref}_cfrzr.grib2", session)
                if tp_mm is None or cfrzr is None:
                    return step, None, None, None, "error"
                is_fzra = (cfrzr >= 0.5).astype(np.uint8)
                print(f"  ⚡ [{pid}] Processed F{step:03d}")
                return step, {"tp_in": tp_mm * 0.0393701, "is_fzra": is_fzra}, pack_step([]), None, "ok"

    except StepNotAvailableError:
        if not quiet_404:
            print(f"  ⏳ [{pid}] F{step:03d} not available yet")
        return step, None, None, None, "not_available"
    except Exception as e:
        print(f"  ❌ [{pid}] Derived error F{step:03d}: {e}")
    return step, None, None, None, "error"


def fetch_and_process_step(target_date, chosen_run, step, param_config, model_name, quiet_404=False):
    if param_config.get("derived"):
        return fetch_and_process_derived_step(
            target_date, chosen_run, step, param_config, model_name, quiet_404=quiet_404
        )

    patterns = param_config["filename_patterns"]
    grib_file = patterns["grib"].format(model=model_name, param=param_config["id"], step=step)

    grib_p = param_config["grib_param"]
    levtype = param_config.get("levtype", "sfc")
    levelist = param_config.get("levelist")
    pid = param_config.get("id", "").lower()

    is_accum = bool(
        param_config.get("is_snow")
        or param_config.get("interval_hours")
        or param_config.get("is_max_accum")
        or pid in ["tp", "asnow", "tp_6h", "tp_24h", "asnow_6h", "asnow_24h", "asnow_48h"]
        or re.search(r"[-_]?(6|24|48)h(?:r)?$", pid)
    )

    # 🌟 For snow (WEASD) and max_gust10 (GUST), fetch F000 baseline; APCP does not exist at F000.
    is_apcp_accum = (
        (isinstance(grib_p, str) and grib_p.lower() in {"tp", "apcp"})
        or param_config.get("anom_kind") == "precip_window"
    )
    if step == 0 and is_apcp_accum:
        zero_arr = np.zeros((721, 1440), dtype=np.float32)
        packed = pack_step([])
        ptype_arr = np.zeros((721, 1440), dtype=np.uint8) if param_config.get("ptype_source") else None
        print(f"  ⚡ [{param_config['id']}] Initialized F000 (0.0 accumulation)")
        return step, zero_arr, packed, ptype_arr, "ok"

    base_urls = _gfs_base_urls(target_date, chosen_run, step)

    try:
        with requests.Session() as session:
            search_strs = []
            if isinstance(grib_p, list):
                for p in grib_p:
                    search_strs.extend(_get_gfs_search_list(p, levtype, levelist))
            else:
                search_strs.extend(_get_gfs_search_list(grib_p, levtype, levelist))

            with tm("download"):
                ok = download_gfs_search_list(base_urls, search_strs, grib_file, session, require_all=True)
                if not ok:
                    raise Exception("No matching GRIB records found in GFS .idx for this step.")

            if os.path.exists(grib_file) and os.path.getsize(grib_file) > 0:
                contour_sources = param_config.get("contour_sources")
                if not contour_sources and param_config.get("contour_source"):
                    contour_sources = [param_config["contour_source"]]

                has_contours = bool(contour_sources)
                raster_config = {**param_config, "contours": []} if has_contours else param_config
                want_raw = is_accum

                frame_arr, contour_levels = process_grib_to_array(
                    grib_file,
                    raster_config,
                    target_date=target_date,
                    chosen_run=chosen_run,
                    step=step,
                    want_raw=want_raw,
                )
                contour_levels = list(contour_levels)
                ptype_arr = None

                try:
                    os.remove(grib_file)
                except Exception:
                    pass

                ptype_source = param_config.get("ptype_source")
                if ptype_source:
                    ptype_gribs = ptype_source.get("grib_params", [])
                    ptype_files = {}
                    try:
                        with tm("download_ptype"):
                            for p in ptype_gribs:
                                ptype_file = f"{model_name}_{param_config['id']}_ptype_{p}_{step:03d}.grib2"
                                p_searches = _get_gfs_search_list(p, "sfc")
                                if download_gfs_search_list(base_urls, p_searches, ptype_file, session, require_all=True):
                                    ptype_files[p] = ptype_file

                        def read_ptype(fpath):
                            if not fpath or not os.path.exists(fpath) or os.path.getsize(fpath) == 0:
                                return None
                            try:
                                with xr.open_dataset(fpath, engine="cfgrib", backend_kwargs={"errors": "ignore"}) as ds:
                                    if not ds.data_vars:
                                        return None
                                    ds = _normalize_ds_coords(ds)
                                    var = list(ds.data_vars)[0]
                                    return np.squeeze(ds[var].values)
                            except Exception:
                                return None

                        crain = read_ptype(ptype_files.get("crain"))
                        csnow = read_ptype(ptype_files.get("csnow"))
                        cfrzr = read_ptype(ptype_files.get("cfrzr"))
                        cicep = read_ptype(ptype_files.get("cicep"))

                        if frame_arr is not None:
                            ptype_arr = np.zeros(frame_arr.shape, dtype=np.uint8)
                            if crain is not None:
                                ptype_arr[crain == 1] = 1
                            if cfrzr is not None or cicep is not None:
                                ice_mask = np.zeros(frame_arr.shape, dtype=bool)
                                if cfrzr is not None:
                                    ice_mask |= (cfrzr == 1)
                                if cicep is not None:
                                    ice_mask |= (cicep == 1)
                                ptype_arr[ice_mask] = 3
                            if csnow is not None:
                                ptype_arr[csnow == 1] = 5
                            ptype_arr[frame_arr <= 0] = 0

                    except Exception as e:
                        print(f"  ⚠️ [{param_config['id']}] Precip type derivation failed F{step:03d}: {e}")
                    finally:
                        for f in ptype_files.values():
                            if os.path.exists(f):
                                try:
                                    os.remove(f)
                                except Exception:
                                    pass

                if contour_sources:
                    for c_src in contour_sources:
                        c_id = c_src.get("id", c_src.get("grib_param", "contour"))
                        c_grib_file = patterns["grib"].format(
                            model=model_name,
                            param=f"{param_config['id']}_{c_id}",
                            step=step,
                        )
                        c_searches = _get_gfs_search_list(
                            c_src["grib_param"], c_src.get("levtype", "sfc"), c_src.get("levelist")
                        )
                        try:
                            with tm("download_contour"):
                                ok_c = download_gfs_search_list(
                                    base_urls, c_searches, c_grib_file, session, require_all=True
                                )
                            if ok_c and os.path.exists(c_grib_file) and os.path.getsize(c_grib_file) > 0:
                                if c_src.get("type") == "thickness":
                                    levels = process_thickness_grib(c_grib_file, c_src)
                                else:
                                    c_cfg = {**param_config, **c_src, "id": c_id, "is_anomaly": False}
                                    _, levels = process_grib_to_array(
                                        c_grib_file,
                                        c_cfg,
                                        want_raster=False,
                                        target_date=target_date,
                                        chosen_run=chosen_run,
                                        step=step,
                                    )
                                contour_levels.extend(levels)
                        except StepNotAvailableError:
                            raise
                        except Exception as e:
                            print(f"  ❌ [{param_config['id']}] Contour error ({c_id}) F{step:03d}: {e}")
                        finally:
                            if os.path.exists(c_grib_file):
                                try:
                                    os.remove(c_grib_file)
                                except Exception:
                                    pass

                packed = pack_step(contour_levels)
                print(f"  ⚡ [{param_config['id']}] Processed F{step:03d}")
                return step, frame_arr, packed, ptype_arr, "ok"
    except StepNotAvailableError:
        if os.path.exists(grib_file):
            try:
                os.remove(grib_file)
            except Exception:
                pass
        if not quiet_404:
            print(f"  ⏳ [{param_config['id']}] F{step:03d} not available yet")
        return step, None, None, None, "not_available"
    except Exception as e:
        print(f"  ❌ [{param_config['id']}] Error processing F{step:03d}: {e}")
        if os.path.exists(grib_file):
            try:
                os.remove(grib_file)
            except Exception:
                pass
    return step, None, None, None, "error"


# ---------------------------------------------------------------------------
# Volume Chunking & Uploads
# ---------------------------------------------------------------------------

@timed("stack")
def build_volume_chunks(frame_arrays, steps_written, model_name, param_config, target_date, chosen_run, ptype_arrays=None):
    if not frame_arrays:
        return [], 0, 0

    frame_h, frame_w = frame_arrays[0].shape
    frames_per_volume = 10

    chunks = []
    patterns = param_config["filename_patterns"]
    pattern_key = "volume" if "volume" in patterns else "spritesheet"

    for chunk_idx, i in enumerate(range(0, len(frame_arrays), frames_per_volume)):
        chunk_frames = frame_arrays[i:i + frames_per_volume]
        chunk_steps = steps_written[i:i + frames_per_volume]
        chunk_ptype = ptype_arrays[i:i + frames_per_volume] if ptype_arrays else None

        volume_arr = np.stack(chunk_frames, axis=0).astype(np.uint8)

        volume_filename = patterns[pattern_key].format(
            model=model_name,
            param=param_config["id"],
            date=target_date,
            run=chosen_run,
            chunk_idx=chunk_idx,
        )

        chunk_manifest = {
            "file": volume_filename,
            "forecast_steps": chunk_steps,
            "frame_count": len(chunk_frames),
        }
        chunk_entry = {
            "array": volume_arr,
            "manifest_data": chunk_manifest,
        }
        if chunk_ptype and all(frame is not None for frame in chunk_ptype):
            ptype_filename = volume_filename.replace("_volume_", "_ptype_volume_")
            chunk_entry["ptype_array"] = np.stack(chunk_ptype, axis=0).astype(np.uint8)
            chunk_manifest["ptype_file"] = ptype_filename
        chunks.append(chunk_entry)

    return chunks, frame_w, frame_h


def upload_single_file(s3_client, bucket_name, filepath, filename):
    if os.path.getsize(filepath) < 100:
        print(f"  ⚠️ Skipping empty file (< 100 bytes): {filename}")
        return

    if filename.endswith(".json"):
        content_type = "application/json"
    elif filename.endswith(".gz"):
        content_type = "application/gzip"
    elif filename.endswith(".bin"):
        content_type = "application/octet-stream"
    else:
        content_type = "image/png"
    try:
        with open(filepath, "rb") as f:
            s3_client.put_object(
                Bucket=bucket_name,
                Key=filename,
                Body=f,
                ContentType=content_type,
            )
        print(f"  ✅ Uploaded to B2: {filename}")
    except Exception as e:
        print(f"  ❌ Failed to upload {filename}: {e}")


def upload_to_b2_parallel(folder_path, bucket_name="baroclinic-gfs-data"):
    endpoint = os.environ.get("B2_ENDPOINT")
    key_id = os.environ.get("B2_KEY_ID")
    app_key = os.environ.get("B2_APPLICATION_KEY")

    if not all([endpoint, key_id, app_key]):
        print("⚠️ B2 Credentials not set in environment. Skipping cloud upload.")
        return

    print(f"\n☁️ Uploading {folder_path} assets to Backblaze B2 concurrently...")
    s3_client = boto3.client(
        service_name="s3",
        endpoint_url=f"https://{endpoint}",
        aws_access_key_id=key_id,
        aws_secret_access_key=app_key,
    )

    all_files = [fname for fname in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, fname))]
    asset_files = [f for f in all_files if not f.endswith(".json")]
    json_files = [f for f in all_files if f.endswith(".json")]

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENT_WORKERS) as executor:
        futures = [
            executor.submit(upload_single_file, s3_client, bucket_name, os.path.join(folder_path, fname), fname)
            for fname in asset_files
        ]
        concurrent.futures.wait(futures)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [
            executor.submit(upload_single_file, s3_client, bucket_name, os.path.join(folder_path, fname), fname)
            for fname in json_files
        ]
        concurrent.futures.wait(futures)


def upload_to_huggingface(folder_path, repo_id="PhillyWeatherGuy/baroclinic-gfs-data"):
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("⚠️ HF_TOKEN not set in environment. Skipping Hugging Face upload.")
        return

    print(f"\n🤗 Uploading {folder_path} assets to Hugging Face ({repo_id})...")
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=hf_token)
        api.upload_folder(
            folder_path=folder_path,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Upload GFS model grids: {folder_path}",
        )
        print(f"  ✅ Uploaded to Hugging Face: {folder_path}")
    except Exception as e:
        print(f"  ❌ Failed to upload to Hugging Face: {e}")


def upload_pair_to_huggingface(folder_paths, label="pair"):
    valid_folders = [p for p in folder_paths if p and os.path.isdir(p)]
    if not valid_folders:
        return

    staging_dir = f"pair_upload_{re.sub(r'[^a-zA-Z0-9_]+', '_', label)}"
    if os.path.exists(staging_dir):
        shutil.rmtree(staging_dir, ignore_errors=True)
    os.makedirs(staging_dir, exist_ok=True)

    try:
        for folder in valid_folders:
            for fname in os.listdir(folder):
                if fname == "manifest.json":
                    continue
                src = os.path.join(folder, fname)
                if os.path.isfile(src):
                    shutil.move(src, os.path.join(staging_dir, fname))
            shutil.rmtree(folder, ignore_errors=True)

        upload_to_huggingface(staging_dir)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
        for folder in valid_folders:
            if os.path.exists(folder):
                shutil.rmtree(folder, ignore_errors=True)


def prune_old_huggingface_runs(repo_id="PhillyWeatherGuy/baroclinic-gfs-data", days_to_keep=3):
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        return

    cutoff_date = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days_to_keep)
    cutoff_int = int(cutoff_date.strftime("%Y%m%d"))

    print(f"\n🧹 Checking for Hugging Face runs older than {cutoff_date.strftime('%Y-%m-%d')} (>{days_to_keep} days)...")

    try:
        from huggingface_hub import HfApi, CommitOperationDelete
        api = HfApi(token=hf_token)
        all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
        files_to_delete = []

        for fname in all_files:
            match = re.search(r"_(\d{8})_", fname)
            if match:
                file_date_int = int(match.group(1))
                if file_date_int < cutoff_int:
                    files_to_delete.append(fname)

        if files_to_delete:
            print(f"  🗑️ Deleting {len(files_to_delete)} expired files older than {days_to_keep} days...")
            batch_size = 200
            for i in range(0, len(files_to_delete), batch_size):
                batch = files_to_delete[i:i + batch_size]
                operations = [CommitOperationDelete(path_in_repo=f) for f in batch]
                api.create_commit(
                    repo_id=repo_id,
                    repo_type="dataset",
                    operations=operations,
                    commit_message=f"Prune runs older than {days_to_keep} days ({i + len(batch)}/{len(files_to_delete)})",
                )
            print("  ✅ Pruning complete!")
        else:
            print("  ✨ No expired files found.")

        now_utc = datetime.datetime.now(datetime.timezone.utc)
        if now_utc.weekday() == 6 and now_utc.hour < 6:
            try:
                print("\n🧼 Sunday Maintenance: Automatically squashing Git history to 1 commit...")
                api.super_squash_history(
                    repo_id=repo_id,
                    repo_type="dataset",
                    commit_message="Automated weekly history reset",
                )
                print("  🎉 Git history squashed! Old blobs purged.")
            except Exception as e:
                print(f"  ⚠️ Weekly squash skipped: {e}")

    except Exception as e:
        print(f"  ⚠️ Could not prune old Hugging Face files: {e}")


# ---------------------------------------------------------------------------
# Master Pipeline
# ---------------------------------------------------------------------------

def run_master_pipeline(selected_param_key="2t", custom_run=None, custom_date=None, do_upload=True):
    MODEL_NAME = "gfs"
    param_config = load_parameter_config(selected_param_key)
    patterns = param_config["filename_patterns"]
    output_dist_dir = f"run_{param_config['id']}"

    TIMINGS.clear()
    t_total = time.perf_counter()
    phases = {}

    CHOSEN_RUN, target_date = resolve_run_cycle(custom_run, custom_date)
    init_time_iso = f"{target_date[:4]}-{target_date[4:6]}-{target_date[6:]}T{CHOSEN_RUN}:00:00Z"

    forecast_steps = list(FORECAST_STEPS)
    print(
        f"🌍 [{param_config['id']}] Model: {MODEL_NAME} | Param: {param_config['name']} "
        f"| Run: {CHOSEN_RUN}z on {target_date} ({len(forecast_steps)} steps, max F{forecast_steps[-1]:03d})"
    )

    for f in glob.glob(f"{MODEL_NAME}_{param_config['id']}_*.grib2"):
        try:
            os.remove(f)
        except Exception:
            pass

    os.makedirs(output_dist_dir, exist_ok=True)

    t0 = time.perf_counter()
    results = {}
    contour_steps = {}
    ptype_results = {}

    def _record_step(step, arr, packed, ptype_arr):
        results[step] = arr
        if packed and packed["props"]:
            contour_steps[step] = packed
        if ptype_arr is not None:
            ptype_results[step] = ptype_arr

    next_idx = 0
    retry_queue = []
    last_404_at = {}
    in_flight = {}
    concurrency = MAX_CONCURRENT_WORKERS
    timed_out = False

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENT_WORKERS) as executor:
        while not timed_out and (next_idx < len(forecast_steps) or in_flight or retry_queue):
            if retry_queue and not in_flight:
                retry_queue.sort()
                step = retry_queue.pop(0)
                wait_start = time.monotonic()
                attempt = 0

                since_last = time.monotonic() - last_404_at.get(step, 0.0)
                if since_last < STEP_POLL_INTERVAL_SEC:
                    time.sleep(STEP_POLL_INTERVAL_SEC - since_last)

                while True:
                    attempt += 1
                    _, arr, packed, ptype_arr, status = fetch_and_process_step(
                        target_date, CHOSEN_RUN, step, param_config, MODEL_NAME, quiet_404=True
                    )
                    if status == "ok" and arr is not None:
                        _record_step(step, arr, packed, ptype_arr)
                        if attempt == 1:
                            concurrency = min(MAX_CONCURRENT_WORKERS, concurrency * 2)
                        else:
                            waited = time.monotonic() - wait_start
                            print(f"  ✅ [{param_config['id']}] F{step:03d} became available after {waited:.0f}s", flush=True)
                            concurrency = 1
                        break
                    elif status == "not_available":
                        elapsed = time.monotonic() - wait_start
                        remaining = STEP_WAIT_TIMEOUT_SEC - elapsed
                        if remaining <= 0:
                            print(
                                f"  ⏰ [{param_config['id']}] Timed out after {STEP_WAIT_TIMEOUT_SEC}s waiting for F{step:03d}; "
                                f"stopping remaining hours ({len(results)}/{len(forecast_steps)} collected).",
                                flush=True,
                            )
                            timed_out = True
                            break
                        if attempt == 1 or attempt % 4 == 0:
                            print(
                                f"  ⏳ [{param_config['id']}] Waiting for F{step:03d} "
                                f"({elapsed:.0f}s / {STEP_WAIT_TIMEOUT_SEC}s)...",
                                flush=True,
                            )
                        time.sleep(min(STEP_POLL_INTERVAL_SEC, remaining))
                    else:
                        break
                continue

            while not retry_queue and next_idx < len(forecast_steps) and len(in_flight) < concurrency:
                step = forecast_steps[next_idx]
                next_idx += 1
                fut = executor.submit(
                    fetch_and_process_step, target_date, CHOSEN_RUN, step, param_config, MODEL_NAME, quiet_404=True
                )
                in_flight[fut] = step

            if not in_flight:
                continue

            done, _ = concurrent.futures.wait(in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done:
                step = in_flight.pop(fut)
                _, arr, packed, ptype_arr, status = fut.result()
                if status == "ok" and arr is not None:
                    _record_step(step, arr, packed, ptype_arr)
                elif status == "not_available":
                    retry_queue.append(step)
                    last_404_at[step] = time.monotonic()
                    concurrency = 1

    phases["fetch_phase"] = time.perf_counter() - t0
    print(f"[{param_config['id']}] steps ok: {len(results)}/{len(forecast_steps)}", flush=True)

    sorted_steps = sorted(results.keys())
    if not sorted_steps:
        print(f"❌ [{param_config['id']}] No frames processed. Exiting pipeline.")
        return None

    interval_h = param_config.get("interval_hours")
    if not interval_h:
        match = re.search(r"[-_]?(6|24|48)h(?:r)?$", param_config.get("id", "").lower())
        if match:
            interval_h = int(match.group(1))

    derived_kind = param_config.get("derived")
    is_accum = bool(
        param_config.get("is_snow")
        or interval_h
        or param_config.get("is_max_accum")
        or param_config.get("id", "").lower() in ["tp", "asnow", "tp_6h", "tp_24h", "asnow_6h", "asnow_24h", "asnow_48h"]
    )

    # ❄️ Kuchera Snowfall (uses exact GFS WEASD positive-increase SWE basis + Kuchera SLR)
    if derived_kind == "kuchera_snow":
        out_res = {}
        cum_window = {}
        prev_weasd = None
        running = None
        for s in sorted_steps:
            cur_weasd = results[s]["weasd_in"]
            cur_slr = results[s]["slr"]
            if prev_weasd is None:
                # Baseline F000 snowpack on ground -> 0.0 new snow
                inc = np.zeros_like(cur_weasd, dtype=np.float32)
                running = np.zeros_like(cur_weasd, dtype=np.float32)
            else:
                inc = np.maximum(0.0, cur_weasd - prev_weasd) * cur_slr
            prev_weasd = cur_weasd
            running = running + inc
            del results[s]

            if interval_h:
                cum_window[s] = running.copy()
                cands = [st for st in cum_window if st <= s - interval_h]
                if cands:
                    anchor = max(cands)
                    base = cum_window[anchor]
                    out_res[s] = normalize_array(np.maximum(0.0, running - base), param_config)
                    for old_st in [st for st in cum_window if st < anchor]:
                        del cum_window[old_st]
                else:
                    out_res[s] = normalize_array(running, param_config)
            else:
                out_res[s] = normalize_array(running, param_config)
        cum_window.clear()
        del prev_weasd, running
        results = out_res

    # 🧊 Freezing Rain Accumulation (APCP increments masked by native CFRZR == 1)
    elif derived_kind == "fzra":
        out_res = {}
        cum_window = {}
        prev_tp = None
        running = None
        for s in sorted_steps:
            cur_tp = results[s]["tp_in"]
            cur_mask = results[s]["is_fzra"]
            if prev_tp is None:
                inc = np.zeros_like(cur_tp, dtype=np.float32)
                running = np.zeros_like(cur_tp, dtype=np.float32)
            else:
                inc = np.maximum(0.0, cur_tp - prev_tp) * cur_mask
            prev_tp = cur_tp
            running = running + inc
            del results[s]

            if interval_h:
                cum_window[s] = running.copy()
                cands = [st for st in cum_window if st <= s - interval_h]
                if cands:
                    anchor = max(cands)
                    base = cum_window[anchor]
                    out_res[s] = normalize_array(np.maximum(0.0, running - base), param_config)
                    for old_st in [st for st in cum_window if st < anchor]:
                        del cum_window[old_st]
                else:
                    out_res[s] = normalize_array(running, param_config)
            else:
                out_res[s] = normalize_array(running, param_config)
        cum_window.clear()
        del prev_tp, running
        results = out_res

    # ❄️ Snow Depth Change (native GFS SNOD inches: positive change from F000 or interval)
    elif derived_kind == "snow_depth":
        out_res = {}
        base0 = results[sorted_steps[0]]
        for s in sorted_steps:
            if interval_h:
                cands = [st for st in sorted_steps if st <= s - interval_h]
                base = results[max(cands)] if cands else base0
            else:
                base = base0
            out_res[s] = normalize_array(np.maximum(0.0, results[s] - base), param_config)
        results = out_res

    # 💨 Cumulative Maximum Accumulation (e.g. max_gust10)
    elif param_config.get("is_max_accum"):
        accum_results = {}
        running_max = None
        for s in sorted_steps:
            arr = results[s]
            if running_max is None:
                running_max = arr.copy()
            else:
                running_max = np.maximum(running_max, arr)
            accum_results[s] = normalize_array(running_max, param_config)
        results = accum_results

    else:
        # ❄️ 10:1 Snow Accumulation Logic (WEASD cumulative positive increases: UNCHANGED GFS method)
        if param_config.get("is_snow") and sorted_steps:
            accum_snow = np.zeros_like(results[sorted_steps[0]], dtype=np.float32)
            snow_results = {sorted_steps[0]: np.zeros_like(accum_snow)}

            # Initialize with baseline F000 snow on the ground
            prev_p = results[sorted_steps[0]].copy()

            for s in sorted_steps[1:]:
                curr_p = results[s]
                # Accumulate only new frozen precipitation increases (discards rain and melting)
                delta_p = np.maximum(0.0, curr_p - prev_p)
                prev_p = curr_p

                accum_snow = accum_snow + delta_p
                snow_results[s] = accum_snow.copy()

            results = snow_results

        if interval_h:
            diff_results = {}
            is_precip_anom = param_config.get("anom_kind") == "precip_window"
            clim_key = param_config.get("clim_key")

            for s in sorted_steps:
                target_prev = s - interval_h
                if target_prev <= 0:
                    prev_arr = results.get(0, np.zeros_like(results[s]))
                    actual_span_h = max(1, s)
                else:
                    candidates = [st for st in sorted_steps if st <= target_prev]
                    prev_s = max(candidates) if candidates else None
                    prev_arr = results[prev_s] if prev_s is not None else np.zeros_like(results[s])
                    actual_span_h = max(1, s - (prev_s or 0))

                diff = np.maximum(0.0, results[s] - prev_arr)
                if is_precip_anom and clim_key:
                    clim_mm = get_climatology_grid(clim_key, target_date, CHOSEN_RUN, s, diff.shape)
                    if actual_span_h < interval_h:
                        clim_mm = clim_mm * (actual_span_h / float(interval_h))
                    anom_in = (diff - clim_mm) * 0.0393701
                    diff_results[s] = normalize_array(anom_in, param_config)
                else:
                    diff_results[s] = normalize_array(diff, param_config)
            results = diff_results
        elif is_accum:
            results = {s: normalize_array(results[s], param_config) for s in sorted_steps}

    frame_arrays = [results[s] for s in sorted_steps]
    ptype_arrays = [ptype_results.get(s) for s in sorted_steps]
    steps_written = sorted_steps

    if not frame_arrays:
        print(f"❌ [{param_config['id']}] No frames processed. Exiting pipeline.")
        return None

    t0 = time.perf_counter()
    if contour_steps and "run_contours" in patterns:
        contour_binary = assemble_contour_file(contour_steps)
        compressed_contours = gzip.compress(contour_binary, compresslevel=6)

        if len(compressed_contours) >= 100:
            master_contours = {
                "model": MODEL_NAME,
                "parameter": param_config["id"],
                "run": f"{CHOSEN_RUN}z",
                "date": target_date,
                "steps": {
                    str(step): {
                        "type": "FeatureCollection",
                        "features": [
                            {
                                "type": "Feature",
                                "geometry": {"type": "MultiLineString", "coordinates": []},
                                "properties": props,
                            }
                            for props in contour_steps[step]["props"]
                        ],
                    }
                    for step in sorted(contour_steps)
                },
            }

            run_contour_filename = patterns["run_contours"].format(
                model=MODEL_NAME, param=param_config["id"], date=target_date, run=CHOSEN_RUN.lower()
            )
            run_binary_filename = run_contour_filename.replace(".json", ".bin.gz")
            master_contours["binary"] = {
                "format": CONTOUR_FORMAT,
                "scale": CONTOUR_COORD_SCALE,
                "file": run_binary_filename,
            }

            print(
                f"  📦 [{param_config['id']}] Contours: "
                f"{len(contour_binary)/1e6:.2f} MB raw -> {len(compressed_contours)/1e6:.2f} MB gzip"
            )

            with open(os.path.join(output_dist_dir, run_contour_filename), "w") as f:
                json.dump(master_contours, f, separators=(",", ":"))
            with open(os.path.join(output_dist_dir, run_binary_filename), "wb") as f:
                f.write(compressed_contours)

            if "latest_contours" in patterns:
                latest_contour_filename = patterns["latest_contours"].format(
                    model=MODEL_NAME, param=param_config["id"]
                )
                with open(os.path.join(output_dist_dir, latest_contour_filename), "w") as f:
                    json.dump(master_contours, f, separators=(",", ":"))
    phases["contour_file"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    chunks, frame_w, frame_h = build_volume_chunks(
        frame_arrays,
        steps_written,
        model_name=MODEL_NAME,
        param_config=param_config,
        target_date=target_date,
        chosen_run=CHOSEN_RUN,
        ptype_arrays=ptype_arrays if (ptype_results and param_config.get("id") == "prate") else None,
    )

    manifest_chunks = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=GZIP_THREADS) as gz_pool:
        gz_futures = []
        for chunk in chunks:
            filename = chunk["manifest_data"]["file"]
            filepath = os.path.join(output_dist_dir, filename)

            if filename.endswith(".bin"):
                gz_futures.append(gz_pool.submit(_gzip_to_file, filepath, chunk["array"].tobytes()))
                ptype_filename = chunk["manifest_data"].get("ptype_file")
                if ptype_filename and "ptype_array" in chunk:
                    gz_futures.append(
                        gz_pool.submit(
                            _gzip_to_file,
                            os.path.join(output_dist_dir, ptype_filename),
                            chunk["ptype_array"].tobytes(),
                        )
                    )
            elif filename.endswith(".webp"):
                cv2.imwrite(filepath, chunk["array"], [int(cv2.IMWRITE_WEBP_QUALITY), 101])
            else:
                cv2.imwrite(filepath, chunk["array"], [int(cv2.IMWRITE_PNG_COMPRESSION), 6])

            manifest_chunks.append(chunk["manifest_data"])

        for fut in gz_futures:
            fut.result()
    phases["volumes+gzip"] = time.perf_counter() - t0

    manifest = {
        "model": MODEL_NAME,
        "parameter": param_config["id"],
        "name": param_config.get("name", param_config["id"]),
        "unit": param_config.get("unit", ""),
        "scaling": param_config.get("scaling", {}),
        "run": f"{CHOSEN_RUN}z",
        "date": target_date,
        "init_time": init_time_iso,
        "type": "volume_chunked",
        "total_frames": len(steps_written),
        "frame_width": frame_w,
        "frame_height": frame_h,
        "temp_min_k": param_config.get("min_val", param_config.get("scaling", {}).get("min_val", 0.0)),
        "temp_max_k": param_config.get("max_val", param_config.get("scaling", {}).get("max_val", 255.0)),
        "chunks": manifest_chunks,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat() + "Z",
    }

    run_manifest_filename = patterns["run_manifest"].format(
        model=MODEL_NAME, param=param_config["id"], date=target_date, run=CHOSEN_RUN.lower()
    )
    manifest_files_to_write = ["manifest.json", run_manifest_filename]

    if "latest_manifest" in patterns:
        latest_manifest_filename = patterns["latest_manifest"].format(
            model=MODEL_NAME, param=param_config["id"]
        )
        manifest_files_to_write.append(latest_manifest_filename)

    for m_fname in manifest_files_to_write:
        m_path = os.path.join(output_dist_dir, m_fname)
        with open(m_path, "w") as f:
            json.dump(manifest, f, indent=2)

    print(f"\n🎉 [{param_config['id']}] Assets ready in {output_dist_dir}/")

    if do_upload:
        t0 = time.perf_counter()
        upload_to_huggingface(output_dist_dir)
        phases["hf_upload"] = time.perf_counter() - t0
        try:
            shutil.rmtree(output_dist_dir)
            print(f"  ✅ [{param_config['id']}] Cleanup complete.")
        except Exception as e:
            print(f"  ❌ [{param_config['id']}] Failed to delete temp directory: {e}")

    _print_timing(param_config["id"], phases, time.perf_counter() - t_total)
    return output_dist_dir


if __name__ == "__main__":
    target_params = []
    custom_run = os.environ.get("MODEL_RUN") or os.environ.get("RUN")
    custom_date = os.environ.get("MODEL_DATE") or os.environ.get("DATE")
    run_prune = True

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in ("--run", "-r") and i + 1 < len(args):
            custom_run = args[i + 1]
            i += 2
        elif arg.startswith("--run="):
            custom_run = arg.split("=", 1)[1]
            i += 1
        elif arg in ("--date", "-d") and i + 1 < len(args):
            custom_date = args[i + 1]
            i += 2
        elif arg.startswith("--date="):
            custom_date = arg.split("=", 1)[1]
            i += 1
        elif arg == "--prune":
            run_prune = True
            i += 1
        elif arg == "--no-prune":
            run_prune = False
            i += 1
        elif re.match(r"^(00|06|12|18)z?$", arg.lower()):
            custom_run = arg
            i += 1
        else:
            target_params.append(arg)
            i += 1

    if not target_params:
        if os.path.exists(CONFIG_FILE_PATH):
            with open(CONFIG_FILE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                all_keys = list(data.get("parameters", {}).keys())
                all_set = set(all_keys)
                ordered = []
                for pair in PRIORITY_PARAM_PAIRS:
                    for pk in pair:
                        if pk in all_set and pk not in ordered:
                            ordered.append(pk)
                for pk in all_keys:
                    if pk not in ordered:
                        ordered.append(pk)
                target_params = ordered
        else:
            target_params = ["2t"]

    # Lock run date/cycle once up front so long batches never drift across a UTC hour boundary
    final_run, final_date = resolve_run_cycle(custom_run, custom_date)

    print(f"🚀 Launching GFS Pipeline ({len(target_params)} params) for {final_date} {final_run}z: {target_params}")

    batch_size = MAX_CONCURRENT_PARAMS
    t_run = time.perf_counter()

    for i in range(0, len(target_params), batch_size):
        batch = target_params[i:i + batch_size]
        batch_num = (i // batch_size) + 1
        total_batches = math.ceil(len(target_params) / batch_size)
        t_batch = time.perf_counter()

        print(f"\n📦 [Batch {batch_num}/{total_batches}] Running {len(batch)} parameter(s) concurrently: {batch}")

        pair_folders = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(batch)) as executor:
            futures = {
                executor.submit(run_master_pipeline, param, final_run, final_date, False): param
                for param in batch
            }
            for future in concurrent.futures.as_completed(futures):
                param = futures[future]
                try:
                    out_dir = future.result()
                    if out_dir:
                        pair_folders.append(out_dir)
                    print(f"✅ Finished parameter: {param}")
                except Exception as e:
                    print(f"❌ Error processing parameter '{param}': {e}")

        if pair_folders:
            t_up = time.perf_counter()
            upload_pair_to_huggingface(pair_folders, label="_".join(batch))
            print(f"⏱️ Paired upload {batch} took {time.perf_counter() - t_up:.1f}s", flush=True)

        print(f"⏱️ Batch {batch_num}/{total_batches} took {time.perf_counter() - t_batch:.1f}s", flush=True)

    print("\n🎉 ALL GFS PARAMETERS COMPLETED SUCCESSFULLY!")
    if run_prune:
        t_p = time.perf_counter()
        prune_old_huggingface_runs(days_to_keep=3)
        print(f"⏱️ prune {time.perf_counter() - t_p:.1f}s | pipeline total {time.perf_counter() - t_run:.1f}s", flush=True)
    else:
        print(f"⏱️ prune skipped (--no-prune) | pipeline total {time.perf_counter() - t_run:.1f}s", flush=True)
