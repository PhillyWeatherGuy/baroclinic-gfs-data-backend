import os
import shutil
import datetime
import glob
import json
import math
import sys
import re
import time
import random
import threading
import contextlib
import functools
import concurrent.futures
import xml.etree.ElementTree as ET
import numpy as np
import xarray as xr
import cv2
import requests
import contourpy
import gzip
import struct
import diagnostics as diag
import cube_packer

os.environ["GDAL_NUM_THREADS"] = "ALL_CPUS"
os.environ.setdefault("TQDM_DISABLE", "1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

# ---------------------------------------------------------------------------
# GFS Live Hour-by-Hour Chunked Pipeline
# - All 4 GFS cycles (00/06/12/18z) run to 384h:
#   3-hourly 0..144h (49 steps) + 6-hourly 150..384h (40 steps) = 89 steps.
# - Fixed 10-step chunks (9 immutable chunks total: 0..7 have 10 steps, 8 has 9).
# - Processes forecast hours live as they land on AWS S3 (including out-of-order
#   arrivals), deduplicates GRIB byte-range downloads across all params in this
#   runner's batch, and pushes ONE atomic Hugging Face commit per 10-hour chunk.
# ---------------------------------------------------------------------------
MODEL_NAME = "gfs"
HF_REPO_ID = "PhillyWeatherGuy/baroclinic-gfs-data"
CLIM_HF_REPO = "PhillyWeatherGuy/baroclinic-climatology"
CLIM_CACHE_DIR = os.path.join("/tmp", "baroclinic_clim_cache")
CONFIG_FILE_PATH = os.path.join("config", "parametersGFS.json")

FORECAST_STEPS = list(range(0, 145, 3)) + list(range(150, 385, 6))  # 89 steps
CHUNK_SIZE = 10
CHUNK_DEFS = [
    FORECAST_STEPS[i:i + CHUNK_SIZE]
    for i in range(0, len(FORECAST_STEPS), CHUNK_SIZE)
]  # 9 chunks: 0..8

# Live polling & timeout knobs (override via env vars without code changes)
S3_BUCKET_URL = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
POLL_INTERVAL_SEC = int(os.environ.get("GFS_POLL_INTERVAL_SEC", "20"))
INITIAL_WAIT_TIMEOUT_SEC = int(os.environ.get("GFS_INITIAL_WAIT_SEC", "2400"))   # 40 min waiting for F000
IDLE_WAIT_TIMEOUT_SEC = int(os.environ.get("GFS_IDLE_WAIT_SEC", "1200"))         # 20 min with zero new hours
GAP_SKIP_TIMEOUT_SEC = int(os.environ.get("GFS_GAP_SKIP_SEC", "900"))            # 15 min for a skipped mid-run hour

MAX_DOWNLOAD_WORKERS = int(os.environ.get("MAX_WORKERS", "12"))
GZIP_LEVEL = 6
GZIP_THREADS = 4

CONTOUR_COORD_SCALE = 1000
CONTOUR_FORMAT = "CTV2"
INT16_MAX = 32767
GRID_SHAPE = (721, 1440)

TARGET_DATE = None
TARGET_RUN = None

_CLIM_LOCK = threading.Lock()
CLIMATOLOGY_CACHE = {}

TIMINGS = {}
_T_LOCK = threading.Lock()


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


def load_all_parameter_configs():
    if os.path.exists(CONFIG_FILE_PATH):
        with open(CONFIG_FILE_PATH, "r", encoding="utf-8") as f:
            return json.load(f).get("parameters", {})
    raise FileNotFoundError(f"Config not found: {CONFIG_FILE_PATH}")


def resolve_run_cycle(custom_run=None, custom_date=None):
    if custom_run and custom_date:
        return str(custom_run).zfill(2), str(custom_date)
    if TARGET_DATE and TARGET_RUN:
        return str(TARGET_RUN).zfill(2), str(TARGET_DATE)

    now_utc = datetime.datetime.now(datetime.timezone.utc)
    hr = now_utc.hour
    # GFS F000 begins posting ~3h25m after cycle time (03:25, 09:25, 15:25, 21:25 UTC)
    if hr >= 21:
        return "18", now_utc.strftime("%Y%m%d")
    elif hr >= 15:
        return "12", now_utc.strftime("%Y%m%d")
    elif hr >= 9:
        return "06", now_utc.strftime("%Y%m%d")
    elif hr >= 3:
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
def extract_contour_levels(raw_arr, contours_config=None, contour_settings=None):
    if not contours_config:
        return []
    try:
        contour_settings = contour_settings or {}
        coarsen_stride = max(1, int(contour_settings.get("coarsen_stride", 1)))
        blur_kernel = tuple(contour_settings.get("blur_kernel", (5, 5)))
        blur_sigma = float(contour_settings.get("blur_sigma", 1.2))

        working_arr = np.nan_to_num(raw_arr, nan=0.0).astype(np.float32)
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
# Normalizer & HF ERA5 Valid-Time Climatology
# ---------------------------------------------------------------------------
def normalize_array(raw_arr, param_config):
    scaling = param_config.get("scaling", {})
    mode = scaling.get("mode", "linear")

    if mode == "piecewise" and "val_points" in scaling and "byte_points" in scaling:
        multiplier = scaling.get("unit_multiplier", 1.0)
        v = np.nan_to_num(raw_arr, nan=0.0) * multiplier
        return np.interp(v, scaling["val_points"], scaling["byte_points"]).astype(np.uint8)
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


def _sample_clim_at_dt(clim_key, dt_utc, target_shape=GRID_SHAPE):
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


def get_climatology_grid(clim_key, target_date, chosen_run, step, target_shape=GRID_SHAPE):
    td = str(target_date)
    init_dt = datetime.datetime(
        int(td[:4]), int(td[4:6]), int(td[6:8]), int(chosen_run), 0, tzinfo=datetime.timezone.utc
    )
    valid_dt = init_dt + datetime.timedelta(hours=int(step))
    return _sample_clim_at_dt(clim_key, valid_dt, target_shape=target_shape)


# ---------------------------------------------------------------------------
# AWS S3 Discovery & Per-Hour Deduplicated Byte-Range GRIB2 Fetcher
# ---------------------------------------------------------------------------
SFC_SEARCH_MAP = {
    "2t": ":TMP:2 m above ground:",
    "t2m": ":TMP:2 m above ground:",
    "2d": ":DPT:2 m above ground:",
    "aptmp": ":APTMP:2 m above ground:",
    "10u": ":UGRD:10 m above ground:",
    "10v": ":VGRD:10 m above ground:",
    "gust": ":GUST:surface:",
    "weasd": ":WEASD:surface:",
    "asnow": ":WEASD:surface:",
    "snod": ":SNOD:surface:",
    "tp": ":APCP:surface:0-",
    "apcp": ":APCP:surface:0-",
    "prate": ":PRATE:surface:",
    "pwat": ":PWAT:entire atmosphere",
    "cape": ":CAPE:surface:",
    "msl": ":PRMSL:mean sea level:",
    "crain": ":CRAIN:surface:",
    "csnow": ":CSNOW:surface:",
    "cfrzr": ":CFRZR:surface:",
    "cicep": ":CICEP:surface:",
    "tcc": ":TCDC:entire atmosphere:",
    "lcc": ":LCDC:low cloud layer:",
    "mcc": ":MCDC:middle cloud layer:",
    "hcc": ":HCDC:high cloud layer:",
    **cube_packer.CUBE_SFC_SEARCH,
}

PL_NAME_MAP = {
    "t": "TMP",
    "u": "UGRD",
    "v": "VGRD",
    "gh": "HGT",
    "z": "HGT",
    "absv": "ABSV",
    "relv": "ABSV",
    "r": "RH",
    "w": "VVEL",
    "q": "SPFH",
}

# Fields that do not exist in GFS F000 analysis files
F000_ABSENT_FIELDS = {
    ("sfc", "tp", None),
    ("sfc", "prate", None),
    ("sfc", "crain", None),
    ("sfc", "csnow", None),
    ("sfc", "cfrzr", None),
    ("sfc", "cicep", None),
    ("sfc", "tcc", None),
    ("sfc", "lcc", None),
    ("sfc", "mcc", None),
    ("sfc", "hcc", None),
} | cube_packer.CUBE_F000_ABSENT


def canonical_field_key(levtype, grib_key, level=None):
    k = str(grib_key).lower()
    if levtype == "pl":
        if k == "z":
            k = "gh"
        elif k == "relv":
            k = "absv"
        return ("pl", k, int(level))
    else:
        if k == "2t":
            k = "t2m"
        elif k == "apcp":
            k = "tp"
        elif k == "asnow":
            k = "weasd"
        return ("sfc", k, None)


def field_key_to_search(field_key):
    levtype, k, lvl = field_key
    if levtype == "pl":
        name = PL_NAME_MAP.get(k, k.upper())
        return f":{name}:{lvl} mb:"
    return SFC_SEARCH_MAP.get(k, f":{k.upper()}:")


def list_available_s3_steps(session, target_date, chosen_run, target_steps_set):
    """
    Single ListObjectsV2 query against noaa-gfs-bdp-pds.
    Returns sorted set of forecast hours where BOTH .fFFF and .fFFF.idx exist.
    """
    run_str = str(chosen_run).zfill(2)
    prefix = f"gfs.{target_date}/{run_str}/atmos/gfs.t{run_str}z.pgrb2.0p25.f"
    data_steps = set()
    idx_steps = set()
    pat = re.compile(r"pgrb2\.0p25\.f(\d{3})(\.idx)?$")

    continuation = None
    for _ in range(10):
        params = {"list-type": "2", "prefix": prefix}
        if continuation:
            params["continuation-token"] = continuation
        try:
            r = session.get(S3_BUCKET_URL, params=params, timeout=20)
            if r.status_code != 200:
                return set()
            root = ET.fromstring(r.content)
            ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
            for el in root.findall(".//s3:Key", ns) or root.findall(".//Key"):
                m = pat.search(el.text or "")
                if not m:
                    continue
                st = int(m.group(1))
                if st not in target_steps_set:
                    continue
                if m.group(2):
                    idx_steps.add(st)
                else:
                    data_steps.add(st)
            trunc = root.find(".//s3:IsTruncated", ns)
            if trunc is None:
                trunc = root.find(".//IsTruncated")
            if trunc is not None and (trunc.text or "").lower() == "true":
                tok = root.find(".//s3:NextContinuationToken", ns)
                if tok is None:
                    tok = root.find(".//NextContinuationToken")
                continuation = tok.text if tok is not None else None
                if not continuation:
                    break
            else:
                break
        except Exception as e:
            print(f"  ⚠️ S3 list error: {e}", flush=True)
            return set()

    return data_steps & idx_steps


def _parse_idx_entries(idx_text):
    lines = [ln for ln in idx_text.splitlines() if ln.strip()]
    entries = []
    for i, line in enumerate(lines):
        parts = line.split(":")
        if len(parts) < 5:
            continue
        try:
            start = int(parts[1])
        except ValueError:
            continue
        end = ""
        if i + 1 < len(lines):
            next_parts = lines[i + 1].split(":")
            if len(next_parts) >= 2:
                try:
                    end = str(int(next_parts[1]) - 1)
                except ValueError:
                    end = ""
        entries.append((start, end, line))
    return entries


def _find_idx_range(entries, search_str, field_key):
    matches = [e for e in entries if search_str in e[2]]
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0][0], matches[0][1]
    # Prefer avg record for PRATE if both instant and avg exist
    if field_key == ("sfc", "prate", None):
        for m in matches:
            if "ave" in m[2] or "avg" in m[2]:
                return m[0], m[1]
    # For APCP:surface:0-, matches at f003/f006 are duplicated identically; take first
    return matches[0][0], matches[0][1]


def _decode_single_grib_bytes(raw_bytes, tmp_dir, tag):
    """Writes one single GRIB2 message to /tmp, decodes to (arr_f32, lats, lons), deletes file."""
    path = os.path.join(tmp_dir, f"{tag}_{threading.get_ident()}.grib2")
    try:
        with open(path, "wb") as f:
            f.write(raw_bytes)
        with xr.open_dataset(
            path,
            engine="cfgrib",
            backend_kwargs={"errors": "ignore", "indexpath": ""},
        ) as ds:
            if not ds.data_vars:
                return None, None, None
            if "lon" in ds.coords:
                ds = ds.rename({"lon": "longitude"})
            if "lat" in ds.coords:
                ds = ds.rename({"lat": "latitude"})
            ds = ds.sortby("latitude", ascending=False)
            if float(ds.longitude.max()) > 180.0:
                ds = ds.assign_coords(longitude=(((ds.longitude + 180.0) % 360.0) - 180.0)).sortby("longitude")
            vname = list(ds.data_vars)[0]
            arr = np.squeeze(ds[vname].values).astype(np.float32)
            lats = ds.latitude.values.astype(np.float32)
            lons = ds.longitude.values.astype(np.float32)
            return arr, lats, lons
    finally:
        if os.path.exists(path):
            try:
                os.remove(path)
            except Exception:
                pass


def collect_required_fields_for_params(param_configs, step, enable_cubes=False):
    """Returns set of canonical field keys needed across all params in this runner at `step`."""
    fields = set()
    if enable_cubes:
        for fk in cube_packer.get_cube_required_fields():
            if step == 0 and fk in F000_ABSENT_FIELDS:
                continue
            fields.add(fk)
    for cfg in param_configs.values():
        pid = cfg["id"].lower()
        derived = cfg.get("derived")

        # Main raster fields
        if derived == "kuchera_snow":
            fields.add(canonical_field_key("sfc", "weasd"))
            for lvl in (1000, 925, 850, 700, 600, 500):
                fields.add(canonical_field_key("pl", "t", lvl))
        elif derived == "snow_depth":
            fields.add(canonical_field_key("sfc", "snod"))
        elif derived == "fzra":
            if step > 0:
                fields.add(canonical_field_key("sfc", "tp"))
                fields.add(canonical_field_key("sfc", "cfrzr"))
        elif derived in ("temp_adv_fronto", "sepv_layer", "theta_2pvu"):
            lvls = cfg.get("levelist", [])
            lvls = lvls if isinstance(lvls, list) else [lvls]
            for lvl in lvls:
                for p in ("t", "u", "v"):
                    fields.add(canonical_field_key("pl", p, lvl))
        elif derived in ("q_vector", "q_div_layer"):
            lvls = cfg.get("levelist", [])
            lvls = lvls if isinstance(lvls, list) else [lvls]
            for lvl in lvls:
                fields.add(canonical_field_key("pl", "t", lvl))
                fields.add(canonical_field_key("pl", "gh", lvl))
        elif derived in ("ivt", "moisture_transport"):
            lvls = cfg.get("levelist", [])
            lvls = lvls if isinstance(lvls, list) else [lvls]
            for lvl in lvls:
                for p in ("q", "u", "v"):
                    fields.add(canonical_field_key("pl", p, lvl))
        else:
            gp = cfg["grib_param"]
            gp_list = gp if isinstance(gp, list) else [gp]
            levtype = cfg.get("levtype", "sfc")
            lvls = cfg.get("levelist")
            if levtype == "pl":
                lvl_list = lvls if isinstance(lvls, list) else [lvls]
                for p in gp_list:
                    for lvl in lvl_list:
                        fields.add(canonical_field_key("pl", p, lvl))
            else:
                for p in gp_list:
                    fk = canonical_field_key("sfc", p)
                    # Skip APCP at F000 (always 0 accumulation)
                    if step == 0 and fk == ("sfc", "tp", None):
                        continue
                    fields.add(fk)

        # Ptype source (prate)
        ptype_src = cfg.get("ptype_source")
        if ptype_src and step > 0:
            for p in ptype_src.get("grib_params", []):
                fields.add(canonical_field_key("sfc", p))

        # Contour sources
        c_srcs = cfg.get("contour_sources") or ([cfg["contour_source"]] if cfg.get("contour_source") else [])
        for cs in c_srcs:
            c_lev = cs.get("levtype", "sfc")
            c_gp = cs["grib_param"]
            c_gp_list = c_gp if isinstance(c_gp, list) else [c_gp]
            if c_lev == "pl":
                c_lvls = cs.get("levelist", [])
                c_lvls = c_lvls if isinstance(c_lvls, list) else [c_lvls]
                for p in c_gp_list:
                    for lvl in c_lvls:
                        fields.add(canonical_field_key("pl", p, lvl))
            else:
                for p in c_gp_list:
                    fields.add(canonical_field_key("sfc", p))

    return fields


@timed("fetch_hour")
def fetch_hour_fields(target_date, chosen_run, step, needed_fields, tmp_dir):
    """
    Downloads the .idx once and fetches all unique required GRIB2 byte ranges
    for `step` in parallel, decoding each field exactly once.
    Returns (field_arrays_dict, lats, lons, missing_in_idx_set, failed_fields_set).
    """
    run_str = str(chosen_run).zfill(2)
    base_pgrb2 = f"{S3_BUCKET_URL}/gfs.{target_date}/{run_str}/atmos/gfs.t{run_str}z.pgrb2.0p25.f{step:03d}"
    base_pgrb2b = f"{S3_BUCKET_URL}/gfs.{target_date}/{run_str}/atmos/gfs.t{run_str}z.pgrb2b.0p25.f{step:03d}"

    with requests.Session() as sess:
        r_idx = sess.get(f"{base_pgrb2}.idx", timeout=20)
        if r_idx.status_code != 200:
            return {}, None, None, set(), set(needed_fields)
        entries_main = _parse_idx_entries(r_idx.text)

        entries_b = None
        fetch_plan = []
        missing_in_idx = set()

        for fk in sorted(needed_fields, key=str):
            s_str = field_key_to_search(fk)
            rng = _find_idx_range(entries_main, s_str, fk)
            if rng is not None:
                fetch_plan.append((fk, base_pgrb2, rng[0], rng[1]))
            else:
                if entries_b is None:
                    try:
                        rb = sess.get(f"{base_pgrb2b}.idx", timeout=15)
                        entries_b = _parse_idx_entries(rb.text) if rb.status_code == 200 else []
                    except Exception:
                        entries_b = []
                rng_b = _find_idx_range(entries_b, s_str, fk)
                if rng_b is not None:
                    fetch_plan.append((fk, base_pgrb2b, rng_b[0], rng_b[1]))
                else:
                    missing_in_idx.add(fk)

    field_arrays = {}
    failed_fields = set()
    lats_out = None
    lons_out = None
    lock = threading.Lock()
    tls = threading.local()

    def _get_sess():
        if not hasattr(tls, "s"):
            tls.s = requests.Session()
        return tls.s

    def _fetch_one(item):
        fk, url, start, end = item
        headers = {"Range": f"bytes={start}-{end}"}
        tag = f"f{step:03d}_{fk[0]}_{fk[1]}_{fk[2]}"
        for attempt in range(3):
            try:
                resp = _get_sess().get(url, headers=headers, timeout=30)
                if resp.status_code in (200, 206) and resp.content:
                    arr, lats, lons = _decode_single_grib_bytes(resp.content, tmp_dir, tag)
                    if arr is not None:
                        return fk, arr, lats, lons
            except Exception:
                pass
            time.sleep(0.6 * (attempt + 1))
        return fk, None, None, None

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_DOWNLOAD_WORKERS) as pool:
        for fk, arr, lats, lons in pool.map(_fetch_one, fetch_plan):
            if arr is not None:
                with lock:
                    field_arrays[fk] = arr
                    if lats_out is None:
                        lats_out = lats
                        lons_out = lons
            else:
                failed_fields.add(fk)

    return field_arrays, lats_out, lons_out, missing_in_idx, failed_fields


# ---------------------------------------------------------------------------
# Per-Parameter Hour Evaluation (Independent + Sequential Input Extraction)
# ---------------------------------------------------------------------------
def is_sequential_param(cfg):
    pid = cfg["id"].lower()
    return bool(
        cfg.get("is_snow")
        or cfg.get("interval_hours")
        or cfg.get("is_max_accum")
        or cfg.get("derived") in ("kuchera_snow", "fzra", "snow_depth")
        or pid in ("tp", "asnow")
    )


def compute_step_contours(cfg, fields):
    """Extracts and CTV2-packs contours for `cfg` at a single step from decoded `fields`."""
    c_srcs = cfg.get("contour_sources") or ([cfg["contour_source"]] if cfg.get("contour_source") else [])
    all_levels = []

    if c_srcs:
        for cs in c_srcs:
            c_type = cs.get("type")
            c_defs = cs.get("contours", cfg.get("contours", []))
            c_set = cs.get("contours_settings", cfg.get("contours_settings"))
            if c_type == "thickness":
                z500 = fields.get(canonical_field_key("pl", "gh", 500))
                z1000 = fields.get(canonical_field_key("pl", "gh", 1000))
                if z500 is not None and z1000 is not None:
                    thick_dam = (z500 - z1000) / 10.0
                    all_levels.extend(extract_contour_levels(thick_dam, c_defs, c_set))
            else:
                c_lev = cs.get("levtype", "sfc")
                c_gp = cs["grib_param"]
                c_lvl = cs.get("levelist")
                arr = fields.get(canonical_field_key(c_lev, c_gp, c_lvl))
                if arr is not None:
                    unit = cs.get("unit", "")
                    if unit == "dam" or str(c_gp).lower() in ("gh", "hgt", "z"):
                        arr = arr / 10.0
                    elif unit in ("mb", "hPa") or str(c_gp).lower() in ("msl", "mslp"):
                        arr = arr / 100.0
                    all_levels.extend(extract_contour_levels(arr, c_defs, c_set))
    elif cfg.get("contours") and cfg.get("derived") != "temp_adv_fronto":
        # Direct scalar contour (e.g. 2t 32°F freezing line)
        gp = cfg["grib_param"]
        fk = canonical_field_key(cfg.get("levtype", "sfc"), gp, cfg.get("levelist"))
        arr = fields.get(fk)
        if arr is not None:
            all_levels.extend(extract_contour_levels(arr, cfg["contours"], cfg.get("contours_settings")))

    return pack_step(all_levels) if all_levels else None


def evaluate_independent_param_step(cfg, fields, lats, lons, target_date, chosen_run, step):
    """
    Computes (frame_uint8, packed_contours, ptype_uint8) for one non-sequential param at `step`.
    Returns (None, None, None) if required fields are unavailable.
    """
    pid = cfg["id"].lower()
    derived = cfg.get("derived")

    # Derived spatial diagnostics
    if derived == "temp_adv_fronto":
        lvl = int(cfg["levelist"][0] if isinstance(cfg["levelist"], list) else cfg["levelist"])
        t = fields.get(("pl", "t", lvl))
        u = fields.get(("pl", "u", lvl))
        v = fields.get(("pl", "v", lvl))
        if t is None or u is None or v is None:
            return None, None, None
        adv, fronto = diag.compute_temp_advection_and_frontogenesis(t, u, v, lats, lons)
        c_lvls = extract_contour_levels(fronto, cfg.get("contours", []), cfg.get("contours_settings"))
        return normalize_array(adv, cfg), (pack_step(c_lvls) if c_lvls else None), None

    if derived == "q_vector":
        lvl = int(cfg["levelist"][0] if isinstance(cfg["levelist"], list) else cfg["levelist"])
        t = fields.get(("pl", "t", lvl))
        hgt = fields.get(("pl", "gh", lvl))
        if t is None or hgt is None:
            return None, None, None
        q_mag, _ = diag.compute_q_vector(t, hgt * diag.GRAVITY, lvl, lats, lons)
        return normalize_array(q_mag, cfg), None, None

    if derived == "q_div_layer":
        lvls = [int(l) for l in cfg["levelist"]]
        divs = []
        for l in lvls:
            t = fields.get(("pl", "t", l))
            hgt = fields.get(("pl", "gh", l))
            if t is None or hgt is None:
                return None, None, None
            divs.append(diag.compute_q_vector(t, hgt * diag.GRAVITY, l, lats, lons)[1])
        mean_div = np.mean(np.stack(divs, axis=0), axis=0)
        return normalize_array(mean_div, cfg), None, None

    if derived in ("ivt", "moisture_transport"):
        lvls = [int(l) for l in cfg["levelist"]]
        q_d, u_d, v_d = {}, {}, {}
        for l in lvls:
            q_a = fields.get(("pl", "q", l))
            u_a = fields.get(("pl", "u", l))
            v_a = fields.get(("pl", "v", l))
            if q_a is None or u_a is None or v_a is None:
                return None, None, None
            q_d[l], u_d[l], v_d[l] = q_a, u_a, v_a
        val = diag.compute_ivt_or_layer_transport(q_d, u_d, v_d, lvls, as_mean_gkg_ms=False)
        return normalize_array(val, cfg), None, None

    if derived == "sepv_layer":
        lvls = [int(l) for l in cfg["levelist"]]
        p_bot, p_top = max(lvls), min(lvls)
        req = [
            fields.get(("pl", "t", p_bot)), fields.get(("pl", "u", p_bot)), fields.get(("pl", "v", p_bot)),
            fields.get(("pl", "t", p_top)), fields.get(("pl", "u", p_top)), fields.get(("pl", "v", p_top)),
        ]
        if any(a is None for a in req):
            return None, None, None
        sepv = diag.compute_layer_sepv(req[0], req[1], req[2], p_bot, req[3], req[4], req[5], p_top, lats, lons)
        return normalize_array(sepv, cfg), None, None

    if derived == "theta_2pvu":
        lvls = [int(l) for l in cfg["levelist"]]
        t_d, u_d, v_d = {}, {}, {}
        for l in lvls:
            t_a = fields.get(("pl", "t", l))
            u_a = fields.get(("pl", "u", l))
            v_a = fields.get(("pl", "v", l))
            if t_a is None or u_a is None or v_a is None:
                return None, None, None
            t_d[l], u_d[l], v_d[l] = t_a, u_a, v_a
        th = diag.compute_2pvu_theta(t_d, u_d, v_d, lvls, lats, lons, target_pvu=2.0)
        return normalize_array(th, cfg), None, None

    # Special scalar / vector direct fields
    if pid == "prate":
        packed = compute_step_contours(cfg, fields)
        pr = fields.get(("sfc", "prate", None))
        if pr is None:
            if step == 0:
                zero_u8 = np.zeros(GRID_SHAPE, dtype=np.uint8)
                return zero_u8, packed, np.zeros(GRID_SHAPE, dtype=np.uint8)
            return None, None, None
        frame_u8 = normalize_array(pr, cfg)
        ptype_arr = np.zeros(frame_u8.shape, dtype=np.uint8)
        crain = fields.get(("sfc", "crain", None))
        csnow = fields.get(("sfc", "csnow", None))
        cfrzr = fields.get(("sfc", "cfrzr", None))
        cicep = fields.get(("sfc", "cicep", None))
        if crain is not None:
            ptype_arr[crain >= 0.5] = 1
        ice_mask = np.zeros(frame_u8.shape, dtype=bool)
        if cfrzr is not None:
            ice_mask |= (cfrzr >= 0.5)
        if cicep is not None:
            ice_mask |= (cicep >= 0.5)
        ptype_arr[ice_mask] = 3
        if csnow is not None:
            ptype_arr[csnow >= 0.5] = 5
        ptype_arr[frame_u8 <= 0] = 0
        return frame_u8, packed, ptype_arr

    if pid.startswith("lr700_500"):
        t7 = fields.get(("pl", "t", 700))
        t5 = fields.get(("pl", "t", 500))
        z7 = fields.get(("pl", "gh", 700))
        z5 = fields.get(("pl", "gh", 500))
        if any(a is None for a in (t7, t5, z7, z5)):
            return None, None, None
        dz_km = np.maximum(0.5, (z5 - z7) / 1000.0)
        raw = -(t5 - t7) / dz_km
    else:
        gp = cfg["grib_param"]
        levtype = cfg.get("levtype", "sfc")
        lvl = cfg.get("levelist")

        if isinstance(gp, list) and len(gp) == 2 and {g.lower() for g in gp} in ({"u", "v"}, {"10u", "10v"}):
            u = fields.get(canonical_field_key(levtype, gp[0], lvl))
            v = fields.get(canonical_field_key(levtype, gp[1], lvl))
            if u is None or v is None:
                return None, None, None
            raw = np.hypot(u, v)
        elif isinstance(lvl, list) and pid.startswith("omega"):
            arrs = [fields.get(canonical_field_key("pl", gp, l)) for l in lvl]
            if any(a is None for a in arrs):
                return None, None, None
            raw = np.mean(np.stack(arrs, axis=0), axis=0)
        else:
            raw = fields.get(canonical_field_key(levtype, gp, lvl))
            if raw is None:
                return None, None, None

        # Relative vorticity from GFS native ABSV: zeta = (eta - f) * sign(lat)
        if pid in ("pva", "vo850", "vo700") or str(gp).lower() in ("absv", "relv"):
            f = (2.0 * diag.OMEGA_EARTH * np.sin(np.deg2rad(lats)))[:, None].astype(np.float32)
            raw = (raw - f) * np.sign(lats)[:, None].astype(np.float32)

        # Auto-scale cloud cover if ever fractional (0..1)
        if pid in ("tcc", "lcc", "mcc", "hcc"):
            if float(np.nanmax(raw)) <= 1.5:
                raw = raw * 100.0

    # Valid-time anomaly subtraction (HF ERA5 climatology)
    if cfg.get("is_anomaly") or pid.endswith("_anom"):
        clim_key = cfg.get("clim_key")
        anom_kind = cfg.get("anom_kind", "height")
        clim = get_climatology_grid(clim_key, target_date, chosen_run, step, raw.shape)
        if anom_kind == "height":
            raw = raw - clim  # GFS HGT is already in meters (gpm)
        elif anom_kind == "mslp":
            raw = (raw / 100.0) - clim
        elif anom_kind == "pwat":
            raw = (raw - clim) * 0.0393701
        elif anom_kind == "wind":
            raw = (raw - clim) * 1.943844
        else:
            raw = raw - clim
    elif cfg.get("unit") == "dam" or str(cfg.get("grib_param", "")).lower() in ("gh", "hgt"):
        raw = raw / 10.0
    elif cfg.get("unit") in ("mb", "hPa") or str(cfg.get("grib_param", "")).lower() in ("msl", "mslp"):
        raw = raw / 100.0

    packed = compute_step_contours(cfg, fields)
    return normalize_array(raw, cfg), packed, None


# ---------------------------------------------------------------------------
# Out-of-Order-Safe Sequential State Machine (WEASD Snow, Kuchera, APCP,
# Precip Anomalies, FZRA, Snow Depth, Max Gust)
# ---------------------------------------------------------------------------
class SequentialCoordinator:
    """
    Stages raw per-step float32/uint8 inputs to disk in /tmp so forecast hours
    arriving out of order (e.g. F108 before F102) are processed in exact
    chronological order once the frontier advances through F102.
    """

    def __init__(self, seq_param_configs, target_date, chosen_run, tmp_dir):
        self.configs = seq_param_configs
        self.target_date = target_date
        self.chosen_run = chosen_run
        self.cache_dir = os.path.join(tmp_dir, "seq_cache")
        os.makedirs(self.cache_dir, exist_ok=True)

        pids = set(seq_param_configs.keys())
        self.has_asnow = any(c.get("is_snow") and not c.get("derived") for c in seq_param_configs.values())
        self.has_kuchera = any(c.get("derived") == "kuchera_snow" for c in seq_param_configs.values())
        self.has_tp = any(
            (not c.get("is_snow")) and (not c.get("derived")) and (c.get("grib_param") == "tp")
            for c in seq_param_configs.values()
        )
        self.has_fzra = any(c.get("derived") == "fzra" for c in seq_param_configs.values())
        self.has_sdepth = any(c.get("derived") == "snow_depth" for c in seq_param_configs.values())
        self.has_max_gust = any(c.get("is_max_accum") for c in seq_param_configs.values())

        # Max lookback windows (in hours) for disk pruning
        self.tp_lookback = max(
            [c.get("interval_hours", 0) for c in seq_param_configs.values() if c.get("grib_param") == "tp" and not c.get("derived")] or [0]
        )
        self.asnow_lookback = max(
            [c.get("interval_hours", 0) for c in seq_param_configs.values() if c.get("is_snow") and not c.get("derived")] or [0]
        )
        self.kuchera_lookback = max(
            [c.get("interval_hours", 0) for c in seq_param_configs.values() if c.get("derived") == "kuchera_snow"] or [0]
        )
        self.fzra_lookback = max(
            [c.get("interval_hours", 0) for c in seq_param_configs.values() if c.get("derived") == "fzra"] or [0]
        )
        self.sdepth_lookback = max(
            [c.get("interval_hours", 0) for c in seq_param_configs.values() if c.get("derived") == "snow_depth"] or [0]
        )

        # Running frontier states
        self.asnow_prev_weasd = None
        self.asnow_accum = None
        self.asnow_history_steps = []

        self.kuchera_prev_weasd_in = None
        self.kuchera_accum_in = None
        self.kuchera_history_steps = []

        self.tp_history_steps = []

        self.fzra_prev_apcp_in = None
        self.fzra_accum_in = None
        self.fzra_history_steps = []

        self.sdepth_base0_in = None
        self.sdepth_history_steps = []

        self.running_max_gust = None

    def _path(self, kind, step):
        return os.path.join(self.cache_dir, f"{kind}_f{step:03d}.npy")

    def _save(self, kind, step, arr):
        np.save(self._path(kind, step), arr)

    def _load(self, kind, step):
        p = self._path(kind, step)
        if os.path.exists(p):
            return np.load(p)
        return None

    def _rm(self, kind, step):
        p = self._path(kind, step)
        if os.path.exists(p):
            try:
                os.remove(p)
            except Exception:
                pass

    def _prune_history(self, kind, history_steps, cur_step, lookback_h):
        if lookback_h <= 0 or not history_steps:
            # Keep nothing older than cur_step
            for old_s in list(history_steps):
                if old_s < cur_step:
                    self._rm(kind, old_s)
                    history_steps.remove(old_s)
            return
        # Keep the newest step <= cur_step - lookback_h and everything newer
        cutoff = cur_step - lookback_h
        cands = [st for st in history_steps if st <= cutoff]
        keep_from = max(cands) if cands else (history_steps[0] if history_steps else cur_step)
        for old_s in list(history_steps):
            if old_s < keep_from:
                self._rm(kind, old_s)
                history_steps.remove(old_s)

    def stage_step_inputs(self, step, fields):
        """
        Extracts raw sequential inputs from `fields` for `step` and writes to /tmp.
        Returns True if every required sequential input for this batch was staged.
        """
        ok = True
        if self.has_asnow or self.has_kuchera:
            weasd = fields.get(("sfc", "weasd", None))
            if weasd is None:
                ok = False
            else:
                self._save("raw_weasd", step, np.nan_to_num(weasd, nan=0.0).astype(np.float32))

        if self.has_kuchera:
            t_lvls = {}
            for lvl in (1000, 925, 850, 700, 600, 500):
                t_a = fields.get(("pl", "t", lvl))
                if t_a is None:
                    ok = False
                    break
                t_lvls[lvl] = t_a
            if len(t_lvls) == 6:
                self._save("raw_slr", step, diag.compute_kuchera_slr(t_lvls))

        if self.has_tp or self.has_fzra:
            if step == 0:
                self._save("raw_apcp", 0, np.zeros(GRID_SHAPE, dtype=np.float32))
            else:
                apcp = fields.get(("sfc", "tp", None))
                if apcp is None:
                    ok = False
                else:
                    self._save("raw_apcp", step, np.nan_to_num(apcp, nan=0.0).astype(np.float32))

        if self.has_fzra:
            if step == 0:
                self._save("raw_cfrzr", 0, np.zeros(GRID_SHAPE, dtype=np.uint8))
            else:
                cfrzr = fields.get(("sfc", "cfrzr", None))
                if cfrzr is None:
                    ok = False
                else:
                    self._save("raw_cfrzr", step, (np.nan_to_num(cfrzr, nan=0.0) >= 0.5).astype(np.uint8))

        if self.has_sdepth:
            snod = fields.get(("sfc", "snod", None))
            if snod is None:
                ok = False
            else:
                snod_in = np.maximum(0.0, np.nan_to_num(snod, nan=0.0)).astype(np.float32) * 39.3701
                self._save("raw_snod_in", step, snod_in)

        if self.has_max_gust:
            gust = fields.get(("sfc", "gust", None))
            if gust is None:
                ok = False
            else:
                self._save("raw_gust", step, np.nan_to_num(gust, nan=0.0).astype(np.float32))

        return ok

    def advance_step(self, step):
        """
        Advances all sequential states strictly in chronological order for `step`.
        Returns dict {pid: uint8_frame} for every sequential parameter in this batch.
        """
        out = {}

        # 1. WEASD 10:1 Snowfall (exact original GFS formula: cumulative positive WEASD increases)
        if self.has_asnow:
            weasd = self._load("raw_weasd", step)
            if weasd is not None:
                if self.asnow_prev_weasd is None:
                    self.asnow_accum = np.zeros_like(weasd, dtype=np.float32)
                    self.asnow_prev_weasd = weasd.copy()
                else:
                    delta = np.maximum(0.0, weasd - self.asnow_prev_weasd)
                    self.asnow_prev_weasd = weasd
                    self.asnow_accum = self.asnow_accum + delta

                if self.asnow_lookback > 0:
                    self._save("cum_asnow", step, self.asnow_accum)
                    self.asnow_history_steps.append(step)

                for pid, cfg in self.configs.items():
                    if not (cfg.get("is_snow") and not cfg.get("derived")):
                        continue
                    ih = cfg.get("interval_hours")
                    if ih:
                        target_prev = step - ih
                        if target_prev <= 0:
                            base = np.zeros_like(self.asnow_accum)
                        else:
                            cands = [st for st in self.asnow_history_steps if st <= target_prev]
                            base = self._load("cum_asnow", max(cands)) if cands else np.zeros_like(self.asnow_accum)
                        out[pid] = normalize_array(np.maximum(0.0, self.asnow_accum - base), cfg)
                    else:
                        out[pid] = normalize_array(self.asnow_accum, cfg)

                self._prune_history("cum_asnow", self.asnow_history_steps, step, self.asnow_lookback)

        # 2. Kuchera Snowfall (exact same WEASD positive increases * Kuchera SLR)
        if self.has_kuchera:
            weasd = self._load("raw_weasd", step)
            slr = self._load("raw_slr", step)
            if weasd is not None and slr is not None:
                weasd_in = weasd * 0.0393701
                if self.kuchera_prev_weasd_in is None:
                    self.kuchera_accum_in = np.zeros_like(weasd_in, dtype=np.float32)
                    self.kuchera_prev_weasd_in = weasd_in.copy()
                else:
                    inc_in = np.maximum(0.0, weasd_in - self.kuchera_prev_weasd_in) * slr
                    self.kuchera_prev_weasd_in = weasd_in
                    self.kuchera_accum_in = self.kuchera_accum_in + inc_in

                if self.kuchera_lookback > 0:
                    self._save("cum_kuchera", step, self.kuchera_accum_in)
                    self.kuchera_history_steps.append(step)

                for pid, cfg in self.configs.items():
                    if cfg.get("derived") != "kuchera_snow":
                        continue
                    ih = cfg.get("interval_hours")
                    if ih:
                        target_prev = step - ih
                        if target_prev <= 0:
                            base = np.zeros_like(self.kuchera_accum_in)
                        else:
                            cands = [st for st in self.kuchera_history_steps if st <= target_prev]
                            base = self._load("cum_kuchera", max(cands)) if cands else np.zeros_like(self.kuchera_accum_in)
                        out[pid] = normalize_array(np.maximum(0.0, self.kuchera_accum_in - base), cfg)
                    else:
                        out[pid] = normalize_array(self.kuchera_accum_in, cfg)

                self._prune_history("cum_kuchera", self.kuchera_history_steps, step, self.kuchera_lookback)
                self._rm("raw_slr", step)

        # Clean up raw_weasd after both asnow and kuchera consumed it
        if self.has_asnow or self.has_kuchera:
            self._rm("raw_weasd", step)

        # 3. Total Precip, 6h/24h Precip, and 5d/7d/10d Precip Anomalies (GFS APCP in mm)
        if self.has_tp:
            apcp = self._load("raw_apcp", step)
            if apcp is not None:
                if self.tp_lookback > 0:
                    self._save("hist_apcp", step, apcp)
                    self.tp_history_steps.append(step)

                for pid, cfg in self.configs.items():
                    if not ((not cfg.get("is_snow")) and (not cfg.get("derived")) and cfg.get("grib_param") == "tp"):
                        continue
                    ih = cfg.get("interval_hours")
                    if ih:
                        target_prev = step - ih
                        if target_prev <= 0:
                            prev_arr = np.zeros_like(apcp)
                            actual_span_h = max(1, step)
                        else:
                            cands = [st for st in self.tp_history_steps if st <= target_prev]
                            prev_s = max(cands) if cands else None
                            prev_arr = self._load("hist_apcp", prev_s) if prev_s is not None else np.zeros_like(apcp)
                            actual_span_h = max(1, step - (prev_s or 0))
                        diff_mm = np.maximum(0.0, apcp - prev_arr)
                        if cfg.get("anom_kind") == "precip_window" and cfg.get("clim_key"):
                            clim_mm = get_climatology_grid(
                                cfg["clim_key"], self.target_date, self.chosen_run, step, diff_mm.shape
                            )
                            if actual_span_h < ih:
                                clim_mm = clim_mm * (actual_span_h / float(ih))
                            anom_in = (diff_mm - clim_mm) * 0.0393701
                            out[pid] = normalize_array(anom_in, cfg)
                        else:
                            out[pid] = normalize_array(diff_mm, cfg)
                    else:
                        out[pid] = normalize_array(apcp, cfg)

                self._prune_history("hist_apcp", self.tp_history_steps, step, self.tp_lookback)

        # 4. Freezing Rain (APCP increments masked by native CFRZR)
        if self.has_fzra:
            apcp = self._load("raw_apcp", step)
            cfrzr = self._load("raw_cfrzr", step)
            if apcp is not None and cfrzr is not None:
                apcp_in = apcp * 0.0393701
                if self.fzra_prev_apcp_in is None:
                    self.fzra_accum_in = np.zeros_like(apcp_in, dtype=np.float32)
                    self.fzra_prev_apcp_in = apcp_in.copy()
                else:
                    inc_in = np.maximum(0.0, apcp_in - self.fzra_prev_apcp_in) * cfrzr
                    self.fzra_prev_apcp_in = apcp_in
                    self.fzra_accum_in = self.fzra_accum_in + inc_in

                if self.fzra_lookback > 0:
                    self._save("cum_fzra", step, self.fzra_accum_in)
                    self.fzra_history_steps.append(step)

                for pid, cfg in self.configs.items():
                    if cfg.get("derived") != "fzra":
                        continue
                    ih = cfg.get("interval_hours")
                    if ih:
                        target_prev = step - ih
                        if target_prev <= 0:
                            base = np.zeros_like(self.fzra_accum_in)
                        else:
                            cands = [st for st in self.fzra_history_steps if st <= target_prev]
                            base = self._load("cum_fzra", max(cands)) if cands else np.zeros_like(self.fzra_accum_in)
                        out[pid] = normalize_array(np.maximum(0.0, self.fzra_accum_in - base), cfg)
                    else:
                        out[pid] = normalize_array(self.fzra_accum_in, cfg)

                self._prune_history("cum_fzra", self.fzra_history_steps, step, self.fzra_lookback)
                self._rm("raw_cfrzr", step)

        if self.has_tp or self.has_fzra:
            self._rm("raw_apcp", step)

        # 5. Snow Depth Change (native GFS SNOD in inches)
        if self.has_sdepth:
            snod_in = self._load("raw_snod_in", step)
            if snod_in is not None:
                if self.sdepth_base0_in is None:
                    self.sdepth_base0_in = snod_in.copy()
                if self.sdepth_lookback > 0:
                    self._save("hist_snod", step, snod_in)
                    self.sdepth_history_steps.append(step)

                for pid, cfg in self.configs.items():
                    if cfg.get("derived") != "snow_depth":
                        continue
                    ih = cfg.get("interval_hours")
                    if ih:
                        target_prev = step - ih
                        if target_prev <= 0:
                            base = self.sdepth_base0_in
                        else:
                            cands = [st for st in self.sdepth_history_steps if st <= target_prev]
                            base = self._load("hist_snod", max(cands)) if cands else self.sdepth_base0_in
                        out[pid] = normalize_array(np.maximum(0.0, snod_in - base), cfg)
                    else:
                        out[pid] = normalize_array(np.maximum(0.0, snod_in - self.sdepth_base0_in), cfg)

                self._prune_history("hist_snod", self.sdepth_history_steps, step, self.sdepth_lookback)
                self._rm("raw_snod_in", step)

        # 6. Accum. Max 10m Wind Gust
        if self.has_max_gust:
            gust = self._load("raw_gust", step)
            if gust is not None:
                if self.running_max_gust is None:
                    self.running_max_gust = gust.copy()
                else:
                    self.running_max_gust = np.maximum(self.running_max_gust, gust)
                for pid, cfg in self.configs.items():
                    if cfg.get("is_max_accum"):
                        out[pid] = normalize_array(self.running_max_gust, cfg)
                self._rm("raw_gust", step)

        return out


# ---------------------------------------------------------------------------
# Hugging Face Atomic Batch Upload + Retry + 3-Day Pruning
# ---------------------------------------------------------------------------
def upload_staging_to_huggingface(staging_dir, commit_message, batch_index=0):
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print(f"⚠️ HF_TOKEN not set; skipping upload ({commit_message}).", flush=True)
        return True

    all_files = [
        fname for fname in os.listdir(staging_dir)
        if os.path.isfile(os.path.join(staging_dir, fname))
    ]
    if not all_files:
        return True

    asset_tuples = [(os.path.join(staging_dir, f), f) for f in all_files if not f.endswith(".json")]
    json_tuples = [(os.path.join(staging_dir, f), f) for f in all_files if f.endswith(".json")]

    from huggingface_hub import batch_bucket_files

    max_attempts = 8
    for attempt in range(1, max_attempts + 1):
        try:
            t0 = time.perf_counter()
            if asset_tuples:
                batch_bucket_files(bucket_id=HF_REPO_ID, add=asset_tuples, token=hf_token)
            if json_tuples:
                batch_bucket_files(bucket_id=HF_REPO_ID, add=json_tuples, token=hf_token)
            print(f"  🤗 Uploaded to HF bucket ({commit_message}) in {time.perf_counter() - t0:.1f}s", flush=True)
            return True
        except Exception as e:
            wait_s = min(60.0, (2.0 ** min(attempt, 5)) + random.uniform(1.0, 4.0))
            print(f"  ⚠️ HF bucket upload attempt {attempt}/{max_attempts} failed ({e}); retrying in {wait_s:.1f}s...", flush=True)
            time.sleep(wait_s)

    print(f"  ❌ HF bucket upload permanently failed after {max_attempts} attempts: {commit_message}", flush=True)
    return False


def prune_old_huggingface_runs(repo_id=HF_REPO_ID, days_to_keep=3):
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        return

    cutoff_date = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days_to_keep)
    cutoff_int = int(cutoff_date.strftime("%Y%m%d"))
    print(f"\n🧹 Checking for Hugging Face Bucket GFS runs older than {cutoff_date.strftime('%Y-%m-%d')} (>{days_to_keep} days)...")

    try:
        from huggingface_hub import list_bucket_tree, delete_bucket_files
        all_files = [
            item.path
            for item in list_bucket_tree(bucket_id=repo_id, token=hf_token)
            if getattr(item, "type", "file") == "file"
        ]
        files_to_delete = []
        for fname in all_files:
            match = re.search(r"_(\d{8})_", fname)
            if match and int(match.group(1)) < cutoff_int:
                files_to_delete.append(fname)

        if files_to_delete:
            print(f"  🗑️ Deleting {len(files_to_delete)} expired files...")
            delete_bucket_files(bucket_id=repo_id, delete=files_to_delete, token=hf_token)
            print("  ✅ Pruning complete!")
        else:
            print("  ✨ No expired files found.")
    except Exception as e:
        print(f"  ⚠️ Could not prune old Hugging Face bucket files: {e}")



# ---------------------------------------------------------------------------
# Chunk Sealing & Single-Commit Staging
# ---------------------------------------------------------------------------
def seal_and_commit_chunks(
    chunk_indices,
    param_configs,
    ready_frames,
    ready_ptypes,
    contour_steps_by_param,
    published_chunks,
    target_date,
    chosen_run,
    batch_name,
    batch_index,
    cube_coord=None,
):
    """
    Seals all chunks in `chunk_indices` across every parameter in `param_configs`
    and uploads them in ONE single atomic Hugging Face commit.
    Uses versioned contour binary names (_c{last_chunk}.bin.gz) so Cloudflare's
    1-year immutable cache never serves stale partial-run contours.
    """
    last_chunk_idx = max(chunk_indices)
    init_time_iso = f"{target_date[:4]}-{target_date[4:6]}-{target_date[6:]}T{chosen_run}:00:00Z"
    staging_dir = f"stage_{re.sub(r'[^a-zA-Z0-9_]+', '_', batch_name)}_c{chunk_indices[0]}_{last_chunk_idx}"

    if os.path.exists(staging_dir):
        shutil.rmtree(staging_dir, ignore_errors=True)
    os.makedirs(staging_dir, exist_ok=True)

    gz_tasks = []
    written_params = 0

    try:
        for pid, cfg in param_configs.items():
            patterns = cfg["filename_patterns"]
            param_got_new_chunk = False
            frame_w, frame_h = GRID_SHAPE[1], GRID_SHAPE[0]

            for c_idx in chunk_indices:
                c_steps = CHUNK_DEFS[c_idx]
                avail_steps = [s for s in c_steps if s in ready_frames[pid]]
                if not avail_steps:
                    continue

                frames = [ready_frames[pid].pop(s) for s in avail_steps]
                frame_h, frame_w = frames[0].shape
                vol_arr = np.stack(frames, axis=0).astype(np.uint8)

                vol_filename = patterns["volume"].format(
                    model=MODEL_NAME,
                    param=pid,
                    date=target_date,
                    run=chosen_run,
                    chunk_idx=c_idx,
                )
                gz_tasks.append((os.path.join(staging_dir, vol_filename), vol_arr.tobytes()))

                chunk_manifest = {
                    "file": vol_filename,
                    "forecast_steps": avail_steps,
                    "frame_count": len(avail_steps),
                }

                # Ptype companion volume (prate)
                if pid == "prate":
                    pt_list = [ready_ptypes.pop(s, None) for s in avail_steps]
                    if all(p is not None for p in pt_list):
                        pt_filename = vol_filename.replace("_volume_", "_ptype_volume_")
                        pt_arr = np.stack(pt_list, axis=0).astype(np.uint8)
                        gz_tasks.append((os.path.join(staging_dir, pt_filename), pt_arr.tobytes()))
                        chunk_manifest["ptype_file"] = pt_filename

                published_chunks[pid].append(chunk_manifest)
                param_got_new_chunk = True

            if not param_got_new_chunk:
                continue

            written_params += 1

            # Cumulative versioned contour binary + updated JSON pointers
            c_steps_map = contour_steps_by_param.get(pid)
            if c_steps_map and "run_contours" in patterns:
                c_bin = assemble_contour_file(c_steps_map)
                c_gz = gzip.compress(c_bin, compresslevel=6)
                if len(c_gz) >= 100:
                    run_c_json = patterns["run_contours"].format(
                        model=MODEL_NAME, param=pid, date=target_date, run=chosen_run.lower()
                    )
                    # Versioned binary filename prevents Cloudflare immutable cache collision
                    run_c_bin = run_c_json.replace(".json", f"_c{last_chunk_idx}.bin.gz")
                    master_contours = {
                        "model": MODEL_NAME,
                        "parameter": pid,
                        "run": f"{chosen_run}z",
                        "date": target_date,
                        "binary": {
                            "format": CONTOUR_FORMAT,
                            "scale": CONTOUR_COORD_SCALE,
                            "file": run_c_bin,
                        },
                        "steps": {
                            str(st): {
                                "type": "FeatureCollection",
                                "features": [
                                    {
                                        "type": "Feature",
                                        "geometry": {"type": "MultiLineString", "coordinates": []},
                                        "properties": props,
                                    }
                                    for props in c_steps_map[st]["props"]
                                ],
                            }
                            for st in sorted(c_steps_map)
                        },
                    }
                    with open(os.path.join(staging_dir, run_c_bin), "wb") as f:
                        f.write(c_gz)
                    with open(os.path.join(staging_dir, run_c_json), "w", encoding="utf-8") as f:
                        json.dump(master_contours, f, separators=(",", ":"))
                    if "latest_contours" in patterns:
                        latest_c_json = patterns["latest_contours"].format(model=MODEL_NAME, param=pid)
                        with open(os.path.join(staging_dir, latest_c_json), "w", encoding="utf-8") as f:
                            json.dump(master_contours, f, separators=(",", ":"))

            # Manifests (cumulative chunks 0..last_chunk_idx)
            total_frames = sum(c["frame_count"] for c in published_chunks[pid])
            manifest = {
                "model": MODEL_NAME,
                "parameter": pid,
                "name": cfg.get("name", pid),
                "unit": cfg.get("unit", ""),
                "scaling": cfg.get("scaling", {}),
                "run": f"{chosen_run}z",
                "date": target_date,
                "init_time": init_time_iso,
                "type": "volume_chunked",
                "total_frames": total_frames,
                "frame_width": frame_w,
                "frame_height": frame_h,
                "temp_min_k": cfg.get("min_val", cfg.get("scaling", {}).get("min_val", 0.0)),
                "temp_max_k": cfg.get("max_val", cfg.get("scaling", {}).get("max_val", 255.0)),
                "chunks": published_chunks[pid],
                "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat() + "Z",
            }
            run_m = patterns["run_manifest"].format(
                model=MODEL_NAME, param=pid, date=target_date, run=chosen_run.lower()
            )
            latest_m = patterns["latest_manifest"].format(model=MODEL_NAME, param=pid)
            for mf in (run_m, latest_m):
                with open(os.path.join(staging_dir, mf), "w", encoding="utf-8") as f:
                    json.dump(manifest, f, indent=2)

        cube_tiles_written = 0
        if cube_coord is not None:
            cube_tiles_written = cube_coord.seal_chunks_into_staging(
                chunk_indices, CHUNK_DEFS, staging_dir, gzip_threads=GZIP_THREADS
            )

        if written_params == 0 and cube_tiles_written == 0:
            return True

        t_gz = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=GZIP_THREADS) as pool:
            futs = [pool.submit(_gzip_to_file, path, raw) for path, raw in gz_tasks]
            for fut in futs:
                fut.result()
        gz_dt = time.perf_counter() - t_gz

        max_step = CHUNK_DEFS[last_chunk_idx][-1]
        c_label = f"c{chunk_indices[0]}" if len(chunk_indices) == 1 else f"c{chunk_indices[0]}-c{last_chunk_idx}"
        msg = f"GFS {target_date} {chosen_run}z [{batch_name}] {c_label} (thru F{max_step:03d}, {written_params} params)"
        print(f"\n📦 Sealing {msg} (gzip {len(gz_tasks)} bins in {gz_dt:.1f}s)...", flush=True)
        return upload_staging_to_huggingface(staging_dir, msg, batch_index=batch_index)
    finally:
        if os.path.exists(staging_dir):
            shutil.rmtree(staging_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Main Live Hour-by-Hour Pipeline Loop
# ---------------------------------------------------------------------------
def run_live_gfs_pipeline(
    target_param_keys,
    target_date,
    chosen_run,
    batch_name="gfs",
    batch_index=0,
    run_prune=False,
):
    all_configs = load_all_parameter_configs()
    param_configs = {}
    for pk in target_param_keys:
        if pk not in all_configs:
            print(f"⚠️ Skipping unknown parameter: {pk}")
            continue
        param_configs[pk] = all_configs[pk]

    if not param_configs:
        print("❌ No valid parameters to process.")
        return

    indep_configs = {k: v for k, v in param_configs.items() if not is_sequential_param(v)}
    seq_configs = {k: v for k, v in param_configs.items() if is_sequential_param(v)}

    tmp_dir = os.path.join("/tmp", f"gfs_live_{re.sub(r'[^a-zA-Z0-9_]+', '_', batch_name)}_{target_date}_{chosen_run}z")
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)

    seq_coord = SequentialCoordinator(seq_configs, target_date, chosen_run, tmp_dir) if seq_configs else None
    enable_cubes = (batch_index == 3)
    cube_coord = (
        cube_packer.CubeCoordinator(MODEL_NAME, target_date, chosen_run, GRID_SHAPE, tmp_dir)
        if enable_cubes else None
    )

    ready_frames = {pid: {} for pid in param_configs}
    ready_ptypes = {}
    contour_steps_by_param = {pid: {} for pid in param_configs}
    published_chunks = {pid: [] for pid in param_configs}

    target_steps_set = set(FORECAST_STEPS)
    fetched_steps = set()            # Steps fully downloaded & staged (indep + seq inputs ready)
    skipped_steps = set()            # Steps permanently skipped due to gap timeout
    later_seen_since = {}            # step -> monotonic time when a strictly later step first appeared on S3
    step_retry_after = {}            # step -> monotonic time before next retry after transient failure

    frontier_idx = 0                 # Next chronological index in FORECAST_STEPS to advance sequential state
    next_chunk_to_seal = 0           # Next chunk index 0..8 waiting to be sealed

    t_pipeline_start = time.perf_counter()
    start_mono = time.monotonic()
    last_progress_mono = start_mono
    poll_num = 0

    print(
        f"🚀 GFS Live Hour-by-Hour Pipeline | Run: {target_date} {chosen_run}z | "
        f"Batch: {batch_name} (idx={batch_index}) | {len(param_configs)} params "
        f"({len(indep_configs)} indep, {len(seq_configs)} seq) | {len(FORECAST_STEPS)} steps in {len(CHUNK_DEFS)} chunks",
        flush=True,
    )

    try:
        with requests.Session() as list_session:
            while next_chunk_to_seal < len(CHUNK_DEFS):
                poll_num += 1
                now_mono = time.monotonic()

                # 1. Discover all forecast hours currently published on AWS S3
                avail_s3 = list_available_s3_steps(list_session, target_date, chosen_run, target_steps_set)
                max_avail = max(avail_s3) if avail_s3 else -1

                # Track out-of-order gap timers: if a later hour exists on S3 while an earlier hour does not
                for s in FORECAST_STEPS:
                    if s in fetched_steps or s in skipped_steps or s in avail_s3:
                        later_seen_since.pop(s, None)
                    elif max_avail > s:
                        later_seen_since.setdefault(s, now_mono)
                        if (now_mono - later_seen_since[s]) >= GAP_SKIP_TIMEOUT_SEC:
                            print(
                                f"  ⏭️ [{batch_name}] Gap timeout ({GAP_SKIP_TIMEOUT_SEC}s) for F{s:03d} "
                                f"while F{max_avail:03d} is live; marking F{s:03d} skipped.",
                                flush=True,
                            )
                            skipped_steps.add(s)

                # 2. Process every newly available hour immediately (even out of order!)
                to_process = sorted(
                    s for s in avail_s3
                    if s not in fetched_steps
                    and s not in skipped_steps
                    and now_mono >= step_retry_after.get(s, 0.0)
                )

                processed_any_this_round = False
                for step in to_process:
                    t_step = time.perf_counter()
                    needed = collect_required_fields_for_params(param_configs, step, enable_cubes=enable_cubes)
                    fields, lats, lons, missing_idx, failed = fetch_hour_fields(
                        target_date, chosen_run, step, needed, tmp_dir
                    )

                    if lats is None:
                        step_retry_after[step] = time.monotonic() + POLL_INTERVAL_SEC
                        print(f"  ⏳ [{batch_name}] F{step:03d} failed to fetch/decode; will retry.", flush=True)
                        continue

                    # Ignore expected F000-absent fields
                    unexpected_missing = (
                        missing_idx - F000_ABSENT_FIELDS if step == 0 else missing_idx
                    )
                    if failed:
                        step_retry_after[step] = time.monotonic() + POLL_INTERVAL_SEC
                        print(
                            f"  ⚠️ [{batch_name}] F{step:03d} transient failures on {len(failed)} field(s); retrying next poll.",
                            flush=True,
                        )
                        continue

                    # Evaluate independent params for this step
                    indep_ok = True
                    for pid, cfg in indep_configs.items():
                        if step in ready_frames[pid]:
                            continue
                        frame_u8, packed, ptype_u8 = evaluate_independent_param_step(
                            cfg, fields, lats, lons, target_date, chosen_run, step
                        )
                        if frame_u8 is not None:
                            ready_frames[pid][step] = frame_u8
                            if packed and packed["props"]:
                                contour_steps_by_param[pid][step] = packed
                            if pid == "prate" and ptype_u8 is not None:
                                ready_ptypes[step] = ptype_u8
                        else:
                            # Cloud layers genuinely don't exist at F000
                            if step == 0 and pid in ("tcc", "lcc", "mcc", "hcc"):
                                continue
                            indep_ok = False

                    # Stage sequential raw inputs to /tmp
                    seq_ok = True
                    if seq_coord is not None:
                        seq_ok = seq_coord.stage_step_inputs(step, fields)

                    # Stage vertical sounding/cross-section cube step to /tmp
                    if cube_coord is not None:
                        cube_coord.stage_step(step, fields)

                    # Release raw float32 GRIB arrays immediately
                    fields.clear()

                    if indep_ok and seq_ok:
                        fetched_steps.add(step)
                        step_retry_after.pop(step, None)
                        processed_any_this_round = True
                        last_progress_mono = time.monotonic()
                        print(
                            f"  ⚡ [{batch_name}] F{step:03d} ready in {time.perf_counter() - t_step:.1f}s "
                            f"({len(fetched_steps)}/{len(FORECAST_STEPS)} hrs)",
                            flush=True,
                        )
                    else:
                        # Retry if some fields weren't populated yet, unless gap-timed-out
                        if unexpected_missing and max_avail > step:
                            later_seen_since.setdefault(step, time.monotonic())
                            if (time.monotonic() - later_seen_since[step]) >= GAP_SKIP_TIMEOUT_SEC:
                                print(
                                    f"  ⏭️ [{batch_name}] Accepting partial F{step:03d} after gap timeout "
                                    f"(missing idx fields: {len(unexpected_missing)}).",
                                    flush=True,
                                )
                                fetched_steps.add(step)
                                processed_any_this_round = True
                                last_progress_mono = time.monotonic()
                                continue
                        step_retry_after[step] = time.monotonic() + POLL_INTERVAL_SEC
                        print(
                            f"  ⏳ [{batch_name}] F{step:03d} incomplete (missing_idx={len(unexpected_missing)}); will retry.",
                            flush=True,
                        )

                    # Advance chronological sequential frontier immediately as steps land
                    while frontier_idx < len(FORECAST_STEPS):
                        f_step = FORECAST_STEPS[frontier_idx]
                        if f_step in fetched_steps:
                            if seq_coord is not None:
                                seq_out = seq_coord.advance_step(f_step)
                                for pid, frame_u8 in seq_out.items():
                                    ready_frames[pid][f_step] = frame_u8
                            frontier_idx += 1
                        elif f_step in skipped_steps:
                            frontier_idx += 1
                        else:
                            break

                    # Check if one or more complete 10-hour chunks are ready to seal!
                    sealable = []
                    while next_chunk_to_seal < len(CHUNK_DEFS):
                        chunk_end_idx = min(len(FORECAST_STEPS), (next_chunk_to_seal + 1) * CHUNK_SIZE)
                        if frontier_idx >= chunk_end_idx:
                            sealable.append(next_chunk_to_seal)
                            next_chunk_to_seal += 1
                        else:
                            break

                    if sealable:
                        seal_and_commit_chunks(
                            sealable,
                            param_configs,
                            ready_frames,
                            ready_ptypes,
                            contour_steps_by_param,
                            published_chunks,
                            target_date,
                            chosen_run,
                            batch_name,
                            batch_index,
                            cube_coord=cube_coord,
                        )

                # Also advance frontier & seal if a gap timeout just unblocked a chunk
                while frontier_idx < len(FORECAST_STEPS):
                    f_step = FORECAST_STEPS[frontier_idx]
                    if f_step in fetched_steps:
                        if seq_coord is not None:
                            seq_out = seq_coord.advance_step(f_step)
                            for pid, frame_u8 in seq_out.items():
                                ready_frames[pid][f_step] = frame_u8
                        frontier_idx += 1
                    elif f_step in skipped_steps:
                        frontier_idx += 1
                    else:
                        break

                sealable = []
                while next_chunk_to_seal < len(CHUNK_DEFS):
                    chunk_end_idx = min(len(FORECAST_STEPS), (next_chunk_to_seal + 1) * CHUNK_SIZE)
                    if frontier_idx >= chunk_end_idx:
                        sealable.append(next_chunk_to_seal)
                        next_chunk_to_seal += 1
                    else:
                        break

                if sealable:
                    seal_and_commit_chunks(
                        sealable,
                        param_configs,
                        ready_frames,
                        ready_ptypes,
                        contour_steps_by_param,
                        published_chunks,
                        target_date,
                        chosen_run,
                        batch_name,
                        batch_index,
                        cube_coord=cube_coord,
                    )

                if next_chunk_to_seal >= len(CHUNK_DEFS):
                    break

                # 3. Check overall initial / idle timeouts
                now_mono = time.monotonic()
                if not fetched_steps:
                    elapsed_init = now_mono - start_mono
                    if elapsed_init >= INITIAL_WAIT_TIMEOUT_SEC:
                        print(
                            f"⏰ [{batch_name}] Timed out after {elapsed_init:.0f}s waiting for "
                            f"GFS {target_date} {chosen_run}z to begin posting on S3.",
                            flush=True,
                        )
                        break
                    if poll_num == 1 or poll_num % 3 == 0:
                        print(
                            f"  ⏳ [{batch_name}] Waiting for GFS {target_date} {chosen_run}z F000 on S3 "
                            f"({elapsed_init:.0f}s / {INITIAL_WAIT_TIMEOUT_SEC}s)...",
                            flush=True,
                        )
                elif not processed_any_this_round:
                    idle_s = now_mono - last_progress_mono
                    if idle_s >= IDLE_WAIT_TIMEOUT_SEC:
                        print(
                            f"⏰ [{batch_name}] No new forecast hours for {idle_s:.0f}s "
                            f"({len(fetched_steps)}/{len(FORECAST_STEPS)} collected); flushing remaining chunks.",
                            flush=True,
                        )
                        # Advance frontier past any trailing fetched hours and flush final partial chunk
                        while frontier_idx < len(FORECAST_STEPS):
                            f_step = FORECAST_STEPS[frontier_idx]
                            if f_step in fetched_steps and seq_coord is not None:
                                for pid, frame_u8 in seq_coord.advance_step(f_step).items():
                                    ready_frames[pid][f_step] = frame_u8
                            frontier_idx += 1
                        remaining_chunks = list(range(next_chunk_to_seal, len(CHUNK_DEFS)))
                        if remaining_chunks:
                            seal_and_commit_chunks(
                                remaining_chunks,
                                param_configs,
                                ready_frames,
                                ready_ptypes,
                                contour_steps_by_param,
                                published_chunks,
                                target_date,
                                chosen_run,
                                batch_name,
                                batch_index,
                                cube_coord=cube_coord,
                            )
                        break
                    if poll_num % 3 == 0:
                        next_step = FORECAST_STEPS[frontier_idx] if frontier_idx < len(FORECAST_STEPS) else -1
                        print(
                            f"  ⏳ [{batch_name}] Waiting on F{next_step:03d} for chunk {next_chunk_to_seal} "
                            f"(fetched {len(fetched_steps)}/{len(FORECAST_STEPS)}, idle {idle_s:.0f}s/{IDLE_WAIT_TIMEOUT_SEC}s)...",
                            flush=True,
                        )

                if not processed_any_this_round:
                    time.sleep(POLL_INTERVAL_SEC)
    finally:
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)

    total_dt = time.perf_counter() - t_pipeline_start
    print(
        f"\n🎉 [{batch_name}] GFS {target_date} {chosen_run}z finished in {total_dt/60.0:.1f} min "
        f"({len(fetched_steps)}/{len(FORECAST_STEPS)} hrs, {next_chunk_to_seal}/{len(CHUNK_DEFS)} chunks sealed).",
        flush=True,
    )

    if run_prune:
        prune_old_huggingface_runs(days_to_keep=3)


if __name__ == "__main__":
    target_params = []
    custom_run = None
    custom_date = None
    batch_name = "gfs"
    batch_index = 0
    run_prune = False

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--run" and i + 1 < len(args):
            custom_run = args[i + 1]
            i += 2
        elif args[i] == "--date" and i + 1 < len(args):
            custom_date = args[i + 1]
            i += 2
        elif args[i] == "--batch-name" and i + 1 < len(args):
            batch_name = args[i + 1]
            i += 2
        elif args[i] == "--batch-index" and i + 1 < len(args):
            batch_index = int(args[i + 1])
            i += 2
        elif args[i] == "--prune":
            run_prune = True
            i += 1
        elif args[i] == "--no-prune":
            run_prune = False
            i += 1
        else:
            target_params.append(args[i])
            i += 1

    if not target_params:
        target_params = list(load_all_parameter_configs().keys())

    chosen_run, target_date = resolve_run_cycle(custom_run, custom_date)
    run_live_gfs_pipeline(
        target_param_keys=target_params,
        target_date=target_date,
        chosen_run=chosen_run,
        batch_name=batch_name,
        batch_index=batch_index,
        run_prune=run_prune,
    )
