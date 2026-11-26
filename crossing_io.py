#!/usr/bin/env python3
"""
crossing_io.py
==============
Readers for the crossing analysis (crossing_analysis.py):

  * drilling parameters from DLIS (ROP, WOB, RPM, torque; optional steering),
    with unit conversion from the DLIS channel units and on-bottom filtering
    of time-indexed data; CSV/Excel drilling tables are read too
  * formation tops from Excel (or CSV): one combined file for all wells
    (Petrel well-tops export) or one file per well
  * calculated crossing / attack angles from Excel (or CSV), combined or
    per well
  * an optional layer-thickness table (silt name -> true strat. thickness)

Excel files are read forgivingly: every sheet is scanned, the header row is
found automatically (it may sit below a title block, and a units row under it
is ignored), and columns are matched by name through alias lists. Run
`python crossing_analysis.py --inspect` to see what each file mapped to.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

NULLS = [-999.25, -999.0, -9999.0, -9999.25, 1.0e30, -1.0e30, 9999900.0]

# ---------------------------------------------------------------------------
# Name helpers
# ---------------------------------------------------------------------------


def norm(h) -> str:
    """Normalise a column header: lower case, units in ()/[] dropped,
    spaces, underscores, dashes and dots removed."""
    h = str(h).strip().lower()
    for br in ("(", "["):
        if br in h:
            h = h.split(br, 1)[0]
    return re.sub(r"[\s_\-\.:/]", "", h)


def norm_well(w) -> str:
    """Normalise a well name so '15/9-F-11 A', '15_9-F-11_A' and
    'NO 15/9-F-11 A' all match."""
    s = str(w).strip().upper()
    s = re.sub(r"^NO[\s_]+", "", s)
    return re.sub(r"[\s_\-/\.]", "", s)


# ---------------------------------------------------------------------------
# Column aliases
# ---------------------------------------------------------------------------

WELL_ALIASES = ["well", "wellname", "wellbore", "wellborename", "borehole",
                "uwi", "wellid", "wellidentifier"]
SURFACE_ALIASES = ["surface", "surfacename", "horizon", "horizonname", "tops",
                   "topname", "formation", "formationtop", "marker", "pick",
                   "name", "zone", "fmtop", "fm"]

TOPS_ALIASES = {
    "WELL": WELL_ALIASES,
    "SURFACE": SURFACE_ALIASES,
    "MD": ["md", "mdm", "measureddepth", "depth", "dept", "mdrkb", "mdkb",
           "topmd", "mdtop"],
}

ANGLE_ALIASES = {
    "WELL": WELL_ALIASES,
    "SURFACE": SURFACE_ALIASES + ["layer", "silt"],
    "MD": ["md", "mdm", "entrymd", "mdentry", "mdin", "crossingmd", "depth",
           "dept", "mdtop", "topmd", "measureddepth"],
    "MD_EXIT": ["exitmd", "mdexit", "mdout", "mdbase", "basemd", "mdbottom"],
    "ANGLE": ["attackangle", "attack", "angle", "crossingangle", "crossangle",
              "incidence", "incidenceangle", "relativeangle", "relangle",
              "alpha", "angletobedding", "relativedip", "apparentangle",
              "entryangle", "attackangleentry", "attackangletop", "angletop",
              "anglein", "angleentry"],
    "ANGLE_EXIT": ["exitangle", "attackangleexit", "attackanglebase",
                   "anglebase", "angleexit", "angleout"],
}

THICK_ALIASES = {
    "WELL": WELL_ALIASES,
    "NAME": ["name", "layer", "silt", "surface", "zone", "horizon", "unit"],
    "TST": ["tst", "thickness", "truethickness", "truestratthickness",
            "tvt", "isochore", "th"],
}

DRILL_ALIASES = {
    "MD":     ["md", "dept", "depth", "bdep", "bdti", "dbtm", "dbit",
               "bitdepth", "bitmd", "tdep", "bitpos"],
    "HOLE":   ["dmea", "hdth", "hdep", "holedepth", "dhole", "holemd",
               "measureddepthhole"],
    "ROP":    ["rop", "ropa", "rop5", "ropi", "ropavg", "rateofpenetration",
               "ropinst", "ropav"],
    "WOB":    ["wob", "swob", "woba", "wobavg", "cwob", "weightonbit", "wobav"],
    "RPM":    ["rpm", "srpm", "rpma", "rpmavg", "trpm", "surfrpm", "surfacerpm",
               "rmp", "rpmav", "rotaryspeed"],
    "TORQUE": ["torque", "tqa", "tq", "stor", "trq", "torq", "surftorque",
               "tqav", "torqueavg", "storq", "surfacetorque"],
    "STEER":  ["steer", "steerratio", "steeringratio", "sr", "dutycycle",
               "rssforce", "steerforce"],
    "TF":     ["tf", "gtf", "tfo", "mtf", "toolface", "toolfaceset", "steertf"],
    "MSE":    ["mse"],
}

# ---------------------------------------------------------------------------
# Units -> standard (m, m/h, kN, rpm, kN.m)
# ---------------------------------------------------------------------------

_DEPTH_U = {"m": 1.0, "meter": 1.0, "metre": 1.0, "meters": 1.0, "ft": 0.3048,
            "f": 0.3048, "feet": 0.3048, "0.1in": 0.00254, "in": 0.0254,
            "cm": 0.01, "mm": 0.001}
_ROP_U = {"m/h": 1.0, "m/hr": 1.0, "mph": 1.0, "ft/h": 0.3048, "ft/hr": 0.3048,
          "f/hr": 0.3048, "fph": 0.3048, "m/min": 60.0, "m/s": 3600.0,
          "ft/min": 18.288}
_FORCE_U = {"kn": 1.0, "n": 1e-3, "dan": 1e-2, "klbf": 4.44822, "klb": 4.44822,
            "kip": 4.44822, "1000lbf": 4.44822, "lbf": 4.44822e-3,
            "t": 9.80665, "tonne": 9.80665, "mt": 9.80665, "tf": 9.80665,
            "kgf": 9.80665e-3, "kkgf": 9.80665}
_TORQUE_U = {"kn.m": 1.0, "knm": 1.0, "kn*m": 1.0, "n.m": 1e-3, "nm": 1e-3,
             "n*m": 1e-3, "dan.m": 1e-2, "kft.lbf": 1.35582, "kftlbf": 1.35582,
             "klbf.ft": 1.35582, "kft-lbf": 1.35582, "1000ft.lbf": 1.35582,
             "kft.lb": 1.35582, "ft.lbf": 1.35582e-3, "lbf.ft": 1.35582e-3,
             "ftlbf": 1.35582e-3, "kkgf.m": 9.80665}
_RPM_U = {"rpm": 1.0, "c/min": 1.0, "rev/min": 1.0, "1/min": 1.0,
          "r/min": 1.0, "rad/s": 60 / (2 * np.pi), "hz": 60.0, "c/s": 60.0}
_UNIT_TABLE = {"MD": _DEPTH_U, "HOLE": _DEPTH_U, "ROP": _ROP_U,
               "WOB": _FORCE_U, "TORQUE": _TORQUE_U, "RPM": _RPM_U}
STD_UNITS = {"MD": "m", "HOLE": "m", "ROP": "m/h", "WOB": "kN",
             "TORQUE": "kN.m", "RPM": "rpm"}


def unit_factor(role: str, unit) -> tuple[float, str]:
    """Factor converting `unit` to the standard unit for `role`.
    Returns (factor, note); unknown/blank units give factor 1 with a note."""
    table = _UNIT_TABLE.get(role)
    if table is None:
        return 1.0, ""
    u = str(unit or "").strip().lower().replace(" ", "").replace("·", ".")
    if not u:
        return 1.0, f"{role}: no unit, assumed {STD_UNITS[role]}"
    if u in table:
        return table[u], ""
    return 1.0, f"{role}: unknown unit '{unit}', assumed {STD_UNITS[role]}"


# ---------------------------------------------------------------------------
# Tables (CSV / Excel) with header detection
# ---------------------------------------------------------------------------

def _alias_lut(aliases: dict) -> dict:
    lut = {}
    for canon, al in aliases.items():
        for a in al:
            lut.setdefault(norm(a), canon)
    return lut


def _map_columns(cols, aliases, fallback_contains=None):
    """{original column: canonical} by exact normalised alias match, then an
    optional substring fallback (e.g. any column containing 'angle')."""
    # For each canonical role pick the column whose alias ranks highest in
    # the alias list (so 'MD' beats 'Depth' when a file has both).
    out, used = {}, set()
    normed = [(c, norm(c)) for c in cols]
    for canon, al in aliases.items():
        rank = {norm(a): i for i, a in reversed(list(enumerate(al)))}
        cands = [(rank[n], j, c) for j, (c, n) in enumerate(normed)
                 if n in rank and c not in out]
        if cands:
            _, _, c = min(cands)
            out[c] = canon
            used.add(canon)
    for canon, needles in (fallback_contains or {}).items():
        if canon in used:
            continue
        for c in cols:
            if c in out:
                continue
            if any(n in norm(c) for n in needles):
                out[c] = canon
                used.add(canon)
                break
    return out


def _frames_from_file(path: Path):
    """Yield (sheet_name, raw DataFrame with header=None) for each sheet."""
    suf = path.suffix.lower()
    if suf in (".xlsx", ".xlsm", ".xls"):
        engine = "xlrd" if suf == ".xls" else "openpyxl"
        for sh, df in pd.read_excel(path, sheet_name=None, header=None,
                                    engine=engine).items():
            yield sh, df
    else:
        yield None, _ascii_frame(path)


def _ascii_frame(path: Path) -> pd.DataFrame:
    """Any delimited / column ASCII table as a header=None frame. Comment
    lines (#, !) are dropped except a commented column header just above the
    data; separator sniffed among tab, ';', ',' and whitespace."""
    lines = [l.rstrip("\n") for l in path.read_text(encoding="latin-1",
                                                     errors="replace").splitlines()]
    lines = [l for l in lines if l.strip() and not set(l.strip()) <= set("#=-*! ")]
    data_like = [l for l in lines if not l.lstrip().startswith(("#", "!"))]
    sep = None
    for cand in ("\t", ";", ","):
        if data_like and sum(cand in l for l in data_like[-20:]) >= min(len(data_like), 20) * 0.8:
            sep = cand
            break
    rows = []
    for l in lines:
        t = l.strip()
        if t.startswith(("#", "!")):
            body = t.lstrip("#! ").strip()
            # keep commented lines only when they look like a column header
            # (several short tokens, no ':' key-value)
            if ":" in body or len(body.split()) < 2:
                continue
            t = body
        toks = [x.strip() for x in (t.split(sep) if sep else t.split())]
        rows.append(toks)
    width = max((len(r) for r in rows), default=0)
    return pd.DataFrame([r + [None] * (width - len(r)) for r in rows])


def ascii_header_values(path: Path, max_lines=80) -> dict:
    """KEY: value pairs from comment/header lines (e.g. Petrel .dev headers)."""
    out = {}
    try:
        lines = path.read_text(encoding="latin-1", errors="replace").splitlines()[:max_lines]
    except OSError:
        return out
    for l in lines:
        t = l.strip().lstrip("#!").strip()
        if ":" in t:
            k, v = t.split(":", 1)
            out[k.strip().upper()] = v.strip()
    return out


TEXT_COLUMNS = ("WELL", "SURFACE", "NAME", "TYPE", "QUALITY")


def _dedupe(names):
    seen, out = {}, []
    for n in names:
        k = seen.get(n, 0)
        out.append(n if k == 0 else f"{n}.{k}")
        seen[n] = k + 1
    return out


def read_table_smart(path, aliases: dict, required=(), fallback_contains=None):
    """
    Read a CSV/Excel table whose header row may not be the first row.

    Every sheet and each of the first 25 rows is tried as header; the
    combination that maps the most required + optional columns wins.
    Returns (DataFrame with canonical columns, info dict).
    """
    path = Path(path)
    best = None
    for sheet, raw in _frames_from_file(path):
        raw = raw.dropna(how="all").dropna(how="all", axis=1)
        if raw.empty:
            continue
        for hr in range(min(25, len(raw))):
            header = _dedupe([str(v) if not pd.isna(v) else f"col{i}"
                              for i, v in enumerate(raw.iloc[hr].tolist())])
            m = _map_columns(header, aliases, fallback_contains)
            got = set(m.values())
            if not all(r in got for r in required):
                continue
            score = len(got) * 100 - hr
            if best is None or score > best[0]:
                best = (score, sheet, hr, header, m)
    if best is None:
        raise ValueError(f"{path.name}: could not find columns {list(required)} "
                         f"(searched all sheets / first 25 rows)")
    _, sheet, hr, header, m = best
    for sh, raw in _frames_from_file(path):
        if sh == sheet:
            raw = raw.dropna(how="all").dropna(how="all", axis=1)
            body = raw.iloc[hr + 1:].copy()
            body.columns = header
            break
    df = pd.DataFrame({canon: body[col].values for col, canon in m.items()})
    for c in df.columns:
        if c not in TEXT_COLUMNS:
            df[c] = pd.to_numeric(df[c], errors="coerce").replace(NULLS, np.nan)
        else:
            df[c] = df[c].astype(str).str.strip().replace({"nan": np.nan, "": np.nan})
    if "MD" in df.columns:
        df = df.dropna(subset=["MD"])
    info = {"file": path.name, "sheet": sheet, "header_row": hr + 1,
            "mapping": {k: v for k, v in m.items()}, "rows": len(df)}
    return df.reset_index(drop=True), info


def split_by_well(df: pd.DataFrame, default_well=None) -> dict:
    """{normalised well name: (display name, sub-DataFrame)}."""
    if "WELL" not in df.columns or df["WELL"].isna().all():
        return {norm_well(default_well): (default_well, df)} if default_well else {}
    out = {}
    for w, g in df.dropna(subset=["WELL"]).groupby("WELL", sort=False):
        out[norm_well(w)] = (str(w), g.reset_index(drop=True))
    return out


# ---------------------------------------------------------------------------
# Tops / angles / thickness
# ---------------------------------------------------------------------------

def read_tops(path):
    df, info = read_table_smart(path, TOPS_ALIASES, required=("SURFACE", "MD"))
    df = df.dropna(subset=["SURFACE"]).sort_values("MD")
    return df.reset_index(drop=True), info


def read_angles(path):
    df, info = read_table_smart(path, ANGLE_ALIASES, required=("MD", "ANGLE"),
                                fallback_contains={"ANGLE": ["angle", "attack"]})
    df = df.dropna(subset=["ANGLE"]).sort_values("MD")
    return df.reset_index(drop=True), info


def read_thickness(path) -> tuple[dict, dict]:
    df, info = read_table_smart(path, THICK_ALIASES, required=("NAME", "TST"))
    """Keys: silt key (field-wide value) and (normalised well, silt key) when
    the table has a Well column (thickness at that well)."""
    out, per_layer = {}, {}
    for _, r in df.dropna(subset=["NAME", "TST"]).iterrows():
        key = surface_role(r["NAME"])[0]
        if "WELL" in df.columns and not pd.isna(r.get("WELL")):
            out[(norm_well(r["WELL"]), key)] = float(r["TST"])
            per_layer.setdefault(key, []).append(float(r["TST"]))
        else:
            out[key] = float(r["TST"])
    for key, v in per_layer.items():          # field-wide fallback = median
        out.setdefault(key, float(np.median(v)))
    return out, info


_TB = r"(top|base|bot|bottom|btm)"


def surface_role(name: str):
    """Split a surface name into (layer key, 'top'|'base'|None).
    'Silt 2 Top', 'Silt2_Base', 'Top Silt2', 'Silt2 bot' -> ('silt2', ...)."""
    s = str(name).strip()
    m = re.match(rf"^(.*?)[\s_\-\.]*{_TB}$", s, flags=re.I)
    if m and m.group(1):
        role = "top" if m.group(2).lower() == "top" else "base"
        return silt_key(m.group(1)), role
    m = re.match(rf"^{_TB}[\s_\-\.]+(.*)$", s, flags=re.I)
    if m and m.group(2):
        role = "top" if m.group(1).lower() == "top" else "base"
        return silt_key(m.group(2)), role
    return silt_key(s), None


def silt_key(name) -> str:
    return re.sub(r"[\s_\-\.]", "", str(name).strip().lower())


# ---------------------------------------------------------------------------
# Deviation surveys
# ---------------------------------------------------------------------------

SURVEY_ALIASES = {
    "WELL": WELL_ALIASES,
    "MD":    ["md", "measureddepth", "mdm", "mdrkb", "depth", "dept"],
    "INC":   ["inc", "incl", "inclination", "dev", "devi", "deviation", "angle"],
    "AZI":   ["azimtn", "azitn", "azimuthtn", "azimuthtrue", "azim", "azi",
              "azimuth", "azm", "hazi", "dir", "direction"],
    "AZI_GN": ["azimgn", "azign", "azimuthgn", "azimuthgrid", "gridazimuth"],
    "X":     ["x", "easting", "xcoord", "utmx", "e"],
    "Y":     ["y", "northing", "ycoord", "utmy", "n"],
    "Z":     ["z", "zcoord", "elevation"],
    "TVDSS": ["tvdss", "tvdmsl", "zss", "ss", "tvdsubsea"],
    "TVD":   ["tvd", "tvdrkb", "tvdkb"],
}


def read_survey(path):
    """
    Deviation survey from Excel/CSV/ASCII, including Petrel .dev exports.
    Returns (DataFrame MD, INC, AZI [, AZI_GN, X, Y, Z, TVDSS, TVD, WELL],
             info with any wellhead found in the header: head_x, head_y,
             datum, well).
    """
    path = Path(path)
    df, info = read_table_smart(path, SURVEY_ALIASES, required=("MD", "INC", "AZI"))
    df = df.dropna(subset=["MD", "INC", "AZI"])
    hv = ascii_header_values(path) if path.suffix.lower() not in (".xlsx", ".xls", ".xlsm") else {}

    def num(keys):
        for k, v in hv.items():
            if any(x in k for x in keys):
                m = re.search(r"-?\d+(?:\.\d+)?", v)
                if m:
                    return float(m.group())
        return np.nan
    info["head_x"] = num(["WELL HEAD X", "WELLHEAD X", "SURFACE X", "X-COORD"])
    info["head_y"] = num(["WELL HEAD Y", "WELLHEAD Y", "SURFACE Y", "Y-COORD"])
    info["datum"] = num(["WELL DATUM", "KB", "RKB", "DATUM"])
    info["well"] = next((v for k, v in hv.items() if k.startswith("WELL NAME")), None)
    info["azimuth_reference"] = next((v for k, v in hv.items()
                                      if "AZIMUTH REFERENCE" in k), None)
    return df.sort_values(["WELL", "MD"] if "WELL" in df else "MD").reset_index(drop=True), info


# ---------------------------------------------------------------------------
# Dip data (image-log picks or dip curves), Excel / CSV / ASCII
# ---------------------------------------------------------------------------

DIP_ALIASES = {
    "WELL": WELL_ALIASES,
    "MD":     ["md", "depth", "dept", "measureddepth", "mdm", "mdrkb"],
    "DIP":    ["dip", "truedip", "dipangle", "beddip", "dipmagnitude", "dipdeg",
               "trueddip", "dipvalue"],
    "DIPAZI": ["dipazi", "dipazimuth", "dipaz", "dipdir", "dipdirection",
               "azimuth", "azi", "azim", "truedipazimuth", "dipazimuthtn"],
    "STRIKE": ["strike", "strikeazimuth"],
    "TYPE":   ["type", "diptype", "class", "classification", "category",
               "feature", "featuretype", "pick", "picktype", "code", "set"],
    "QUALITY": ["quality", "qc", "confidence", "q", "grade"],
}


def read_dips(path):
    """Dip picks/curve -> DataFrame(MD, DIP, DIPAZI [, TYPE, QUALITY, WELL])."""
    df, info = read_table_smart(path, DIP_ALIASES, required=("MD", "DIP"),
                                fallback_contains={"DIPAZI": ["azi", "dir"]})
    if "DIPAZI" not in df.columns and "STRIKE" in df.columns:
        df["DIPAZI"] = np.mod(df["STRIKE"] + 90.0, 360.0)   # right-hand rule
        info["note"] = "dip azimuth = strike + 90 (right-hand rule)"
    if "DIPAZI" not in df.columns:
        raise ValueError(f"{Path(path).name}: no dip-azimuth / strike column")
    df = df.dropna(subset=["MD", "DIP", "DIPAZI"])
    return df.sort_values("MD").reset_index(drop=True), info


def dip_model(picks: pd.DataFrame, type_pattern=None, window=20.0):
    """
    Smooth dip picks into a bedding-dip model along hole.

    Rows whose TYPE matches type_pattern are kept (all rows when no TYPE
    column, or when nothing matches). Each pick's bedding normal is averaged
    over +-window/2 m and turned back into dip / dip azimuth at each pick MD.
    Returns (DataFrame MD, DIP, DIPAZI, N, note).
    """
    note = ""
    d = picks
    if type_pattern and "TYPE" in d.columns and d["TYPE"].notna().any():
        m = d["TYPE"].astype(str).str.contains(type_pattern, case=False, regex=True)
        if m.any():
            d = d[m]
            note = f"{m.sum()} of {len(m)} picks with type ~ '{type_pattern}'"
        else:
            note = (f"no TYPE matches '{type_pattern}' "
                    f"(types: {', '.join(map(str, picks['TYPE'].dropna().unique()[:8]))}); all picks used")
    md = d["MD"].to_numpy(float)
    dip, az = np.radians(d["DIP"].to_numpy(float)), np.radians(d["DIPAZI"].to_numpy(float))
    n = np.c_[-np.sin(dip) * np.cos(az), -np.sin(dip) * np.sin(az), np.cos(dip)]
    if len(md) == 0:
        return pd.DataFrame(columns=["MD", "DIP", "DIPAZI", "N"]), note
    dense = len(md) > 20 and np.median(np.diff(md)) < window / 4
    out = []
    for i, z in enumerate(md):
        sel = np.abs(md - z) <= window / 2
        v = n[sel].sum(0)
        v /= np.linalg.norm(v)
        out.append((z, np.degrees(np.arccos(np.clip(v[2], -1, 1))),
                    np.mod(np.degrees(np.arctan2(-v[1], -v[0])), 360), int(sel.sum())))
    res = pd.DataFrame(out, columns=["MD", "DIP", "DIPAZI", "N"])
    if not dense:
        note = (note + "; " if note else "") + f"{len(md)} picks, smoothed over {window:g} m"
    return res, note


# ---------------------------------------------------------------------------
# Drilling data
# ---------------------------------------------------------------------------

def on_bottom(df: pd.DataFrame, tol=0.5) -> pd.DataFrame:
    """Keep samples drilling new hole: bit at hole bottom (if a hole-depth
    channel exists) or at a new maximum bit depth; ROP > 0 when available."""
    md = df["MD"].to_numpy(float)
    if "HOLE" in df.columns and df["HOLE"].notna().sum() > 10:
        keep = np.abs(df["HOLE"].to_numpy(float) - md) <= tol
    else:
        keep = md >= np.fmax.accumulate(np.nan_to_num(md, nan=-1e9)) - tol
    if "ROP" in df.columns:
        keep &= ~(df["ROP"].to_numpy(float) <= 0)
    return df[keep]


def _collapse_md(df, step=0.1):
    """Median per MD bin (time-indexed data has many samples per metre)."""
    df = df.copy()
    df["MD"] = (df["MD"] / step).round() * step
    num = df.select_dtypes("number")
    return num.groupby("MD", as_index=False).median()


def read_drilling_dlis(path):
    """
    Read drilling parameters from a DLIS file.

    Scans every logical file and frame; picks the frame with the most
    drilling channels and a depth (bit depth) channel. Depth-indexed frames
    use the index; time-indexed frames need a bit-depth channel (BDEP, DBTM,
    ...) and are filtered to on-bottom drilling. Units are converted from the
    channel units to m, m/h, kN, rpm and kN.m.
    """
    try:
        from dlisio import dlis
    except ImportError as e:                                   # pragma: no cover
        raise ImportError("Reading DLIS needs 'dlisio' (pip install dlisio)") from e

    best, notes = None, []
    with dlis.load(str(path)) as files:
        for lf in files:
            for fr in lf.frames:
                try:
                    arr = fr.curves()
                except Exception as e:
                    notes.append(f"frame {fr.name}: unreadable ({e})")
                    continue
                chans = {c.name: c for c in fr.channels}
                names = [n for n in arr.dtype.names if arr[n].ndim == 1]
                m = _map_columns(names, DRILL_ALIASES)
                idx_type = str(getattr(fr, "index_type", "") or "").upper()
                idx_name = getattr(fr, "index", None) or names[0]
                depth_idx = "DEPTH" in idx_type or idx_type in ("", "NONE") and \
                    norm(idx_name) in [norm(a) for a in DRILL_ALIASES["MD"]]
                if "MD" not in m.values() and depth_idx:
                    m[idx_name] = "MD"
                if "MD" not in m.values():
                    continue
                score = sum(1 for v in m.values() if v in
                            ("ROP", "WOB", "RPM", "TORQUE"))
                if best is None or score > best[0]:
                    best = (score, lf, fr, arr, chans, m, idx_type, idx_name)
        if best is None:
            raise ValueError(f"{Path(path).name}: no frame with a depth and "
                             f"drilling channels")
        score, lf, fr, arr, chans, m, idx_type, idx_name = best
        data, units = {}, {}
        for col, canon in m.items():
            v = np.asarray(arr[col], float)
            unit = getattr(chans.get(col), "units", "") if col in chans else ""
            if col == idx_name and not unit:
                unit = getattr(fr, "index_unit", "") or ""
            f, note = unit_factor(canon, unit)
            if note:
                notes.append(note)
            data[canon] = np.where(np.isin(v, NULLS), np.nan, v) * f
            units[canon] = f"{col} [{unit or '?'}]"
        well = None
        try:
            org = lf.origins[0]
            well = org.well_name
        except Exception:
            pass
    df = pd.DataFrame(data).dropna(subset=["MD"])
    time_indexed = "TIME" in idx_type
    n0 = len(df)
    df = on_bottom(df)
    df = _collapse_md(df).sort_values("MD").reset_index(drop=True)
    info = {"file": Path(path).name, "frame": fr.name, "index": f"{idx_name} ({idx_type or '?'})",
            "channels": units, "well_name_in_file": well, "time_indexed": time_indexed,
            "samples_in": n0, "md_bins_out": len(df), "notes": notes,
            "units_converted": True}
    return df, info


def read_drilling(path):
    path = Path(path)
    if path.suffix.lower() == ".dlis":
        return read_drilling_dlis(path)
    df, info = read_table_smart(path, DRILL_ALIASES, required=("MD",))
    df = on_bottom(df.sort_values("MD").reset_index(drop=True)) \
        if "HOLE" in df.columns else df
    df = _collapse_md(df).sort_values("MD").reset_index(drop=True)
    info["units_converted"] = False
    return df, info


def describe_dlis(path) -> str:
    """Human-readable list of frames and channels (for --inspect)."""
    from dlisio import dlis
    lines = []
    with dlis.load(str(path)) as files:
        for i, lf in enumerate(files):
            lines.append(f"  logical file {i}")
            for fr in lf.frames:
                lines.append(f"    frame {fr.name}  index={fr.index} "
                             f"type={fr.index_type}")
                for c in fr.channels:
                    lines.append(f"      {c.name:<14} [{c.units or ''}]  {c.long_name or ''}")
    return "\n".join(lines)
