#!/usr/bin/env python3
"""
well_io.py
==========
Shared data readers and configuration for the CPI well-log viewer tools.

Both build_cpi_viewer.py (single-well interactive HTML) and
batch_screening.py (multi-well batch + summary) import from here, so the
LAS / RCA / facies parsing lives in exactly one place.

Edit the CONFIG section to adapt to a different well / column layout.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIG — edit here to adapt to a different well / column layout
# ---------------------------------------------------------------------------

# Ordered LAS curve names, matching the ~ASCII data columns left to right.
LAS_COLS = [
    "DEPTH", "BS", "CALI", "DT", "GR", "NPHI", "RHOB", "RT", "DTS",
    "CARB_FLAG", "COAL_FLAG", "SAND_FLAG", "COAL", "BVW", "DELTA", "GRMAX",
    "GRMIN", "J", "KLHC_INT", "KLOGH", "M", "N", "PERF_FLAG", "PHIF", "PORD",
    "RHOFL", "RHOMA", "RW", "SW", "SWIRR", "TEMP", "VSH",
]
LAS_NULL = -999.25

# Canonical curves the viewer needs, in order. Everything downstream works in
# these names; input mnemonics are mapped onto them via CURVE_ALIASES below.
CANON = ["DEPTH", "GR", "VSH", "CALI", "RT", "RHOB", "NPHI",
         "PHIF", "BVW", "KLOGH", "SW"]

# Accepted input mnemonics for each canonical curve (case-insensitive). The
# canonical name is included so the positional LAS fallback and tidy CSVs map
# straight through. Add your own vintages/tools' mnemonics here.
CURVE_ALIASES = {
    "DEPTH": ["DEPTH", "DEPT", "MD", "DEPT.M", "TDEP"],
    "GR":    ["GR", "GRD", "SGR", "ECGR", "GRGC", "GR_CORR", "GRR", "CGR"],
    "VSH":   ["VSH", "VCL", "VCLAY", "VSHALE", "VSH_GR"],
    "CALI":  ["CALI", "CAL", "CALIPER", "HCAL", "DCAL", "CALS"],
    "RT":    ["RT", "RDEP", "ILD", "LLD", "RESD", "AT90", "RD", "RLA5", "RT90"],
    "RHOB":  ["RHOB", "RHOZ", "DEN", "DENS", "ZDEN", "RHO"],
    "NPHI":  ["NPHI", "TNPH", "NEU", "PHIN", "NPOR", "CNC", "NPSS"],
    "PHIF":  ["PHIF", "PHIE", "PHIT", "PHI", "POR", "PORO", "PIGN"],
    "BVW":   ["BVW", "BVWSXO", "BVWIRR"],
    "KLOGH": ["KLOGH", "KLH", "PERM", "K", "KINT", "KLOGH_INT", "KH", "PERMH"],
    "SW":    ["SW", "SWE", "SWT", "SW_ARCH", "SUWI", "SWU"],
}

# File extensions treated as well logs during folder discovery.
LOG_EXTS = (".las", ".csv", ".tsv", ".txt", ".dat", ".asc", ".dlis")

# Values commonly used to mark "no data" in CSV log exports.
CSV_NULLS = [-999.25, -999.0, -9999.0, -9999.25, 1.0e30, -1.0e30]

# Routine-core-analysis column layout (data starts after a fixed header block).
RCA_COLS = [
    "Core", "Sample", "Depth", "Kg_h", "invPm_h", "Kl_h", "Kg_v", "invPm_v",
    "Kl_v", "Por_h", "Por_v", "Por_sum", "So", "Sw", "GrDens_h", "GrDens_v",
    "Litho",
]
RCA_SKIPROWS = 5

# Facies workbook column names (as exported).
FACIES_COLS = {
    "crv_type":    "* Litho Crv Type",
    "top":         "* Top Depth (meters)",
    "base":        "* Base Depth (meters)",
    "litho_class": "Litho Class",
}

# Genetic-facies colours and short labels shown in the facies track.
GENETIC_FACIES_STYLE = {
    "F-TIDAL BAR":       ("#f4a259", "TB"),
    "F-TIDAL CHANNEL":   ("#bc4b51", "TC"),
    "F-MOUTHBAR":        ("#e8c547", "MB"),
    "F-UPPER SHOREFACE": ("#ffe08a", "USF"),
    "F-LOWER SHOREFACE": ("#74c69d", "LSF"),
    "F-OFFSHORE":        ("#6c8ebf", "OFF"),
    "F-MARSH":           ("#7d6b3f", "MSH"),
}

# Default depth window the viewer opens on, and the preset buttons.
DEFAULT_WINDOW = (3800, 3950)
PRESETS = [
    ("Full well",    (3500, 4095)),
    ("CPI interval", (3666, 3966)),
    ("3800–3950",    (3800, 3950)),
    ("Main pay",     (3821, 3920)),
    ("Cored",        (3837, 4000)),
]

# Zones / well-tops file column aliases (case-insensitive, spaces ignored).
# A zones file defines stratigraphic zones by depth: a name plus a top MD, and
# optionally a base MD (when absent, each zone runs to the next zone's top).
ZONE_ALIASES = {
    "name": ["zone", "zonename", "zone name", "unit", "formation", "surface",
             "marker", "name", "topname", "top name", "interval", "member"],
    "top":  ["top", "topmd", "md top", "mdtop", "topdepth", "top depth",
             "top(m)", "topm", "md", "mdt", "depth", "z", "fromdepth", "from"],
    "base": ["base", "basemd", "md base", "mdbase", "basedepth", "base depth",
             "base(m)", "basem", "bottom", "bottomdepth", "todepth", "to"],
}

# Net-pay cutoffs used by the screening summary (shale vol, porosity, Sw).
PAY_CUTOFFS = {"vsh_max": 0.5, "phi_min": 0.10, "sw_max": 0.5}

# LAS depth step (m). Auto-detected per well; this is only a fallback.
DEFAULT_STEP = 0.1524


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------

_CANON_LUT = None


def _canon_lookup() -> dict:
    """Build/cache the {UPPER_MNEMONIC: canonical} reverse alias map."""
    global _CANON_LUT
    if _CANON_LUT is None:
        d = {}
        for canon, aliases in CURVE_ALIASES.items():
            for a in aliases:
                d[a.strip().upper()] = canon
        _CANON_LUT = d
    return _CANON_LUT


def map_to_canonical(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reduce a raw log DataFrame (any mnemonics) to the canonical CANON columns.

    Columns are matched to canonical curves by mnemonic (case-insensitive, via
    CURVE_ALIASES); the first match for each canonical wins. Unmatched input
    columns are dropped; canonical curves with no match are filled with NaN, so
    downstream code always sees the full set.
    """
    lut = _canon_lookup()
    out = {}
    for col in df.columns:
        canon = lut.get(str(col).strip().upper())
        if canon and canon not in out:
            out[canon] = pd.to_numeric(df[col], errors="coerce")
    res = pd.DataFrame(out)
    for c in CANON:
        if c not in res.columns:
            res[c] = np.nan
    return res[CANON]


def _finalise_log(df: pd.DataFrame) -> pd.DataFrame:
    """Shared clean-up: drop null depths, sort, guard NPHI units."""
    df = df.dropna(subset=["DEPTH"]).sort_values("DEPTH").reset_index(drop=True)
    # NPHI occasionally stored in percent; keep only physical v/v values.
    df.loc[df["NPHI"] > 1, "NPHI"] = np.nan
    return df


def _parse_las_curves(lines) -> list | None:
    """Return the ordered curve mnemonics from the ~Curve section, or None."""
    in_c, mnems = False, []
    for l in lines:
        s = l.strip()
        if not s:
            continue
        if s.startswith("~"):
            if s[:2].upper() == "~C":
                in_c, mnems = True, []
            elif in_c:
                break                         # left the curve section
            continue
        if in_c and not s.startswith("#"):
            mnem = s.split(".", 1)[0].strip()
            if mnem:
                mnems.append(mnem)
    return mnems or None


def _parse_las_null(lines) -> float:
    """Read the NULL value from the ~Well section (default LAS_NULL)."""
    in_w = False
    for l in lines:
        s = l.strip()
        if s.startswith("~"):
            in_w = s[:2].upper() == "~W"
            continue
        if in_w and s.upper().startswith("NULL"):
            try:
                after = s.split(".", 1)[1].split(":", 1)[0]
                return float(after.strip().split()[-1])
            except (IndexError, ValueError):
                pass
    return LAS_NULL


def _parse_las_wrap(lines) -> bool:
    """True when the ~Version section says WRAP . YES."""
    in_v = False
    for l in lines:
        st = l.strip()
        if st.startswith("~"):
            in_v = st[:2].upper() == "~V"
            continue
        if in_v and st.upper().startswith("WRAP"):
            try:
                return st.split(".", 1)[1].split(":", 1)[0].strip().upper().startswith("Y")
            except IndexError:
                return False
    return False


def _parse_las_depth_unit(lines) -> str:
    """Unit of the first ~Curve entry (the depth index), upper case."""
    in_c = False
    for l in lines:
        st = l.strip()
        if not st or st.startswith("#"):
            continue
        if st.startswith("~"):
            if in_c:
                break
            in_c = st[:2].upper() == "~C"
            continue
        if in_c:
            after = st.split(".", 1)[1] if "." in st else ""
            return after.split()[0].upper() if after.split() else ""
    return ""


DEPTH_UNIT_TO_M = {"M": 1.0, "METER": 1.0, "METRE": 1.0, "METERS": 1.0,
                   "F": 0.3048, "FT": 0.3048, "FEET": 0.3048, ".1IN": 0.00254,
                   "0.1IN": 0.00254}


def read_las_raw(path: str | Path) -> pd.DataFrame:
    """
    Read every curve of a LAS 2.0 file (wrapped or unwrapped) by mnemonic.

    Depth is converted to metres when the depth curve is in feet. Returns a
    DataFrame with the original mnemonics as columns.
    """
    path = Path(path)
    lines = path.read_text(encoding="latin-1", errors="replace").splitlines()
    try:
        data_start = next(i for i, l in enumerate(lines)
                          if l.lstrip().upper().startswith("~A")) + 1
    except StopIteration:
        raise ValueError(f"No ~ASCII data section found in {path}")
    null = _parse_las_null(lines)
    mnems = _parse_las_curves(lines[:data_start]) or []
    rows = [l.split() for l in lines[data_start:]
            if l.strip() and not l.lstrip().startswith("#")]
    widths = {len(r) for r in rows}
    if mnems and (_parse_las_wrap(lines) or widths != {len(mnems)}):
        # Wrapped (or ragged) data: read the numbers as one stream and cut it
        # into records of len(mnems) values.
        flat = np.array([t for r in rows for t in r], dtype=object)
        vals = pd.to_numeric(pd.Series(flat), errors="coerce").to_numpy(float)
        n = len(mnems)
        vals = vals[: (len(vals) // n) * n].reshape(-1, n)
        raw = pd.DataFrame(vals, columns=mnems)
    else:
        raw = pd.DataFrame(rows).apply(pd.to_numeric, errors="coerce")
        raw.columns = mnems if mnems and len(mnems) == raw.shape[1] \
            else LAS_COLS[: raw.shape[1]]
    raw = raw.replace(null, np.nan)
    unit = _parse_las_depth_unit(lines[:data_start])
    f = DEPTH_UNIT_TO_M.get(unit, 1.0)
    if f != 1.0:
        raw.iloc[:, 0] = raw.iloc[:, 0] * f
    raw.attrs["depth_unit"] = unit
    return raw


def las_well_name(path) -> str | None:
    """WELL value from the ~Well section of a LAS file (None if absent)."""
    try:
        lines = Path(path).read_text(encoding="latin-1", errors="replace").splitlines()[:200]
    except OSError:
        return None
    in_w = False
    for l in lines:
        st = l.strip()
        if st.startswith("~"):
            in_w = st[:2].upper() == "~W"
            continue
        if in_w and st.upper().startswith("WELL"):
            try:
                v = st.split(".", 1)[1].rsplit(":", 1)[0].strip()
                return v or None
            except IndexError:
                return None
    return None


def read_las(path: str | Path) -> pd.DataFrame:
    """
    Parse a LAS 2.0 file (wrapped or unwrapped) into the canonical curve set.

    Curves are identified by their ~Curve mnemonics and mapped through
    CURVE_ALIASES, so column order and exact naming don't matter. Depth in
    feet is converted to metres. If the ~Curve section is missing, the reader
    falls back to the fixed LAS_COLS layout.
    """
    raw = read_las_raw(path)
    raw = raw.rename(columns={raw.columns[0]: "DEPTH"}) \
        if str(raw.columns[0]).upper() in ("DEPT", "DEPTH", "MD", "TDEP") else raw
    return _finalise_log(map_to_canonical(raw))


_NUM_RE = None


def _is_number(tok: str) -> bool:
    try:
        float(tok)
        return True
    except ValueError:
        return False


def _split(line: str, sep):
    return [t.strip() for t in (line.split(sep) if sep else line.split())]


def read_ascii_raw(path: str | Path) -> pd.DataFrame:
    """
    Read a column ASCII export (.asc/.txt/.dat/.csv/.tsv) with any number of
    header/comment lines. The header is the last text line with as many
    columns as the data, before the first numeric row; a units line right
    after the header is recognised. Separators: comma, semicolon, tab or
    whitespace. Depth in feet (unit 'ft'/'f' in the units line or the header,
    e.g. 'DEPTH(ft)') is converted to metres.
    """
    path = Path(path)
    lines = path.read_text(encoding="latin-1", errors="replace").splitlines()
    body = [l for l in lines if l.strip()]
    sample = [l for l in body if not l.lstrip().startswith(("#", "!", "//"))][-50:]
    sep = None
    for cand in ("\t", ";", ","):
        if sample and all(cand in l for l in sample[-10:]):
            sep = cand
            break
    first_num = None
    for i, l in enumerate(body):
        toks = _split(l.lstrip("#!/ "), sep)
        if toks and all(_is_number(t) for t in toks if t) and len([t for t in toks if t]) >= 2:
            first_num = i
            break
    if first_num is None:
        raise ValueError(f"{path.name}: no numeric data rows found")
    width = len([t for t in _split(body[first_num], sep) if t])
    header, units = None, None
    for j in range(first_num - 1, -1, -1):
        toks = [t for t in _split(body[j].lstrip("#!/ "), sep) if t]
        if len(toks) == width and not all(_is_number(t) for t in toks):
            if header is None:
                header = toks
            else:
                header, units = toks, header      # the later line was units
                break
        elif header is not None:
            break
    if header is None:
        header = [f"C{k}" for k in range(width)]
    rows = [[t for t in _split(l, sep) if t] for l in body[first_num:]
            if not l.lstrip().startswith(("#", "!", "//"))]
    rows = [r[:width] for r in rows if len(r) >= width]
    raw = pd.DataFrame(rows, columns=header[:width]).apply(pd.to_numeric, errors="coerce")
    raw = raw.replace(CSV_NULLS, np.nan)
    # depth unit
    h0 = str(header[0]).lower()
    u0 = (str(units[0]).lower().strip("[]()") if units else "")
    if "(ft" in h0 or "[ft" in h0 or u0 in ("ft", "f", "feet"):
        raw.iloc[:, 0] = raw.iloc[:, 0] * 0.3048
    raw.columns = [re.split(r"[\(\[]", str(c))[0].strip() or str(c) for c in raw.columns]
    return raw


def read_csv_log(path: str | Path) -> pd.DataFrame:
    """
    Read a delimited/column ASCII log export into the canonical set.

    Header lines, comment lines and a units row are handled (see
    read_ascii_raw); mnemonics are mapped through CURVE_ALIASES.
    """
    raw = read_ascii_raw(path)
    if str(raw.columns[0]).upper() not in [a.upper() for a in CURVE_ALIASES["DEPTH"]]:
        raw = raw.rename(columns={raw.columns[0]: "DEPTH"})
    return _finalise_log(map_to_canonical(raw))


def _frame_to_df(frame) -> pd.DataFrame:
    """Build a DataFrame from one dlisio frame, keeping scalar channels only."""
    arr = frame.curves()
    data = {}
    for name in arr.dtype.names:
        col = arr[name]
        if col.ndim == 1:                       # skip multi-dim (array) channels
            data[name] = col
    return pd.DataFrame(data)


def read_dlis(path: str | Path) -> pd.DataFrame:
    """
    Read a DLIS file into the canonical curve set via dlisio.

    DLIS files can hold several logical files and frames; this reads every
    frame, maps its channels through CURVE_ALIASES, and keeps the frame that
    yields the most canonical curves (and a usable DEPTH). Channels are matched
    by mnemonic, so naming differences are handled like LAS/CSV.

    Depth is taken from the frame's index channel as stored — DLIS depth units
    vary (metres, feet, 0.1 in), so if a DLIS plots on a different depth scale
    than your LAS/CSV versions, check the index units and convert on export.
    """
    try:
        from dlisio import dlis
    except ImportError as e:                    # pragma: no cover
        raise ImportError(
            "Reading DLIS requires the 'dlisio' package. Install it with:\n"
            "    pip install dlisio\n"
            "(or `pip install -r requirements.txt`)."
        ) from e

    best, best_score = None, -1
    with dlis.load(str(path)) as files:
        for lf in files:
            for frame in lf.frames:
                try:
                    raw = _frame_to_df(frame)
                except Exception:
                    continue
                mapped = map_to_canonical(raw).replace(CSV_NULLS, np.nan)
                # score = canonical curves actually populated, DEPTH required
                if mapped["DEPTH"].notna().sum() == 0:
                    continue
                score = int((mapped.notna().sum() > 0).sum())
                if score > best_score:
                    best, best_score = mapped, score

    if best is None:
        raise ValueError(f"No usable depth-indexed frame found in {path}")
    return _finalise_log(best)


def read_log_raw(path: str | Path) -> pd.DataFrame:
    """All curves of a log file with their own mnemonics (depth in m first)."""
    suffix = Path(path).suffix.lower()
    if suffix == ".las":
        return read_las_raw(path)
    if suffix == ".dlis":
        from dlisio import dlis
        best, score = None, -1
        with dlis.load(str(path)) as files:
            for lf in files:
                for frame in lf.frames:
                    try:
                        raw = _frame_to_df(frame)
                    except Exception:
                        continue
                    if len(raw.columns) > score:
                        best, score = raw, len(raw.columns)
        if best is None:
            raise ValueError(f"No readable frame in {path}")
        return best.replace(CSV_NULLS, np.nan)
    return read_ascii_raw(path)


def read_log(path: str | Path) -> pd.DataFrame:
    """Dispatch to the right log reader based on file extension."""
    suffix = Path(path).suffix.lower()
    if suffix == ".las":
        return read_las(path)
    if suffix == ".dlis":
        return read_dlis(path)
    return read_csv_log(path)


def _dlis_columns(path) -> list:
    """Raw channel names of the frame read_dlis would choose (for --inspect)."""
    from dlisio import dlis
    best_cols, best_score = [], -1
    with dlis.load(str(path)) as files:
        for lf in files:
            for frame in lf.frames:
                try:
                    raw = _frame_to_df(frame)
                except Exception:
                    continue
                mapped = map_to_canonical(raw).replace(CSV_NULLS, np.nan)
                if mapped["DEPTH"].notna().sum() == 0:
                    continue
                score = int((mapped.notna().sum() > 0).sum())
                if score > best_score:
                    best_score, best_cols = score, list(raw.columns)
    return best_cols


def inspect_log(path: str | Path) -> dict:
    """
    Report how a log file's curves map onto the canonical set, without building.

    Returns {source, columns, matched {canon: mnemonic}, ignored [mnemonic],
    missing [canon]} — the data behind the `--inspect` CLI flag.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".las":
        lines = path.read_text(encoding="ascii", errors="replace").splitlines()
        mnems = _parse_las_curves(lines)
        if mnems:
            cols, source = mnems, "LAS ~Curve mnemonics"
        else:
            cols, source = list(LAS_COLS), "LAS positional fallback (no ~Curve)"
    elif suffix == ".dlis":
        cols, source = _dlis_columns(path), "DLIS channels (selected frame)"
    else:
        cols = list(read_ascii_raw(path).columns)
        source = "ASCII/CSV header"

    lut = _canon_lookup()
    matched, ignored = {}, []
    for c in cols:
        canon = lut.get(str(c).strip().upper())
        if canon and canon not in matched:
            matched[canon] = c
        else:
            ignored.append(c)                 # unmatched, or duplicate canonical
    missing = [c for c in CANON if c not in matched]
    return {"source": source, "columns": cols,
            "matched": matched, "ignored": ignored, "missing": missing}


def read_rca(path: str | Path) -> pd.DataFrame:
    """Read routine core analysis from .xls or .xlsx into a tidy DataFrame."""
    path = Path(path)
    engine = "xlrd" if path.suffix.lower() == ".xls" else "openpyxl"
    df = pd.read_excel(path, header=None, skiprows=RCA_SKIPROWS, engine=engine)
    df.columns = RCA_COLS[: df.shape[1]]

    for col in ["Depth", "Kl_h", "Kl_v", "Por_h", "Por_v", "Por_sum",
                "So", "Sw"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Depth"])

    phi_cols = [c for c in ["Por_h", "Por_v", "Por_sum"] if c in df.columns]
    df["phi_vv"] = df[phi_cols].max(axis=1) / 100.0 if phi_cols else np.nan
    df["sw_frac"] = df["Sw"] / 100.0 if "Sw" in df.columns else np.nan
    return df


def read_facies(path: str | Path):
    """Return (lith_df, genetic_facies_df) with normalised column names."""
    df = pd.read_excel(path).rename(columns={
        FACIES_COLS["crv_type"]:    "crv_type",
        FACIES_COLS["top"]:         "top",
        FACIES_COLS["base"]:        "base",
        FACIES_COLS["litho_class"]: "litho_class",
    })
    lith = df[df["crv_type"] == "LITH"].copy()
    gfac = df[df["crv_type"] == "GENETIC FACIES"].copy()
    return lith, gfac


def _norm_well(w) -> str:
    s = str(w).strip().upper()
    s = re.sub(r"^NO[\s_]+", "", s)
    return re.sub(r"[\s_\-/\.]", "", s)


def read_zones(path: str | Path, well_top=None, well_base=None, well=None):
    """
    Read a stratigraphic zones / well-tops file into [(top, base, name), ...].

    Accepts .csv/.tsv/.txt or .xls/.xlsx. Columns are matched by name via
    ZONE_ALIASES (case-insensitive, spaces ignored): a zone name plus a top MD,
    and optionally a base MD. When no base column is present, zones are sorted
    by top and each one runs to the next zone's top; the last zone runs to
    `well_base` if given. Returns intervals sorted by top; rows without a usable
    numeric top are skipped.
    """
    path = Path(path)
    if path.suffix.lower() in (".xls", ".xlsx"):
        engine = "xlrd" if path.suffix.lower() == ".xls" else "openpyxl"
        df = pd.read_excel(path, engine=engine)
    else:
        df = pd.read_csv(path, sep=None, engine="python", skipinitialspace=True)

    def norm(h):
        return str(h).strip().lower().replace(" ", "").replace("_", "")

    # Header row may sit below a title block (Petrel exports): use the first
    # of the top rows that contains a known top-depth column name.
    want_top = {norm(a) for a in ZONE_ALIASES["top"]}
    if not any(norm(c) in want_top for c in df.columns):
        for i in range(min(25, len(df))):
            if any(norm(v) in want_top for v in df.iloc[i].tolist()):
                df.columns = [str(v) for v in df.iloc[i].tolist()]
                df = df.iloc[i + 1:].reset_index(drop=True)
                break

    # Combined file for several wells: keep this well's rows.
    wcol = next((c for c in df.columns if norm(c) in
                 ("well", "wellname", "wellbore", "borehole", "uwi")), None)
    if wcol is not None and well is not None:
        df = df[df[wcol].astype(str).map(_norm_well) == _norm_well(well)]
        df = df.drop(columns=[wcol]).reset_index(drop=True)
    elif wcol is not None:
        df = df.drop(columns=[wcol])
    headers = {c: norm(c) for c in df.columns}

    def numeric(col):
        return pd.to_numeric(df[col], errors="coerce")

    def pick(role, want_numeric):
        want = [norm(a) for a in ZONE_ALIASES[role]]
        # exact alias match first, then substring, honouring the numeric need
        for exact in (True, False):
            for c in df.columns:
                h = headers[c]
                hit = (h in want) if exact else any(w in h for w in want)
                if not hit:
                    continue
                if want_numeric and numeric(c).notna().sum() == 0:
                    continue
                return c
        return None

    top_col = pick("top", True)
    base_col = pick("base", True)
    name_col = pick("name", False)
    if name_col in (top_col, base_col):
        name_col = None
    if name_col is None:                       # any non-numeric column as name
        for c in df.columns:
            if c in (top_col, base_col):
                continue
            if numeric(c).notna().sum() < len(df) / 2:
                name_col = c
                break
    if top_col is None:
        raise ValueError(f"No usable top-depth column found in {path}")

    tops = numeric(top_col)
    bases = numeric(base_col) if base_col else None
    rows = []
    for i in range(len(df)):
        t = tops.iloc[i]
        if pd.isna(t):
            continue
        name = (str(df[name_col].iloc[i]).strip()
                if name_col and not pd.isna(df[name_col].iloc[i])
                else f"Zone {len(rows) + 1}")
        b = bases.iloc[i] if bases is not None and not pd.isna(bases.iloc[i]) else None
        rows.append([float(t), (None if b is None else float(b)), name])

    rows.sort(key=lambda r: r[0])
    for i, r in enumerate(rows):               # fill missing bases from next top
        if r[1] is None:
            r[1] = rows[i + 1][0] if i + 1 < len(rows) else (
                float(well_base) if well_base is not None else r[0])
    return [(t, b, n) for t, b, n in rows if b > t]


# ---------------------------------------------------------------------------
# Discovery helper — group a folder's files into wells by common stem
# ---------------------------------------------------------------------------

# Separator between a well name and a log-version label in a LAS filename.
# "15-9-19-A__CPI-v2.las" -> well "15-9-19-A", version "CPI-v2".
VERSION_SEP = "__"
BASE_VERSION = "base"   # label given to a plain "<well>.las" with no version tag


def split_well_version(stem: str) -> tuple[str, str]:
    """Split a LAS stem into (well, version_label) on VERSION_SEP."""
    if VERSION_SEP in stem:
        well, ver = stem.split(VERSION_SEP, 1)
        return well, (ver or BASE_VERSION)
    return stem, BASE_VERSION


def discover_wells(data_dir: str | Path) -> dict[str, dict]:
    """
    Group files in `data_dir` into wells, each with one or more log versions.

    A well is keyed by the part of a LAS stem before the version separator
    '__'. Any number of '<well>__<version>.las' files add versions to the same
    well; a plain '<well>.las' is the 'base' version. RCA / facies files are
    matched per well by '<well>_RCA.*' / '<well>_Facies.*' and are shared across
    all versions (core and facies are well-level, not log-version-level).

    Returns, per well:
        {"versions": {label: Path, ...},   # insertion-ordered; 'base' first
         "rca": Path|None, "facies": Path|None}
    """
    data_dir = Path(data_dir)
    import project_layout as pl
    if pl.is_project(data_dir) and "core" in pl.LAYOUT:     # CPI-viewer layout only
        return _discover_project(data_dir)
    wells: dict[str, dict] = {}
    # Role-suffixed companion files (core, facies, zones) must not be mistaken
    # for logs — they can share a log extension (e.g. '<well>_Zones.csv').
    # crossing_analysis.py companions (survey, dip, drilling, layer picks,
    # crossing_meta.csv) are not logs either.
    reserved = ("_rca", "_facies", "_zones", "_tops",
                "_survey", "_dip", "_drilling", "_layers", "_meta",
                "_angles", "_thickness")
    # ...and neither are the combined (all-wells) crossing tables.
    combined = {"tops", "fmtops", "formationtops", "welltops", "angles",
                "crossingangles", "attackangles", "layerthickness", "thickness",
                "siltthickness", "crossingmeta"}
    log_files = sorted(
        p for p in data_dir.iterdir()
        if p.is_file() and p.suffix.lower() in LOG_EXTS
        and not p.stem.lower().endswith(reserved)
        and p.stem.lower().replace("_", "").replace("-", "") not in combined
    )
    for las in log_files:
        well, ver = split_well_version(las.stem)
        # '<WELL>_CPI' / '<WELL>_COMP' (crossing-analysis naming) are versions
        # of <WELL>, not separate wells
        if ver == BASE_VERSION and "_" in well and \
                well.rsplit("_", 1)[1].lower() in ("cpi", "comp", "composite"):
            well, ver = well.rsplit("_", 1)[0], well.rsplit("_", 1)[1].upper()
        wells.setdefault(well, {"versions": {}, "rca": None,
                                "facies": None, "zones": None})
        wells[well]["versions"][ver] = las

    for well, info in wells.items():
        # 'base' first if present, then the rest alphabetically — stable order.
        vers = info["versions"]
        ordered = {}
        if BASE_VERSION in vers:
            ordered[BASE_VERSION] = vers[BASE_VERSION]
        # CPI before other versions, so screening metrics use the CPI
        for k in sorted((v for v in vers if v != BASE_VERSION),
                        key=lambda v: (v.upper() != "CPI", v)):
            ordered[k] = vers[k]
        info["versions"] = ordered

        rca = next((p for ext in (".xls", ".xlsx")
                    for p in [data_dir / f"{well}_RCA{ext}"] if p.exists()), None)
        fac = next((p for ext in (".xlsx", ".xls")
                    for p in [data_dir / f"{well}_Facies{ext}"] if p.exists()), None)
        # Zones / well tops: '<well>_Zones.*' or '<well>_Tops.*' (optional).
        zon = next((p for stem in (f"{well}_Zones", f"{well}_Tops")
                    for ext in (".csv", ".xlsx", ".xls", ".tsv", ".txt")
                    for p in [data_dir / f"{stem}{ext}"] if p.exists()), None)
        info["rca"], info["facies"], info["zones"] = rca, fac, zon
    return wells


def las_step(las: pd.DataFrame) -> float:
    """Median depth sampling increment of a LAS DataFrame."""
    d = las["DEPTH"].to_numpy()
    if len(d) < 2:
        return DEFAULT_STEP
    step = float(np.median(np.diff(d)))
    return step if step > 0 else DEFAULT_STEP


def _has_well_column(path) -> bool:
    try:
        if Path(path).suffix.lower() in (".xls", ".xlsx"):
            engine = "xlrd" if Path(path).suffix.lower() == ".xls" else "openpyxl"
            head = pd.read_excel(path, engine=engine, header=None, nrows=25)
        else:
            head = pd.read_csv(path, sep=None, engine="python", header=None, nrows=25)
    except Exception:
        return False
    toks = {str(v).strip().lower().replace(" ", "").replace("_", "")
            for v in head.values.ravel() if isinstance(v, str)}
    return bool(toks & {"well", "wellname", "wellbore", "borehole", "uwi"})


def _discover_project(project: Path) -> dict[str, dict]:
    """
    discover_wells() for a project folder (see project_layout.py):
    logs/cpi -> log versions (base / '<label>'), logs/composite -> version
    'COMP', core/ -> RCA and facies by name, tops/ -> zones (per-well file or
    one combined file with a Well column).
    """
    import project_layout as pl
    P = pl.paths(project)
    wells: dict[str, dict] = {}
    keymap: dict[str, str] = {}

    def slot(name):
        k = pl.norm_well(name)
        if k not in keymap:
            keymap[k] = name
            wells[name] = {"versions": {}, "rca": None, "facies": None, "zones": None}
        return wells[keymap[k]]

    for kind, folder in (("cpi", P["cpi"]), ("comp", P["composite"])):
        for f in pl.files(folder, LOG_EXTS):
            well = pl.well_from_stem(f.stem)
            label = f.stem.split("__", 1)[1] if "__" in f.stem else BASE_VERSION
            if kind == "comp":
                label = "COMP" if label == BASE_VERSION else f"COMP_{label}"
            w = slot(well)
            while label in w["versions"]:
                label += "+"
            w["versions"][label] = f
    for f in pl.files(P["core"], (".xls", ".xlsx", ".csv", ".txt")):
        low = f.stem.lower()
        role = "rca" if "rca" in low or "core" in low else "facies" if "facies" in low else None
        if role is None:
            continue
        k = pl.norm_well(pl.well_from_stem(re.sub(r"[ _-]*(rca|facies|core)$", "", f.stem, flags=re.I)))
        if k in keymap and wells[keymap[k]][role] is None:
            wells[keymap[k]][role] = f
    combined = None
    for f in pl.files(P["tops"], (".xls", ".xlsx", ".csv", ".tsv", ".txt")):
        if _has_well_column(f):
            combined = combined or f
            continue
        k = pl.norm_well(pl.well_from_stem(f.stem))
        if k in keymap:
            wells[keymap[k]]["zones"] = f
    for w in wells.values():
        if w["zones"] is None and combined is not None:
            w["zones"] = combined
        # CPI ('base') first, composite last
        order = sorted(w["versions"], key=lambda v: (v != BASE_VERSION, v.startswith("COMP"), v))
        w["versions"] = {v: w["versions"][v] for v in order}
    return {k: v for k, v in wells.items() if v["versions"]}
