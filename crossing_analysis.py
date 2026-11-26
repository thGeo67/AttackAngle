#!/usr/bin/env python3
"""
crossing_analysis.py
====================
Silty-layer crossing analysis for geosteering post-mortems and well planning.

Question it is built to answer
------------------------------
When a near-horizontal well crosses a silty (or otherwise contrasting) layer at a
very low attack angle, steering response often degrades and the well can spend
tens to hundreds of metres in or along the layer before it turns. Across all
earlier wells:

  * Does layer thickness matter?
  * Is there a difference between drilling with the beds dipping in the drilling
    direction (drilling *downdip*) and against it (drilling *updip*), and between
    crossing *down-section* and *up-section*?
  * Is there an attack angle above which crossings are reliably uneventful?

How it works
------------
Every silty-layer crossing in every well becomes **one event** (one row): its
geometry (attack angle, apparent dip, crossing class, thickness), outcome (MD in
layer, MD expected from geometry, lost MD, bounce or not), steering response and
rock contrast (MSE/ROP from drilling data, sonic UCS proxy). Events are
summarised in an operating envelope, a threshold search and an offline
dashboard; planned wells are scored against the history.

Inputs (in the data folder; see data/README.md)
-----------------------------------------------
Per well (any subset; the more, the more metrics):
    <WELL>.las / .dlis      logs (VSH or GR; DT optional)
    <WELL>_Drilling.dlis    drilling parameters: ROP, WOB, RPM, torque
                            (depth- or time-indexed; units converted).
                            CSV/Excel also accepted.
    <WELL>_Tops.xlsx        formation tops: Surface, MD  (silt top/base picks)
    <WELL>_Angles.xlsx      calculated crossing angles: MD, Angle [, Surface]
    <WELL>_Survey.csv       MD, INC, AZI     (to calculate angles yourself)
    <WELL>_Dip.csv          MD, DIP, DIPAZI  (bedding dip for that calculation)
    <WELL>_Layers.csv       manual intervals: TOP, BASE [, NAME, TST]
Combined files for all wells (a 'Well' column says which well each row is):
    tops.xlsx / fm_tops.xlsx / well_tops.xlsx      (or --tops FILE)
    angles.xlsx / crossing_angles.xlsx             (or --angles FILE)
    layer_thickness.xlsx  Name, TST per silt       (or --thickness FILE)
    crossing_meta.csv     per-well settings
A folder of drilling DLIS files can be given with --drilling-dir; files are
matched to wells by the well name in the file name or the DLIS origin.

Where each quantity comes from:
    silt intervals  <WELL>_Layers > formation tops > VSH/GR detection on logs
    attack angle    provided angles (Excel) or calculated from survey + dip;
                    --angle-source auto|provided|calculated (default auto =
                    provided where available). When both exist the difference
                    is reported per event as a QC of the dip model.
    thickness       Layers TST > layer_thickness table > calculated from the
                    along-hole angle > --default-tst

Usage
-----
    python crossing_analysis.py --init projects/<field>     # empty typed folders
    python crossing_analysis.py --project projects/<field> --inspect
    python crossing_analysis.py --project projects/<field>  # -> <field>/output/
    python crossing_analysis.py --data some/flat/folder --out results
    python crossing_analysis.py --tops tops.xlsx --angles angles.xlsx \
                                --drilling-dir dlis/ --silt-pattern "silt"

Outputs (in --out)
------------------
    events.csv, envelope.csv, plan_risk.csv, tracks/<WELL>_track.csv,
    crossing_dashboard.html

Sign conventions
----------------
    attack angle (alpha)  > 0 : well moving stratigraphically DOWN
                          < 0 : well moving stratigraphically UP
    apparent dip          > 0 : beds dip in the drilling direction (downdip)
    For a near-horizontal well: alpha ~ (90 - INC) - apparent dip.
    Provided angles may be unsigned; the sign is then taken from the
    calculated angle, or from the tops (entering through a top = down).

Disclaimer: a screening/analysis aid. Attack angles at 1-2 deg are very sensitive
to the dip model and survey; check the dip uncertainty before drawing conclusions.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import crossing_geo as geo
import crossing_io as cio
import project_layout as pl
import well_io

# ---------------------------------------------------------------------------
# CONFIG — edit here (or override per well in crossing_meta.csv)
# ---------------------------------------------------------------------------

# Layer detection from logs (used only when no tops / Layers file exist).
LAYER_DETECT = {"vsh_min": 0.40, "gr_min": 75.0, "min_md": 0.5, "merge_gap": 1.0}

# Surfaces in the tops files that belong to silty layers (regex, case-insensitive).
SILT_PATTERN = r"silt"

ANGLE_SOURCE = "auto"       # auto | provided | calculated

# Dip data: picks whose TYPE matches this regex are used as bedding dips
# (all picks when there is no TYPE column or nothing matches), smoothed over
# DIP_WINDOW_MD metres.
DIP_TYPE_PATTERN = r"bed|strat"
DIP_WINDOW_MD = 20.0
AZIMUTH_REF = "auto"        # auto | tn | gn — which survey azimuth to use
                            # (auto: TN, but GN when dips come from surfaces)
ANGLE_MATCH_MD = 5.0        # m — provided angle must be this close to a top pick
DENSE_ANGLE_SPACING = 5.0   # m — angle tables denser than this = along-hole curve

GRID_STEP = 0.25            # m — common MD grid when no log controls the step
HOST_WINDOW_MD = 15.0       # m of host rock before entry used as reference
TURN_WINDOW_MD = 10.0       # m — window for d(alpha)/dMD and build rates
LOW_ANGLE_DEG = 2.0         # |alpha| below this counts as "low-angle" exposure
STRIKE_TOL_DEG = 15.0       # within this of strike -> "strike" dip class
FLAT_DIP_DEG = 0.3          # beds flatter than this -> "flat" dip class

# Defaults when crossing_meta.csv does not say otherwise.
DEFAULT_META = {
    "sensor_offset_m": 15.0,  # bit to GR/resistivity sensor, m
    "bit_size_in": 8.5,       # for MSE
    "dls_capacity": 6.0,      # deg/30 m at 100 % steer (for commanded build)
    "bha": "",
    "wob_unit": "kN",         # CSV/Excel drilling only (DLIS units are read
    "torque_unit": "kNm",     #  from the file): kN|t|klbf, kNm|kft.lbf,
    "rop_unit": "m/h",        #  m/h|ft/h
    "dip": np.nan,            # constant dip if no <WELL>_Dip.csv
    "dipazi": np.nan,
    "vsh_min": np.nan,        # per-well override of LAYER_DETECT
    "gr_min": np.nan,
    "default_tst": np.nan,    # fallback layer thickness, m
    "status": "",             # 'planned' to force planned-well scoring
}

# What counts as a "troublesome" crossing (used for trouble rates/thresholds).
TROUBLE = {
    "lost_md": 30.0,          # m spent beyond the geometric need
    "excess_ratio": 2.0,      # actual / expected MD in layer
}

ALPHA_BINS = [0, 0.5, 1, 2, 3, 5, 8, 15, 90]          # |alpha| deg
TST_BINS = [0, 0.5, 1, 2, 5, 1e9]                      # m true strat. thickness
TST_LABELS = ["<0.5 m", "0.5-1 m", "1-2 m", "2-5 m", ">5 m"]

# Combined (all-wells) file names recognised in the data folder.
COMBINED = {
    "tops": ["tops", "fmtops", "formationtops", "welltops", "fm_tops"],
    "angles": ["angles", "crossingangles", "attackangles", "crossing_angles"],
    "thickness": ["layerthickness", "thickness", "siltthickness"],
    "surveys": ["surveys", "deviation", "deviations", "deviationsurveys",
                "wellpaths", "directionalsurveys"],
    "dips": ["dips", "dipdata", "imagedips", "dippicks", "beddingdips"],
    "wellheads": ["wellheads", "wellhead", "wellheaders"],
}

# Column aliases (matched case-insensitively, spaces/underscores/units ignored).
SURVEY_ALIASES = {
    "MD":  ["md", "depth", "dept", "measureddepth", "mdm"],
    "INC": ["inc", "incl", "inclination", "dev", "devi"],
    "AZI": ["azi", "azim", "azimuth", "azm", "hazi", "azimuthgn", "azimuthtn"],
}
DIP_ALIASES = {
    "MD":     ["md", "depth", "dept", "measureddepth"],
    "DIP":    ["dip", "truedip", "dipangle", "beddip"],
    "DIPAZI": ["dipazi", "dipazimuth", "dipaz", "dipdir", "dipdirection",
               "azimuth", "azi"],
}
LAYER_ALIASES = {
    "TOP":  ["top", "topmd", "entry", "entrymd", "from", "mdtop", "mdin"],
    "BASE": ["base", "basemd", "exit", "exitmd", "to", "bottom", "mdbase", "mdout"],
    "NAME": ["name", "layer", "zone", "label", "surface"],
    "TST":  ["tst", "thickness", "tvt", "truethickness", "truestratthickness"],
}
DT_ALIASES = ["DT", "DTC", "DTCO", "AC", "DT4P", "DTCM"]


# ---------------------------------------------------------------------------
# Small readers
# ---------------------------------------------------------------------------

def read_table(path, aliases: dict, required=()) -> pd.DataFrame:
    """Read a CSV/Excel table (header row found automatically) -> canonical cols."""
    df, _ = cio.read_table_smart(path, aliases, required=required)
    if "MD" in df.columns:
        df = df.sort_values("MD").reset_index(drop=True)
    return df


def read_extra_curve(path, aliases=DT_ALIASES):
    """Pull one non-canonical curve (e.g. sonic DT) from a LAS/CSV log."""
    path = Path(path)
    want = {a.upper() for a in aliases}
    try:
        if path.suffix.lower() == ".las":
            lines = path.read_text(encoding="ascii", errors="replace").splitlines()
            start = next(i for i, l in enumerate(lines) if l.upper().startswith("~A")) + 1
            null = well_io._parse_las_null(lines)
            raw = pd.read_csv(path, skiprows=start, sep=r"\s+", header=None,
                              engine="python").replace(null, np.nan)
            mn = well_io._parse_las_curves(lines)
            if not mn or len(mn) != raw.shape[1]:
                return None
            raw.columns = mn
        elif path.suffix.lower() in (".csv", ".tsv", ".txt", ".dat"):
            raw = pd.read_csv(path, sep=None, engine="python",
                              na_values=well_io.CSV_NULLS)
        else:
            return None
    except Exception:
        return None
    dcol = next((c for c in raw.columns if str(c).strip().upper()
                 in {"DEPTH", "DEPT", "MD", "TDEP"}), None)
    vcol = next((c for c in raw.columns if str(c).strip().upper() in want), None)
    if dcol is None or vcol is None:
        return None
    s = raw[[dcol, vcol]].apply(pd.to_numeric, errors="coerce").dropna()
    s.columns = ["MD", "DT"]
    return s.sort_values("MD")


def read_meta(data_dir: Path) -> dict:
    """crossing_meta.csv/.xlsx -> {normalised well: {key: value}}."""
    p = next((d / f"crossing_meta{e}" for d in (data_dir / "config", data_dir)
              for e in (".csv", ".xlsx", ".xls")
              if (d / f"crossing_meta{e}").exists()), None)
    if p is None:
        return {}
    aliases = {"WELL": cio.WELL_ALIASES}
    aliases.update({k.upper(): [k] for k in DEFAULT_META})
    df, _ = cio.read_table_smart(p, aliases, required=("WELL",))
    meta = {}
    for _, r in df.iterrows():
        d = {}
        for k, default in DEFAULT_META.items():
            v = r.get(k.upper())
            if v is None or (not isinstance(v, str) and pd.isna(v)):
                continue
            d[k] = str(v) if isinstance(default, str) else float(v)
        meta[cio.norm_well(r["WELL"])] = d
    return meta


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

_TAB = (".csv", ".tsv", ".txt", ".xlsx", ".xls", ".asc", ".dat")
ROLE_EXTS = {
    "survey":    _TAB + (".dev", ".wellpath", ".wp"),
    "deviation": _TAB + (".dev", ".wellpath", ".wp"),
    "dev":       _TAB + (".dev",),
    "dip":       _TAB,
    "dips":      _TAB,
    "drilling":  (".dlis",) + _TAB,
    "layers":    _TAB,
    "tops":      _TAB,
    "angles":    _TAB,
    "cpi":       well_io.LOG_EXTS,
    "comp":      well_io.LOG_EXTS,
    "composite": well_io.LOG_EXTS,
    "logs":      well_io.LOG_EXTS,
}
ROLE_ALIAS = {"deviation": "survey", "dev": "survey", "dips": "dip",
              "cpi": "logs", "comp": "logs", "composite": "logs"}
LOG_ROLES = ("cpi", "comp", "composite", "logs")


def _combined_names():
    return {cio.norm(n) for v in COMBINED.values() for n in v} | {"crossingmeta"}


def _discover_project(project: Path, opts: dict) -> tuple[dict, list]:
    """
    discover() for a project folder (project_layout.py): every type has its
    own folder; inside it files are named after their well (role suffixes
    optional) or cover several wells with a Well column.
    """
    P = pl.paths(project)
    notes, wells = [], {}

    def slot(name):
        k = cio.norm_well(name)
        if k not in wells:
            wells[k] = {"name": name, "info": [], "logs": []}
        return wells[k]

    def owner(stem, header_name=None):
        """Well slot for a file: by header name if known, else by file stem."""
        for cand in (header_name, pl.well_from_stem(stem)):
            if cand and cio.norm_well(cand) in wells:
                return wells[cio.norm_well(cand)]
        return slot(header_name or pl.well_from_stem(stem))

    # logs: CPI first so its curves win when merging with the composite
    for kind in ("cpi", "composite"):
        for f in pl.files(P[kind], well_io.LOG_EXTS):
            hdr = well_io.las_well_name(f) if f.suffix.lower() == ".las" else None
            w = owner(f.stem)
            if hdr and cio.norm_well(hdr) != cio.norm_well(w["name"]) and \
                    cio.norm_well(hdr) in wells:
                w = wells[cio.norm_well(hdr)]
            w["logs"].append(f)
            w["info"].append(f"log  {f.relative_to(project)}  ({kind.upper()})")

    def per_type(kind, folder, reader, slot_key, exts=_TAB):
        for f in pl.files(folder, exts):
            if f.stem.lower().startswith(("wellhead", "crossing_meta", "layer_thick")):
                continue
            if f.stem.lower().endswith("_layers"):
                owner(f.stem)["layers"] = f
                continue
            try:
                df, info = reader(f)
            except Exception as e:
                notes.append(f"{kind}: {f.relative_to(project)} unreadable ({e})")
                continue
            if "WELL" in df.columns and df["WELL"].notna().any():
                for k, (disp, sub) in cio.split_by_well(df).items():
                    w = wells.get(k) or slot(disp)
                    if kind == "tops":
                        w["name"] = disp
                    w[slot_key] = sub
                    w["info"].append(f"{kind} from {f.relative_to(project)} ({len(sub)} rows)")
                notes.append(f"{kind}: {f.relative_to(project)} (all wells) columns {info['mapping']}")
            else:
                w = owner(f.stem, info.get("well"))
                if slot_key == "survey_df":
                    w["survey"] = f                 # keep the file: header has the wellhead
                else:
                    w[slot_key] = df
                w["info"].append(f"{kind} from {f.relative_to(project)} ({len(df)} rows)")

    per_type("tops", P["tops"], cio.read_tops, "tops_df")
    per_type("angles", P["angles"], cio.read_angles, "angles_df")
    per_type("surveys", P["surveys"], cio.read_survey, "survey_df", _TAB + (".dev", ".wellpath", ".wp"))
    per_type("dips", P["dips"], cio.read_dips, "dips_df")

    for f in pl.files(P["drilling"], (".dlis",) + _TAB):
        wn = None
        if f.suffix.lower() == ".dlis" and cio.norm_well(pl.well_from_stem(f.stem)) not in wells:
            try:
                from dlisio import dlis
                with dlis.load(str(f)) as fl:
                    wn = fl[0].origins[0].well_name
            except Exception:
                wn = None
        w = owner(f.stem, wn)
        if w.get("drilling") is None or f.suffix.lower() == ".dlis":
            w["drilling"] = f
            w["info"].append(f"drilling {f.relative_to(project)}")

    # run-wide
    def first(folder, prefix):
        return next((f for f in pl.files(folder, _TAB) if f.stem.lower().startswith(prefix)), None)
    thick = {}
    tp = opts.get("thickness") or first(P["config"], "layer_thick")
    if tp:
        thick, _ = cio.read_thickness(tp)
        notes.append(f"thickness: {Path(tp).name} ({len(thick)} entries)")
    heads = {}
    hp = opts.get("wellheads") or first(P["surveys"], "wellhead") or first(P["config"], "wellhead")
    if hp:
        try:
            heads, _ = geo.read_wellheads(hp)
            notes.append(f"wellheads: {Path(hp).name} ({len(heads)} wells)")
        except Exception as e:
            notes.append(f"wellheads: {Path(hp).name} unreadable ({e})")
    sdir = Path(opts["surfaces"]) if opts.get("surfaces") else P["surfaces"]
    surfaces = geo.read_surfaces(sdir, notes) if sdir.exists() else {}
    if surfaces:
        notes.append(f"surfaces: {len(surfaces)} ({', '.join(sorted(surfaces))}); "
                     f"layer pairs: {', '.join(sorted(geo.layer_pairs(surfaces))) or 'none'}")
    for k, w in wells.items():
        w["thickness"], w["surfaces"], w["head"] = thick, surfaces, heads.get(k)
    return wells, notes


def discover(data_dir: Path, opts: dict) -> tuple[dict, list]:
    """
    Collect every well's files. Returns ({well_key: files}, notes).

    files = {"name", "logs": [paths], "survey", "dip", "drilling", "layers",
             "tops_df", "angles_df", "survey_df", "dips_df", "info": [...]}
    plus run-wide "surfaces", "wellheads", "thickness" attached to every well.
    """
    if pl.is_project(data_dir):
        return _discover_project(Path(data_dir), opts)
    notes = []
    wells: dict[str, dict] = {}

    def slot(name):
        k = cio.norm_well(name)
        if k not in wells:
            wells[k] = {"name": name, "info": [], "logs": []}
        return wells[k]

    def add_log(w, p, why):
        if p not in w["logs"]:
            w["logs"].append(p)
            w["info"].append(f"log  {Path(p).name}  ({why})")

    # per-well role files: <WELL>_<Role>.<ext>
    for p in sorted(data_dir.iterdir()):
        if not p.is_file() or "_" not in p.stem or cio.norm(p.stem) in _combined_names():
            continue
        stem, role = p.stem.rsplit("_", 1)
        role = role.lower()
        if role in ROLE_EXTS and p.suffix.lower() in ROLE_EXTS[role]:
            w = slot(stem)
            if role in LOG_ROLES:
                add_log(w, p, role.upper())
                continue
            role = ROLE_ALIAS.get(role, role)
            if role in ("tops", "angles"):
                w[f"{role}_file"] = p
            elif w.get(role) is None or p.suffix.lower() == ".dlis":
                w[role] = p

    # plain logs '<WELL>.las' and versions '<WELL>__<v>.las' (viewer naming)
    for wname, info in well_io.discover_wells(data_dir).items():
        if wname.rsplit("_", 1)[-1].lower() in LOG_ROLES:
            continue
        w = slot(wname)
        for ver, p in info["versions"].items():
            add_log(w, p, "base" if ver == well_io.BASE_VERSION else ver)

    # a folder tree of log files (CPI / composite), matched by the LAS WELL
    # header, else the folder or file name
    if opts.get("logs_dir"):
        root = Path(opts["logs_dir"])
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in well_io.LOG_EXTS:
                continue
            if p.stem.lower().endswith(("_drilling", "_survey", "_dip")):
                continue
            cand = [well_io.las_well_name(p)] if p.suffix.lower() == ".las" else []
            cand += [p.parent.name, p.parent.parent.name, p.stem]
            hit = None
            for c in cand:
                if not c:
                    continue
                k = cio.norm_well(c)
                if k in wells:
                    hit = k
                    break
                hit = next((wk for wk in sorted(wells, key=len, reverse=True)
                            if wk and wk in k), None)
                if hit:
                    break
            if hit is None and cand and cand[0]:
                hit = cio.norm_well(cand[0])
                slot(cand[0])
            if hit:
                add_log(wells[hit], p, f"from {root.name}")
            else:
                notes.append(f"log {p.name}: no well name found")

    # combined (all-wells) files
    def combined(kind, cli):
        if cli:
            return Path(cli)
        names = {cio.norm(n) for n in COMBINED[kind]}
        for p in sorted(data_dir.iterdir()):
            if p.is_file() and cio.norm(p.stem) in names \
                    and p.suffix.lower() in _TAB + (".dev",):
                return p
        return None

    for kind, reader in (("tops", cio.read_tops), ("angles", cio.read_angles),
                         ("surveys", cio.read_survey), ("dips", cio.read_dips)):
        p = combined(kind, opts.get(kind))
        if not p:
            continue
        try:
            df, info = reader(p)
        except Exception as e:
            notes.append(f"{kind}: {p.name} unreadable ({e})")
            continue
        notes.append(f"{kind}: {p.name} sheet={info['sheet']} header row "
                     f"{info['header_row']} columns {info['mapping']}")
        by = cio.split_by_well(df)
        if not by:
            notes.append(f"{kind}: {p.name} has no Well column - name the file "
                         f"<WELL>_{kind.rstrip('s').capitalize()}.xlsx per well instead")
        slot_key = {"surveys": "survey_df", "dips": "dips_df"}.get(kind, f"{kind}_df")
        for k, (disp, sub) in by.items():
            w = wells.get(k) or slot(disp)
            if kind == "tops":
                w["name"] = disp            # the tops spelling names the well
            w[slot_key] = sub
            w["info"].append(f"{kind} from {p.name} ({len(sub)} rows)")

    # per-well tops / angles files
    for w in wells.values():
        for kind, reader in (("tops", cio.read_tops), ("angles", cio.read_angles)):
            p = w.get(f"{kind}_file")
            if p is None:
                continue
            try:
                df, info = reader(p)
                w[f"{kind}_df"] = df
                w["info"].append(f"{kind} from {p.name} ({len(df)} rows, "
                                 f"columns {info['mapping']})")
            except Exception as e:
                w["info"].append(f"{kind} file {p.name} unreadable: {e}")

    # a folder of drilling DLIS files
    if opts.get("drilling_dir"):
        ddir = Path(opts["drilling_dir"])
        for p in sorted(set(ddir.rglob("*.dlis")) | set(ddir.rglob("*.DLIS"))):
            nf = cio.norm_well(p.stem)
            hit = next((k for k in sorted(wells, key=len, reverse=True)
                        if k and k in nf), None)
            if hit is None:
                try:
                    from dlisio import dlis
                    with dlis.load(str(p)) as files:
                        wn = files[0].origins[0].well_name
                    hit = cio.norm_well(wn) if wn else None
                    if hit and hit not in wells:
                        slot(wn)
                except Exception:
                    hit = None
            if hit and wells[hit].get("drilling") is None:
                wells[hit]["drilling"] = p
            elif not hit:
                notes.append(f"drilling DLIS {p.name}: no matching well")

    # run-wide: thickness table, wellheads, surfaces
    thick = {}
    tp = combined("thickness", opts.get("thickness"))
    if tp:
        thick, _ = cio.read_thickness(tp)
        notes.append(f"thickness: {tp.name} ({len(thick)} entries)")
    heads = {}
    hp = combined("wellheads", opts.get("wellheads"))
    if hp:
        try:
            heads, _ = geo.read_wellheads(hp)
            notes.append(f"wellheads: {hp.name} ({len(heads)} wells)")
        except Exception as e:
            notes.append(f"wellheads: {hp.name} unreadable ({e})")
    sdir = Path(opts["surfaces"]) if opts.get("surfaces") else data_dir / "surfaces"
    surfaces = geo.read_surfaces(sdir, notes) if sdir.exists() else {}
    if surfaces:
        pairs = geo.layer_pairs(surfaces)
        notes.append(f"surfaces: {len(surfaces)} from {sdir.name}/ "
                     f"({', '.join(sorted(surfaces))}); layer top/base pairs: "
                     f"{', '.join(sorted(pairs)) or 'none'}")
    for k, w in wells.items():
        w["thickness"] = thick
        w["surfaces"] = surfaces
        w["head"] = heads.get(k)
    return wells, notes


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def _interp_angle(md_new, md, ang_deg):
    """Interpolate an azimuth-like angle without the 360 -> 0 wrap jump."""
    un = np.degrees(np.unwrap(np.radians(np.asarray(ang_deg, float))))
    return np.mod(np.interp(md_new, md, un), 360.0)


def tangent(inc, azi):
    """Unit wellbore tangent (north, east, down)."""
    i, a = np.radians(inc), np.radians(azi)
    return np.stack([np.sin(i) * np.cos(a), np.sin(i) * np.sin(a), np.cos(i)], -1)


def bed_normal(dip, dipazi):
    """Unit bedding normal pointing stratigraphically down (north, east, down)."""
    d, f = np.radians(dip), np.radians(dipazi)
    return np.stack([-np.sin(d) * np.cos(f), -np.sin(d) * np.sin(f), np.cos(d)], -1)


def attack_angle(inc, azi, dip, dipazi):
    """Signed angle between wellbore and bedding (deg); >0 = going down-section."""
    t, n = tangent(inc, azi), bed_normal(dip, dipazi)
    return np.degrees(np.arcsin(np.clip((t * n).sum(-1), -1, 1)))


def apparent_dip(azi, dip, dipazi):
    """Bedding dip along the well azimuth (deg); >0 = beds dip in drilling dir."""
    return np.degrees(np.arctan(np.tan(np.radians(dip)) *
                                np.cos(np.radians(azi - dipazi))))


def dip_class(azi, dip, dipazi) -> str:
    if not np.isfinite(dip) or dip < FLAT_DIP_DEG:
        return "flat"
    c = np.cos(np.radians(azi - dipazi))
    if abs(c) < np.sin(np.radians(STRIKE_TOL_DEG)):
        return "strike"
    return "downdip" if c > 0 else "updip"


def _rate(md, y, window):
    """Centred d(y)/dMD over `window` metres, returned per 30 m."""
    md = np.asarray(md, float)
    y = np.asarray(y, float)
    h = window / 2.0
    lo = np.interp(md - h, md, y)
    hi = np.interp(md + h, md, y)
    return (hi - lo) / window * 30.0


def _unit(u):
    return str(u).strip().lower().replace(" ", "").replace("·", ".")


def mse_mpa(wob, rpm, torque, rop, bit_in, wob_unit="kN", torque_unit="kNm",
            rop_unit="m/h"):
    """Teale mechanical specific energy in MPa from surface drilling data."""
    wob_n = wob * {"kn": 1e3, "t": 9806.65, "klbf": 4448.22, "klb": 4448.22,
                   "n": 1.0}.get(_unit(wob_unit), 1e3)
    tq_nm = torque * {"knm": 1e3, "kn.m": 1e3, "nm": 1.0, "n.m": 1.0,
                      "kft.lbf": 1355.82, "kftlbf": 1355.82,
                      "ft.lbf": 1.35582}.get(_unit(torque_unit), 1e3)
    rop_mh = rop * {"m/h": 1.0, "m/hr": 1.0, "ft/h": 0.3048,
                    "ft/hr": 0.3048}.get(_unit(rop_unit), 1.0)
    area = np.pi * (bit_in * 0.0254) ** 2 / 4.0
    with np.errstate(divide="ignore", invalid="ignore"):
        mse = wob_n / area + 2 * np.pi * rpm * 60.0 * tq_nm / (area * rop_mh)
    mse = np.where(rop_mh > 0.05, mse, np.nan)
    return mse / 1e6


def ucs_from_dt(dt_us_ft):
    """Horsrud (2001) shale UCS proxy, MPa, from compressional DT (us/ft)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return 0.77 * (304.8 / np.asarray(dt_us_ft, float)) ** 2.93


# ---------------------------------------------------------------------------
# Along-hole track for one well
# ---------------------------------------------------------------------------

def _angles_dense(ang) -> bool:
    if ang is None or len(ang) < 30:
        return False
    return float(np.median(np.diff(ang["MD"].to_numpy(float)))) < DENSE_ANGLE_SPACING


def merge_logs(paths):
    """
    Read several log files of one well (e.g. CPI + composite, LAS or ASCII)
    and merge them on one depth grid. For each curve the first file that has
    it wins, so list CPI files before composites. Returns (DataFrame with
    DEPTH + canonical curves + DT, step, {curve: source file}).
    """
    parts = []
    for p in paths:
        try:
            raw = well_io.read_log_raw(p)
        except Exception as e:
            parts.append((p, None, str(e)))
            continue
        raw = raw.rename(columns={raw.columns[0]: "DEPTH"})
        can = well_io.map_to_canonical(raw)
        want = {a.upper() for a in DT_ALIASES}
        dtc = next((c for c in raw.columns if str(c).strip().upper() in want), None)
        can["DT"] = pd.to_numeric(raw[dtc], errors="coerce") if dtc else np.nan
        can = can.dropna(subset=["DEPTH"]).sort_values("DEPTH")
        can.loc[can["NPHI"] > 1, "NPHI"] = np.nan
        parts.append((p, can, ""))
    good = [(p, c) for p, c, _ in parts if c is not None and len(c) > 1]
    errors = {Path(p).name: e for p, c, e in parts if c is None}
    if not good:
        return None, None, {}, errors
    step = min(max(well_io.las_step(c), 0.05) for _, c in good)
    lo = min(c["DEPTH"].min() for _, c in good)
    hi = max(c["DEPTH"].max() for _, c in good)
    grid = np.arange(lo, hi + step / 2, step)
    out = pd.DataFrame({"DEPTH": grid})
    src = {}
    for col in [c for c in well_io.CANON if c != "DEPTH"] + ["DT"]:
        for p, c in good:
            v = c[["DEPTH", col]].dropna()
            if len(v) < 2:
                continue
            vals = np.interp(grid, v["DEPTH"], v[col], left=np.nan, right=np.nan)
            # no bridging over gaps wider than 2 samples of that file
            fstep = max(well_io.las_step(c), 0.05)
            idx = np.searchsorted(v["DEPTH"].to_numpy(), grid)
            idx = np.clip(idx, 1, len(v) - 1)
            gap = v["DEPTH"].to_numpy()[idx] - v["DEPTH"].to_numpy()[idx - 1]
            vals[gap > 2.5 * fstep] = np.nan
            out[col] = vals
            src[col] = Path(p).name
            break
    return out, step, src, errors


def _survey_for(files):
    """(survey DataFrame, info) from a per-well file or the combined table."""
    if files.get("survey"):
        df, info = cio.read_survey(files["survey"])
        return df, info
    if files.get("survey_df") is not None:
        return files["survey_df"], {}
    return None, {}


def build_track(name, files, meta, opts) -> pd.DataFrame:
    """Resample everything available onto one MD grid."""
    notes = []
    sv, sv_info = _survey_for(files)
    log, log_step, log_src, log_err = (merge_logs(files["logs"]) if files.get("logs")
                                       else (None, None, {}, {}))
    for f, e in log_err.items():
        notes.append(f"log {f} unreadable: {e}")
    dr, dr_info = (None, None)
    if files.get("drilling"):
        dr, dr_info = cio.read_drilling(files["drilling"])
        notes += [f"drilling: {n}" for n in dr_info.get("notes", [])]
    tops = files.get("tops_df")
    ang = files.get("angles_df")
    surfaces = files.get("surfaces") or {}

    # MD range: logs (clipped to survey) > survey > drilling > tops/angles
    if log is not None and len(log):
        lo, hi = log["DEPTH"].min(), log["DEPTH"].max()
        if sv is not None:
            lo, hi = max(lo, sv["MD"].min()), min(hi, sv["MD"].max())
        step = log_step
    else:
        step = GRID_STEP
        if sv is not None:
            lo, hi = sv["MD"].min(), sv["MD"].max()
        elif dr is not None and len(dr):
            lo, hi = dr["MD"].min(), dr["MD"].max()
        else:
            pts = []
            for d in (tops, ang):
                if d is not None and len(d):
                    pts += [d["MD"].min(), d["MD"].max()]
            if not pts:
                raise ValueError("no depth reference (log, survey, drilling or tops)")
            lo, hi = min(pts) - 50, max(pts) + 50
    if not hi > lo:
        raise ValueError("depth ranges of the inputs do not overlap")
    md = np.arange(lo, hi + step / 2, step)
    tr = pd.DataFrame({"MD": md})
    tr.attrs["log_sources"] = log_src

    # --- survey, 3D path
    dips_df = files.get("dips_df")
    if files.get("dip"):
        try:
            dips_df, _ = cio.read_dips(files["dip"])
        except Exception as e:
            notes.append(f"dip file {Path(files['dip']).name} unreadable: {e}")
    if sv is not None:
        az_ref = opts.get("azimuth_ref") or AZIMUTH_REF
        dip_from_surf = (dips_df is None and not np.isfinite(meta.get("dip", np.nan))
                         and bool(surfaces))
        use_gn = "AZI_GN" in sv and (az_ref == "gn" or (az_ref == "auto" and dip_from_surf))
        azcol = "AZI_GN" if use_gn else "AZI"
        tr["INC"] = np.interp(md, sv["MD"], sv["INC"])
        tr["AZI"] = _interp_angle(md, sv["MD"], sv[azcol])
        tr.attrs["azimuth"] = ("grid north" if use_gn else
                               "true north" if "AZI_GN" in sv else "as in survey")
        tr["BUILD30"] = _rate(md, tr["INC"], TURN_WINDOW_MD)
        head = files.get("head") or {}
        if not head and np.isfinite(sv_info.get("head_x", np.nan)):
            head = {"x": sv_info["head_x"], "y": sv_info["head_y"],
                    "datum": sv_info.get("datum", np.nan)}
        elif head and not np.isfinite(head.get("datum", np.nan)) and \
                np.isfinite(sv_info.get("datum", np.nan)):
            head = dict(head, datum=sv_info["datum"])
        path = geo.well_path(sv, head or None, md)
        if path is not None:
            tr["X"], tr["Y"], tr["TVDSS"], pnote = path
            tr.attrs["path"] = pnote
        elif surfaces:
            notes.append("surfaces given but no well position (add X/Y to the "
                         "survey or a wellheads file)")

        # --- bedding dip: dip data > constant > surfaces
        dip_src = None
        if dips_df is not None and len(dips_df):
            pat = opts.get("dip_type") or DIP_TYPE_PATTERN
            dm, dnote = cio.dip_model(dips_df, pat, opts.get("dip_window") or DIP_WINDOW_MD)
            if len(dm) >= 1:
                tr["DIP"] = np.interp(md, dm["MD"], dm["DIP"])
                tr["DIPAZI"] = _interp_angle(md, dm["MD"], dm["DIPAZI"]) if len(dm) > 1 \
                    else float(dm["DIPAZI"].iloc[0])
                dip_src = "dip data" + (f" ({dnote})" if dnote else "")
        if dip_src is None and np.isfinite(meta.get("dip", np.nan)) and \
                np.isfinite(meta.get("dipazi", np.nan)):
            tr["DIP"], tr["DIPAZI"] = float(meta["dip"]), float(meta["dipazi"])
            dip_src = "constant (crossing_meta)"
        if dip_src is None and surfaces and "X" in tr:
            d, az = geo.dip_along(tr["X"].to_numpy(), tr["Y"].to_numpy(),
                                  tr["TVDSS"].to_numpy(), surfaces,
                                  opts.get("silt_pattern") or SILT_PATTERN)
            if d is not None and np.isfinite(d).any():
                ok = np.isfinite(d)
                tr["DIP"] = np.interp(md, md[ok], d[ok])
                tr["DIPAZI"] = _interp_angle(md, md[ok], az[ok])
                dip_src = "surfaces"
        if dip_src:
            tr["ALPHA_CALC"] = attack_angle(tr["INC"], tr["AZI"], tr["DIP"], tr["DIPAZI"])
            tr["APPDIP"] = apparent_dip(tr["AZI"], tr["DIP"], tr["DIPAZI"])
        else:
            notes.append("survey but no dip (dip data, constant or surfaces): "
                         "angles not calculated")
        tr.attrs["dip_source"] = dip_src or ""
    elif dips_df is not None:
        notes.append("dip data without a survey: angles cannot be calculated")

    # --- provided angles as an along-hole curve (dense tables only)
    if ang is not None and _angles_dense(ang):
        a = ang.dropna(subset=["ANGLE"])
        prov = np.interp(md, a["MD"], a["ANGLE"], left=np.nan, right=np.nan)
        if (a["ANGLE"] >= 0).all() and "ALPHA_CALC" in tr:
            prov = np.abs(prov) * np.sign(tr["ALPHA_CALC"].to_numpy())
            notes.append("provided angles unsigned: sign from calculated angle")
        tr["ALPHA_PROV"] = prov

    src = opts.get("angle_source", ANGLE_SOURCE)
    use_prov = ("ALPHA_PROV" in tr and src != "calculated" and
                (not (ang["ANGLE"] >= 0).all() or "ALPHA_CALC" in tr))
    if use_prov:
        tr["ALPHA"] = tr["ALPHA_PROV"]
        tr.attrs["alpha_source"] = "provided (along hole)"
    elif "ALPHA_CALC" in tr:
        tr["ALPHA"] = tr["ALPHA_CALC"]
        tr.attrs["alpha_source"] = "calculated (survey + dip)"
    else:
        tr.attrs["alpha_source"] = ("provided at picks" if ang is not None
                                    else "none")
    if ang is not None and not _angles_dense(ang) and "ALPHA" in tr:
        tr.attrs["alpha_source"] += " + provided at picks"
    if "ALPHA" in tr:
        a = tr["ALPHA"].fillna(0).to_numpy()
        dmd = np.diff(md, prepend=md[0])
        tr["STRAT"] = np.cumsum(dmd * np.sin(np.radians(a)))
        tr["DALPHA30"] = _rate(md, a, TURN_WINDOW_MD)

    # --- logs (already merged on their own grid)
    if log is not None:
        for c in ("GR", "VSH", "DT"):
            v = log[c].to_numpy(float)
            ok = ~np.isnan(v)
            if ok.sum() > 1:
                tr[c] = np.interp(md, log["DEPTH"][ok], v[ok], left=np.nan, right=np.nan)
                near = np.interp(md, log["DEPTH"], ok.astype(float))
                tr.loc[near < 0.5, c] = np.nan
        if "DT" in tr:
            tr["UCS"] = ucs_from_dt(tr["DT"])

    # --- drilling
    if dr is not None and len(dr) > 1:
        for c in ("ROP", "WOB", "RPM", "TORQUE", "STEER", "TF", "MSE"):
            if c in dr.columns and dr[c].notna().sum() > 1:
                d = dr.dropna(subset=[c])
                if c == "TF":
                    tr[c] = _interp_angle(md, d["MD"], d[c])
                    tr.loc[(md < d["MD"].min()) | (md > d["MD"].max()), c] = np.nan
                else:
                    tr[c] = np.interp(md, d["MD"], d[c], left=np.nan, right=np.nan)
        units = (("kN", "kNm", "m/h") if dr_info.get("units_converted")
                 else (meta["wob_unit"], meta["torque_unit"], meta["rop_unit"]))
        if "MSE" not in tr.columns and all(c in tr.columns for c in
                                           ("ROP", "WOB", "RPM", "TORQUE")):
            tr["MSE"] = mse_mpa(tr["WOB"], tr["RPM"], tr["TORQUE"], tr["ROP"],
                                meta["bit_size_in"], *units)
        missing = [c for c in ("ROP", "WOB", "RPM", "TORQUE") if c not in tr.columns]
        if missing:
            notes.append(f"drilling: no {', '.join(missing)} found")
        if "STEER" in tr.columns and "TF" in tr.columns and "BUILD30" in tr.columns:
            s = tr["STEER"].to_numpy(float)
            s = s / 100.0 if np.nanmax(s) > 1.5 else s
            tr["CMD_BUILD30"] = s * meta["dls_capacity"] * np.cos(np.radians(tr["TF"]))
    tr.attrs["notes"] = notes
    tr.attrs["drilling_info"] = dr_info
    return tr


# ---------------------------------------------------------------------------
# Layer intervals
# ---------------------------------------------------------------------------

def _layer(top, base, name, key=None, tst=np.nan, kind_hint=None, dir_hint=None,
           entry_surface="", exit_surface="", src=""):
    return {"top": float(top), "base": float(base), "name": name,
            "key": key or cio.silt_key(name), "tst": tst, "kind_hint": kind_hint,
            "dir_hint": dir_hint, "entry_surface": entry_surface,
            "exit_surface": exit_surface, "src": src}


def detect_layers(tr, meta):
    """Silty runs along the wellbore from VSH (or GR) cut-offs."""
    vmin = meta.get("vsh_min", np.nan)
    vmin = LAYER_DETECT["vsh_min"] if not np.isfinite(vmin) else vmin
    gmin = meta.get("gr_min", np.nan)
    gmin = LAYER_DETECT["gr_min"] if not np.isfinite(gmin) else gmin
    if "VSH" in tr and tr["VSH"].notna().sum() > 10:
        flag, src = (tr["VSH"] >= vmin).to_numpy(), f"VSH>={vmin:g}"
    elif "GR" in tr and tr["GR"].notna().sum() > 10:
        flag, src = (tr["GR"] >= gmin).to_numpy(), f"GR>={gmin:g}"
    else:
        return [], "no VSH/GR"
    md = tr["MD"].to_numpy()
    runs, start = [], None
    for i, f in enumerate(flag):
        if f and start is None:
            start = i
        elif not f and start is not None:
            runs.append([md[start], md[i - 1]])
            start = None
    if start is not None:
        runs.append([md[start], md[-1]])
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= LAYER_DETECT["merge_gap"]:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    keep = [r for r in merged if r[1] - r[0] >= LAYER_DETECT["min_md"]]
    return [_layer(a, b, f"L{i + 1}", src=src) for i, (a, b) in enumerate(keep)], src


def picked_layers(path):
    df = read_table(path, LAYER_ALIASES, ("TOP", "BASE"))
    out = []
    for i, r in df.iterrows():
        if pd.isna(r["TOP"]) or pd.isna(r["BASE"]):
            continue
        t, b = sorted((float(r["TOP"]), float(r["BASE"])))
        nm = str(r["NAME"]).strip() if "NAME" in df and not pd.isna(r.get("NAME")) else f"P{i + 1}"
        tst = float(r["TST"]) if "TST" in df and not pd.isna(r.get("TST")) else np.nan
        out.append(_layer(t, b, nm, tst=tst, src="picked"))
    return out


def _sign_at(tr, md, ang_sparse=None, min_abs=0.02):
    """Sign of the attack angle at a pick: along-hole angle, else a signed
    provided angle nearby; 0 when unknown or smaller than min_abs."""
    if "ALPHA" in tr:
        a = float(np.interp(md, tr["MD"], tr["ALPHA"].fillna(0)))
        if abs(a) > min_abs:
            return np.sign(a)
    if ang_sparse is not None and len(ang_sparse) and (ang_sparse["ANGLE"] < 0).any():
        d = (ang_sparse["MD"] - md).abs()
        if d.min() <= ANGLE_MATCH_MD:
            v = ang_sparse.loc[d.idxmin(), "ANGLE"]
            return np.sign(v) if abs(v) > min_abs else 0.0
    return 0.0


def layers_from_tops(tops, tr, pattern, ang=None, paired_keys=()):
    """
    Turn formation-top picks into silt intervals along the wellbore.

    Surfaces matching `pattern` are grouped per layer ('Silt2 Top' and
    'Silt2 Base' -> 'silt2'). With both top and base picks the well's state
    (inside / outside the layer) toggles at every pick; the attack angle at
    the first pick tells whether the well started inside. Entering and
    leaving through different surfaces = crossing, through the same surface
    = bounce. If a layer has only top picks, the interval runs
    from the pick to the next pick of any surface.
    """
    if tops is None or tops.empty:
        return [], "no tops"
    tops = tops.sort_values("MD").reset_index(drop=True)
    rx = re.compile(pattern, re.I)
    is_silt = tops["SURFACE"].astype(str).apply(lambda s: bool(rx.search(s)))
    silt = tops[is_silt].copy()
    if silt.empty:
        return [], f"no tops match '{pattern}'"
    roles = silt["SURFACE"].apply(cio.surface_role)
    silt["KEY"] = [r[0] for r in roles]
    silt["ROLE"] = [r[1] for r in roles]
    md_lo, md_hi = float(tr["MD"].iloc[0]), float(tr["MD"].iloc[-1])
    out, toggled = [], 0
    for key, g in silt.groupby("KEY", sort=False):
        disp = re.sub(r"[\s_\-\.]*(top|base|bot|bottom|btm)$", "",
                      str(g["SURFACE"].iloc[0]), flags=re.I).strip() or key
        disp = re.sub(r"^(top|base|bot|bottom|btm)[\s_\-\.]+", "", disp, flags=re.I)
        if (g["ROLE"] == "base").any() or key in paired_keys:
            # The pick sequence is reliable; angles near zero are not. So the
            # state simply toggles at each pick. The angle is used only to
            # tell whether the well started inside the layer (first pick is
            # an exit), and only when it is clearly non-zero.
            first = g.iloc[0]
            s0 = _sign_at(tr, first["MD"], ang, min_abs=0.3)
            first_is_exit = s0 != 0 and ((first["ROLE"] or "top") == "top") != (s0 > 0)
            if s0 == 0:
                toggled += 1
            inside, entry = False, None
            if first_is_exit:
                out.append(_layer(md_lo, first["MD"], disp, key, kind_hint="truncated",
                                  exit_surface=first["SURFACE"], src="tops"))
                rows = g.iloc[1:]
            else:
                rows = g
            for _, p in rows.iterrows():
                role = p["ROLE"] or "top"
                if not inside:
                    inside, entry = True, p
                    continue
                e_role = entry["ROLE"] or "top"
                kind = "crossing" if e_role != role else "bounce"
                out.append(_layer(entry["MD"], p["MD"], disp, key, kind_hint=kind,
                                  dir_hint="down" if e_role == "top" else "up",
                                  entry_surface=entry["SURFACE"],
                                  exit_surface=p["SURFACE"], src="tops"))
                inside, entry = False, None
            if inside and entry is not None:
                out.append(_layer(entry["MD"], max(md_hi, entry["MD"] + 0.1), disp, key,
                                  kind_hint="truncated",
                                  dir_hint="down" if (entry["ROLE"] or "top") == "top" else "up",
                                  entry_surface=entry["SURFACE"], src="tops"))
        else:
            all_md = tops["MD"].to_numpy(float)
            for _, p in g.iterrows():
                nxt = all_md[all_md > p["MD"] + 1e-6]
                base = float(nxt[0]) if len(nxt) else md_hi
                out.append(_layer(p["MD"], base, disp, key, entry_surface=p["SURFACE"],
                                  src="tops (top + next pick)"))
    out.sort(key=lambda L: L["top"])
    src = "tops" + (f" ({toggled} layers: start state assumed outside)" if toggled else "")
    return out, src


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

def _med(s):
    s = pd.Series(s).dropna()
    return float(s.median()) if len(s) else np.nan


def _at(tr, col, md):
    if col not in tr.columns:
        return np.nan
    v = tr[["MD", col]].dropna()
    if len(v) < 2:
        return np.nan
    return float(np.interp(md, v["MD"], v[col]))


def _provided_angle(ang, md, key=None, exit_=False):
    """Provided angle nearest to `md` (within ANGLE_MATCH_MD), preferring rows
    whose surface belongs to the same layer. Uses ANGLE_EXIT/MD_EXIT for exits
    when those columns exist."""
    if ang is None or ang.empty:
        return np.nan
    if exit_ and "ANGLE_EXIT" in ang and "MD_EXIT" in ang:
        a = ang.dropna(subset=["MD_EXIT", "ANGLE_EXIT"])
        if len(a):
            d = (a["MD_EXIT"] - md).abs()
            if d.min() <= ANGLE_MATCH_MD:
                return float(a.loc[d.idxmin(), "ANGLE_EXIT"])
    cand = ang
    if key and "SURFACE" in ang and ang["SURFACE"].notna().any():
        same = ang[ang["SURFACE"].astype(str).apply(lambda s: cio.surface_role(s)[0] == key)]
        if len(same):
            cand = same
    d = (cand["MD"] - md).abs()
    if not len(d) or d.min() > ANGLE_MATCH_MD:
        if cand is not ang:
            d = (ang["MD"] - md).abs()
            cand = ang
            if d.min() > ANGLE_MATCH_MD:
                return np.nan
        else:
            return np.nan
    return float(cand.loc[d.idxmin(), "ANGLE"])


def _mistie(surf_picks, surface_name, md, window=150.0):
    """MD difference: surface intersection minus the tops pick of the same
    surface (nearest within `window` m); NaN when not available."""
    if surf_picks is None or not len(surf_picks) or not surface_name:
        return np.nan
    key, role = cio.surface_role(surface_name)
    cand = surf_picks[[cio.surface_role(n) == (key, role) for n in surf_picks["SURFACE"]]]
    if cand.empty:
        return np.nan
    d = cand["MD"] - md
    i = d.abs().idxmin()
    return float(d[i]) if abs(d[i]) <= window else np.nan


def make_events(name, tr, layers, meta, status, ang, opts):
    """One event per layer interval."""
    md = tr["MD"].to_numpy()
    mdmin, mdmax = md[0], md[-1]
    step = md[1] - md[0] if len(md) > 1 else GRID_STEP
    src_mode = opts.get("angle_source", ANGLE_SOURCE)
    ang_sparse = ang if (ang is not None and not _angles_dense(ang)) else None
    unsigned = ang is not None and len(ang) and (ang["ANGLE"] >= 0).all()
    events = []
    for L in layers:
        top, base = L["top"], L["base"]
        if base < mdmin - 1 or top > mdmax + 1:
            continue
        inl = (md >= top) & (md <= base)
        host = (md >= top - HOST_WINDOW_MD) & (md < top)

        # --- angles at entry / exit
        c_in, c_out = _at(tr, "ALPHA_CALC", top), _at(tr, "ALPHA_CALC", base)
        if ang_sparse is not None:
            p_in = _provided_angle(ang_sparse, top, L["key"])
            p_out = _provided_angle(ang_sparse, base, L["key"], exit_=True)
        else:
            p_in, p_out = _at(tr, "ALPHA_PROV", top), _at(tr, "ALPHA_PROV", base)
        s_dir = {"down": 1.0, "up": -1.0}.get(L["dir_hint"], 0.0)
        kind_h = L["kind_hint"]
        s_exit = s_dir if kind_h != "bounce" else -s_dir
        if unsigned:
            def signed(p, c, s):
                if not np.isfinite(p):
                    return p
                sg = np.sign(c) if np.isfinite(c) and abs(c) > 0.02 else s
                return abs(p) * (sg if sg != 0 else 1.0)
            p_in, p_out = signed(p_in, c_in, s_dir), signed(p_out, c_out, s_exit)
        if src_mode == "calculated" or (src_mode == "auto" and not np.isfinite(p_in)):
            a_in, a_out, a_src = c_in, c_out, "calculated"
        else:
            a_in, a_out, a_src = p_in, p_out, "provided"
        if not np.isfinite(a_in) and np.isfinite(c_in):
            a_in, a_out, a_src = c_in, c_out, "calculated"
        sign_known = (np.isfinite(a_in) and
                      (not unsigned or a_src == "calculated" or s_dir != 0 or np.isfinite(c_in)))

        # --- event type
        truncated = top <= mdmin + 1e-6 or base >= mdmax - 1e-6
        seg_alpha = tr.loc[inl, "ALPHA"].to_numpy() if "ALPHA" in tr else np.array([])
        sign_change = (len(seg_alpha) > 1 and
                       np.any(np.sign(seg_alpha[1:]) != np.sign(seg_alpha[:-1])))
        if status == "planned":
            kind = "planned"
        elif kind_h in ("crossing", "bounce", "truncated"):
            kind = kind_h
        elif truncated:
            kind = "truncated"
        elif np.isfinite(a_in) and np.isfinite(a_out) and sign_known:
            kind = "crossing" if np.sign(a_in) == np.sign(a_out) and abs(a_in) > 0.02 else "bounce"
        else:
            kind = "crossing"

        # --- thickness: picked > surfaces at the well > table > from angle > default
        tst, tst_src = L["tst"], "picked"
        thick = opts.get("thickness") or {}
        wk = (cio.norm_well(name), L["key"])
        tst_surf = np.nan
        pair = (opts.get("pairs") or {}).get(L["key"])
        if pair is not None and "X" in tr:
            mid = (top + base) / 2
            tst_surf = geo.thickness_at(pair, _at(tr, "X", mid), _at(tr, "Y", mid))
        if not np.isfinite(tst) and np.isfinite(tst_surf):
            tst, tst_src = tst_surf, "surfaces"
        if not np.isfinite(tst) and wk in thick:
            tst, tst_src = thick[wk], "table (well)"
        elif not np.isfinite(tst) and L["key"] in thick:
            tst, tst_src = thick[L["key"]], "table"
        if not np.isfinite(tst) and "STRAT" in tr and inl.any():
            s_in, s_out = _at(tr, "STRAT", top), _at(tr, "STRAT", base)
            strat = tr["STRAT"].to_numpy()
            if kind == "bounce":
                tst, tst_src = float(np.max(np.abs(strat[inl] - s_in))), "min (bounce)"
            else:
                tst, tst_src = abs(s_out - s_in), "from angle"
        if not np.isfinite(tst) and np.isfinite(meta.get("default_tst", np.nan)):
            tst, tst_src = float(meta["default_tst"]), "default"
        if not np.isfinite(tst):
            tst_src = ""

        md_layer = base - top
        sa = abs(np.sin(np.radians(a_in))) if np.isfinite(a_in) else np.nan
        md_expected = tst / sa if (np.isfinite(sa) and sa > 1e-4 and np.isfinite(tst)
                                   and kind != "bounce") else np.nan
        if kind == "bounce":
            lost, excess = md_layer, np.nan
        elif np.isfinite(md_expected):
            lost = max(0.0, md_layer - md_expected)
            excess = md_layer / md_expected if md_expected > 0 else np.nan
        else:
            lost = excess = np.nan
        if kind in ("planned", "truncated"):
            lost = excess = np.nan

        md_turn = np.nan
        if kind == "bounce" and len(seg_alpha) > 1:
            idx = np.where(np.sign(seg_alpha[1:]) != np.sign(seg_alpha[:-1]))[0]
            if len(idx):
                md_turn = float(md[inl][idx[0] + 1] - top)

        if "AZI" in tr and "DIP" in tr:
            i_top = int(np.argmin(np.abs(md - top)))
            azi_in, dip_in = _at(tr, "AZI", top), _at(tr, "DIP", top)
            dcls = dip_class(azi_in, dip_in, float(tr["DIPAZI"].iloc[i_top]))
        else:
            azi_in = dip_in = np.nan
            dcls = "unknown"
        if np.isfinite(a_in) and sign_known and a_in != 0:
            direction = "down-section" if a_in > 0 else "up-section"
        elif s_dir:
            direction = "down-section" if s_dir > 0 else "up-section"
        else:
            direction = "unknown"

        low_md = (float(((tr["ALPHA"].abs() < LOW_ANGLE_DEG) &
                         (md >= top - HOST_WINDOW_MD) & (md <= base)).sum() * step)
                  if "ALPHA" in tr else np.nan)

        def r(v, n=3):
            return round(float(v), n) if v is not None and np.isfinite(v) else np.nan

        ev = {
            "well": name, "status": status, "layer": L["name"], "detect": L["src"],
            "entry_surface": L["entry_surface"], "exit_surface": L["exit_surface"],
            "md_top": r(top, 2), "md_base": r(base, 2),
            "kind": kind, "wiggled": bool(sign_change), "class": f"{direction} / {dcls}",
            "direction": direction, "dip_class": dcls,
            "alpha_in": r(a_in), "abs_alpha_in": r(abs(a_in)) if np.isfinite(a_in) else np.nan,
            "alpha_out": r(a_out), "alpha_source": a_src if np.isfinite(a_in) else "",
            "alpha_in_provided": r(p_in), "alpha_in_calc": r(c_in),
            "alpha_diff": r(abs(p_in) - abs(c_in)) if np.isfinite(p_in) and np.isfinite(c_in) else np.nan,
            "inc_in": r(_at(tr, "INC", top), 2), "azi_in": r(azi_in, 1),
            "dip_in": r(dip_in, 2), "appdip_in": r(_at(tr, "APPDIP", top)),
            "tst": r(tst), "tst_source": tst_src, "tst_surfaces": r(tst_surf),
            "mistie_entry_md": r(_mistie(opts.get("surf_picks"), L["entry_surface"], top), 2),
            "mistie_exit_md": r(_mistie(opts.get("surf_picks"), L["exit_surface"], base), 2),
            "md_in_layer": r(md_layer, 2), "md_expected": r(md_expected, 2),
            "excess_ratio": r(excess), "lost_md": r(lost, 2), "md_to_turn": r(md_turn, 2),
            "low_angle_md": r(low_md, 1),
            "sensor_offset": meta["sensor_offset_m"],
            "blind": bool(md_layer < meta["sensor_offset_m"]),
            "bha": meta.get("bha", ""),
        }
        if "DALPHA30" in tr:
            ev["dalpha_layer"] = r(_med(tr.loc[inl, "DALPHA30"].abs()))
            ev["dalpha_host"] = r(_med(tr.loc[host, "DALPHA30"].abs()))
            ev["turn_ratio"] = (r(ev["dalpha_layer"] / ev["dalpha_host"])
                                if np.isfinite(ev["dalpha_host"]) and ev["dalpha_host"] > 1e-3
                                else np.nan)
        for c, key in (("MSE", "mse"), ("ROP", "rop"), ("TORQUE", "torque"),
                       ("WOB", "wob"), ("RPM", "rpm"), ("UCS", "ucs")):
            if c in tr.columns:
                lay_v, host_v = _med(tr.loc[inl, c]), _med(tr.loc[host, c])
                ev[f"{key}_layer"] = r(lay_v, 2)
                ev[f"{key}_host"] = r(host_v, 2)
                ev[f"{key}_contrast"] = (r(lay_v / host_v) if np.isfinite(lay_v)
                                         and np.isfinite(host_v) and host_v > 0 else np.nan)
        if "CMD_BUILD30" in tr.columns:
            def eff(mask):
                c = tr.loc[mask, "CMD_BUILD30"]
                b = tr.loc[mask, "BUILD30"]
                ok = c.abs() > 0.5
                return _med(b[ok] / c[ok]) if ok.sum() >= 3 else np.nan
            ev["steer_eff_layer"] = r(eff(inl))
            ev["steer_eff_host"] = r(eff(host))
        ev["trouble"] = bool(
            kind in ("crossing", "bounce") and (
                (np.isfinite(lost) and lost >= TROUBLE["lost_md"]) or
                (np.isfinite(excess) and excess >= TROUBLE["excess_ratio"])))
        events.append(ev)
    return events


# ---------------------------------------------------------------------------
# Envelope and threshold
# ---------------------------------------------------------------------------

def _boot_ci(x, stat=np.median, n=1000, q=(10, 90), seed=0):
    x = np.asarray(pd.Series(x).dropna(), float)
    if len(x) < 3:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    bs = [stat(rng.choice(x, len(x))) for _ in range(n)]
    return tuple(float(v) for v in np.percentile(bs, q))


def envelope(ev: pd.DataFrame) -> pd.DataFrame:
    """Trouble rate and lost MD per |alpha| bin, overall and per class."""
    ev = ev[ev["kind"].isin(["crossing", "bounce"])].copy()
    if ev.empty:
        return pd.DataFrame()
    labels = [f"{a:g}-{b:g}" for a, b in zip(ALPHA_BINS[:-1], ALPHA_BINS[1:])]
    ev["alpha_bin"] = pd.cut(ev["abs_alpha_in"], ALPHA_BINS, labels=labels,
                             include_lowest=True)
    rows = []
    for grp_name, g in [("all", ev)] + list(ev.groupby("class")):
        for b, gb in g.groupby("alpha_bin", observed=True):
            lo, hi = _boot_ci(gb["lost_md"])
            rows.append({
                "group": grp_name, "alpha_bin": str(b), "n": len(gb),
                "n_bounce": int((gb["kind"] == "bounce").sum()),
                "trouble_rate": round(gb["trouble"].mean(), 3),
                "lost_md_median": round(_med(gb["lost_md"]), 1),
                "lost_md_p10": round(lo, 1) if np.isfinite(lo) else np.nan,
                "lost_md_p90": round(hi, 1) if np.isfinite(hi) else np.nan,
                "md_in_layer_median": round(_med(gb["md_in_layer"]), 1),
            })
    return pd.DataFrame(rows)


def threshold_search(ev: pd.DataFrame, min_side=3):
    """1-split search on |alpha_in| maximising trouble-rate difference."""
    ev = ev[ev["kind"].isin(["crossing", "bounce"])].dropna(subset=["abs_alpha_in"])
    if len(ev) < 2 * min_side:
        return None
    a = np.sort(ev["abs_alpha_in"].unique())
    best = None
    for t in (a[:-1] + a[1:]) / 2:
        lo, hi = ev[ev["abs_alpha_in"] < t], ev[ev["abs_alpha_in"] >= t]
        if len(lo) < min_side or len(hi) < min_side:
            continue
        diff = lo["trouble"].mean() - hi["trouble"].mean()
        if best is None or diff > best["diff"]:
            best = {"alpha": round(float(t), 2), "diff": float(diff),
                    "rate_below": round(lo["trouble"].mean(), 3), "n_below": len(lo),
                    "rate_above": round(hi["trouble"].mean(), 3), "n_above": len(hi)}
    return best


def score_plan(ev: pd.DataFrame, hist: pd.DataFrame, thr) -> pd.DataFrame:
    """Score planned crossings against the historical events."""
    plan = ev[ev["status"] == "planned"].copy()
    if plan.empty:
        return plan
    hist = hist[hist["kind"].isin(["crossing", "bounce"])]
    rows = []
    for _, p in plan.iterrows():
        a = p["abs_alpha_in"]
        near = hist[(hist["abs_alpha_in"] - a).abs() <= max(0.5, 0.3 * a)]
        same = near[near["class"] == p["class"]]
        r = dict(p)
        r["hist_n_similar"] = len(near)
        r["hist_trouble_rate"] = round(near["trouble"].mean(), 3) if len(near) else np.nan
        r["hist_n_same_class"] = len(same)
        r["hist_trouble_same_class"] = (round(same["trouble"].mean(), 3)
                                        if len(same) else np.nan)
        r["threshold_alpha"] = thr["alpha"] if thr else np.nan
        if thr and a < thr["alpha"]:
            r["risk"] = "HIGH"
        elif len(near) and near["trouble"].mean() >= 0.3:
            r["risk"] = "ELEVATED"
        elif len(near) == 0:
            r["risk"] = "NO ANALOGUES"
        else:
            r["risk"] = "LOW"
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _clean(v):
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def _records(df):
    return [{k: _clean(v) for k, v in r.items()} for r in df.to_dict("records")]


def inspect(data_dir, opts):
    """Print what was found for every well and how columns/channels mapped."""
    wells, notes = discover(Path(data_dir), opts)
    print(f"Data folder: {data_dir}\n")
    for n in notes:
        print(f"  {n}")
    for k, w in wells.items():
        print(f"\n== {w['name']}")
        for line in w["info"]:
            print(f"  {line}")
        if w.get("logs"):
            log, _, src, err = merge_logs(w["logs"])
            for f, e in err.items():
                print(f"  ! log {f}: {e}")
            if log is not None:
                print(f"  merged logs {log['DEPTH'].min():.1f}-{log['DEPTH'].max():.1f} m; "
                      + ", ".join(f"{c}<-{f}" for c, f in src.items()))
                if "VSH" not in src and "GR" not in src:
                    print("  ! no VSH or GR: silts cannot be detected from logs")
        for role in ("survey", "dip", "layers", "drilling"):
            if w.get(role):
                print(f"  {role:<9}: {Path(w[role]).name}")
        sv, info = _survey_for(w)
        if sv is not None:
            cols = [c for c in ("X", "Y", "Z", "TVDSS", "TVD", "AZI_GN") if c in sv]
            print(f"  survey: {len(sv)} stations, MD {sv['MD'].min():.0f}-{sv['MD'].max():.0f}"
                  + (f", also {', '.join(cols)}" if cols else "")
                  + (f", wellhead {info['head_x']:.1f}/{info['head_y']:.1f} datum {info.get('datum')}"
                     if np.isfinite(info.get("head_x", np.nan)) else ""))
        if w.get("head"):
            print(f"  wellhead (wellheads file): x={w['head']['x']:.1f} y={w['head']['y']:.1f} "
                  f"datum={w['head'].get('datum')}")
        dd = w.get("dips_df")
        if w.get("dip"):
            try:
                dd, dinfo = cio.read_dips(w["dip"])
                print(f"  dip columns {dinfo['mapping']}" + (f" ({dinfo['note']})" if dinfo.get("note") else ""))
            except Exception as e:
                print(f"  ! dip file unreadable: {e}")
                dd = None
        if dd is not None and len(dd):
            dm, dnote = cio.dip_model(dd, opts.get("dip_type") or DIP_TYPE_PATTERN,
                                      opts.get("dip_window") or DIP_WINDOW_MD)
            types = (", types: " + ", ".join(map(str, dd["TYPE"].dropna().unique()[:8]))
                     if "TYPE" in dd else "")
            print(f"  dips: {len(dd)} rows, MD {dd['MD'].min():.0f}-{dd['MD'].max():.0f}, "
                  f"dip {dd['DIP'].median():.1f} deg median{types}; {dnote}")
        if w.get("drilling"):
            p = Path(w["drilling"])
            try:
                df, info = cio.read_drilling(p)
                if p.suffix.lower() == ".dlis":
                    print(f"  drilling frame {info['frame']}, index {info['index']}, "
                          f"well in file: {info['well_name_in_file']}")
                    for c, s_ in info["channels"].items():
                        print(f"    {c:<7} <- {s_}")
                    print(f"    {info['samples_in']} samples -> {info['md_bins_out']} "
                          f"on-bottom MD bins ({df['MD'].min():.1f}-{df['MD'].max():.1f} m)")
                    for nt in info["notes"]:
                        print(f"    ! {nt}")
                else:
                    print(f"  drilling columns {info['mapping']}")
            except Exception as e:
                print(f"  ! drilling unreadable ({e})")
                if p.suffix.lower() == ".dlis":
                    try:
                        print(cio.describe_dlis(p))
                    except Exception:
                        pass
        for kind in ("tops_df", "angles_df"):
            d = w.get(kind)
            if d is not None and len(d):
                print(f"  {kind[:-3]}: {len(d)} rows, MD {d['MD'].min():.1f}-{d['MD'].max():.1f}"
                      + (f", surfaces: {', '.join(map(str, d['SURFACE'].dropna().unique()[:12]))}"
                         if "SURFACE" in d else ""))
                if kind == "angles_df":
                    print(f"    angles {'signed' if (d['ANGLE'] < 0).any() else 'unsigned'}, "
                          f"{'along-hole curve' if _angles_dense(d) else 'values at picks'}")
        if w.get("tops_df") is not None:
            rx = re.compile(opts.get("silt_pattern") or SILT_PATTERN, re.I)
            silts = sorted({s_ for s_ in w["tops_df"]["SURFACE"].astype(str) if rx.search(s_)})
            print(f"  silt surfaces in tops (pattern '{rx.pattern}'): {silts or 'NONE'}")
    return 0


def run(data_dir, out_dir, opts):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    (out_dir / "tracks").mkdir(parents=True, exist_ok=True)
    wells, notes = discover(data_dir, opts)
    if not wells:
        print(f"No wells found in {data_dir}", file=sys.stderr)
        return 1
    meta_all = read_meta(data_dir)
    for k in ("vsh_min", "gr_min", "min_md"):
        if opts.get(k) is not None:
            LAYER_DETECT[k] = opts[k]
    pattern = opts.get("silt_pattern") or SILT_PATTERN

    for n in notes:
        print(f"  {n}")
    print(f"Found {len(wells)} well(s)\n")
    # layers that have base picks anywhere (any well's tops, or surfaces)
    paired = set()
    for w in wells.values():
        t = w.get("tops_df")
        if t is not None and len(t):
            for sname in t["SURFACE"].dropna().astype(str):
                k_, r_ = cio.surface_role(sname)
                if r_ == "base":
                    paired.add(k_)
        paired |= set(geo.layer_pairs(w.get("surfaces") or {}))
    all_ev, tracks = [], {}
    for k, files in wells.items():
        name = files["name"]
        meta = dict(DEFAULT_META, **meta_all.get(k, {}))
        if opts.get("default_tst") is not None and not np.isfinite(meta["default_tst"]):
            meta["default_tst"] = opts["default_tst"]
        # drilled = anything recorded while drilling; planned = survey + picks only,
        # or status=planned in crossing_meta.
        drilled = bool(files.get("logs")) or any(
            files.get(x) is not None for x in ("drilling", "tops_df", "angles_df"))
        status = str(meta.get("status") or "").strip().lower() or \
            ("drilled" if drilled else "planned")
        if not files.get("layers") and files.get("tops_df") is None and not files.get("logs"):
            if not files.get("survey") and files.get("survey_df") is None:
                notes.append(f"{name}: skipped (no tops, layers or log)")
                print(f"• {name}: skipped (no tops, layers or log)")
                continue
        only_logs = not any(files.get(x) is not None for x in
                            ("survey", "survey_df", "drilling", "tops_df", "angles_df",
                             "dips_df", "dip", "layers"))
        if only_logs and files.get("logs"):
            lg, _, _, err = merge_logs(files["logs"])
            if lg is None:
                notes.append(f"{name}: skipped (not a readable log: "
                             f"{'; '.join(err.values())})")
                print(f"• {name}: skipped (no readable log)")
                continue
        try:
            tr = build_track(name, files, meta, opts)
        except Exception as e:
            print(f"• {name}: skipped ({e})")
            notes.append(f"{name}: skipped ({e})")
            continue
        surfaces = files.get("surfaces") or {}
        surf_picks = None
        if surfaces and "X" in tr:
            surf_picks = geo.intersections(tr["MD"].to_numpy(), tr["X"].to_numpy(),
                                           tr["Y"].to_numpy(), tr["TVDSS"].to_numpy(),
                                           surfaces, pattern)
        if files.get("layers"):
            layers, src = picked_layers(files["layers"]), "picked"
        elif files.get("tops_df") is not None:
            layers, src = layers_from_tops(files["tops_df"], tr, pattern,
                                           files.get("angles_df"), paired)
        elif surf_picks is not None and len(surf_picks):
            layers, src = layers_from_tops(surf_picks, tr, pattern, files.get("angles_df"), paired)
            src = "surfaces" + src[4:]
        elif status == "drilled":
            layers, src = detect_layers(tr, meta)
        else:
            layers, src = [], "none"
        evs = make_events(name, tr, layers, meta, status, files.get("angles_df"),
                          dict(opts, thickness=files.get("thickness"),
                               pairs=geo.layer_pairs(surfaces) if surfaces else {},
                               surf_picks=surf_picks))
        all_ev += evs

        cols = [c for c in ("MD", "X", "Y", "TVDSS", "INC", "AZI", "DIP", "DIPAZI", "ALPHA", "ALPHA_CALC",
                            "ALPHA_PROV", "APPDIP", "STRAT", "BUILD30", "DALPHA30",
                            "GR", "VSH", "DT", "UCS", "ROP", "WOB", "RPM", "TORQUE", "MSE",
                            "STEER", "TF", "CMD_BUILD30") if c in tr.columns]
        tr[cols].round(4).to_csv(out_dir / "tracks" / f"{name}_track.csv", index=False)
        kk = max(len(tr) // 1500, 1)
        sub = tr.iloc[::kk]

        def ser(c, nd):
            return ([None if pd.isna(v) else round(float(v), nd) for v in sub[c]]
                    if c in sub else None)
        tracks[name] = {
            "status": status, "dip_source": tr.attrs.get("dip_source", ""),
            "alpha_source": tr.attrs.get("alpha_source", ""),
            "md": [round(float(v), 2) for v in sub["MD"]],
            "alpha": ser("ALPHA", 3), "strat": ser("STRAT", 3),
            "vsh": ser("VSH", 3), "mse": ser("MSE", 1), "rop": ser("ROP", 1),
            "layers": [[round(L["top"], 2), round(L["base"], 2), L["name"]] for L in layers],
            "notes": tr.attrs.get("notes", []),
        }
        nk = pd.Series([e["kind"] for e in evs], dtype=object).value_counts().to_dict()
        print(f"• {name} [{status}]  angle: {tr.attrs.get('alpha_source', '')}  "
              f"layers: {len(layers)} ({src})  events: {nk}")
        extra = []
        if tr.attrs.get("dip_source"):
            extra.append(f"dip: {tr.attrs['dip_source']}")
        if tr.attrs.get("path"):
            extra.append(f"path: {tr.attrs['path']}")
        if tr.attrs.get("azimuth"):
            extra.append(f"azimuth: {tr.attrs['azimuth']}")
        if tr.attrs.get("log_sources"):
            ls = tr.attrs["log_sources"]
            extra.append("logs: " + ", ".join(f"{c}<-{f}" for c, f in ls.items()
                                              if c in ("VSH", "GR", "DT", "PHIF")))
        if extra:
            print("    " + " | ".join(extra))
        for nt in tr.attrs.get("notes", []):
            print(f"    ! {nt}")

    ev = pd.DataFrame(all_ev)
    if ev.empty:
        print("\nNo events found. Run with --inspect to check the inputs.")
        return 1
    hist = ev[ev["status"] == "drilled"]
    env = envelope(hist)
    thr = threshold_search(hist)
    thr_cls = {}
    for cls, g in hist.groupby("class"):
        t = threshold_search(g)
        if t:
            thr_cls[cls] = t
    plan = score_plan(ev, hist, thr)

    ev.to_csv(out_dir / "events.csv", index=False)
    env.to_csv(out_dir / "envelope.csv", index=False)
    if len(plan):
        plan.to_csv(out_dir / "plan_risk.csv", index=False)

    payload = {
        "events": _records(ev), "envelope": _records(env) if len(env) else [],
        "threshold": thr, "threshold_by_class": thr_cls,
        "plan": _records(plan) if len(plan) else [],
        "tracks": tracks,
        "config": {"alphaBins": ALPHA_BINS, "tstBins": TST_BINS[:-1] + [None],
                   "tstLabels": TST_LABELS, "trouble": TROUBLE,
                   "lowAngle": LOW_ANGLE_DEG, "layerDetect": LAYER_DETECT,
                   "hostWindow": HOST_WINDOW_MD},
        "notes": notes,
    }
    tpl = Path(__file__).with_name("crossing_template.html")
    html = tpl.read_text(encoding="utf-8").replace(
        "/*__DATA__*/", json.dumps(payload, separators=(",", ":"), allow_nan=False))
    (out_dir / "crossing_dashboard.html").write_text(html, encoding="utf-8")

    n_hist = int(hist["kind"].isin(["crossing", "bounce"]).sum())
    print(f"\n{n_hist} historical crossing/bounce events, "
          f"{int((ev['status'] == 'planned').sum())} planned crossings")
    if "alpha_diff" in ev and ev["alpha_diff"].notna().any():
        d = ev["alpha_diff"].dropna()
        print(f"Provided vs calculated |angle|: median diff {d.median():+.2f} deg, "
              f"90% within {d.abs().quantile(.9):.2f} deg (n={len(d)})")
    if thr:
        print(f"Threshold |alpha| ~ {thr['alpha']} deg: trouble rate "
              f"{thr['rate_below']:.0%} below (n={thr['n_below']}) vs "
              f"{thr['rate_above']:.0%} above (n={thr['n_above']})")
    print(f"\nOutputs in {out_dir}: events.csv, envelope.csv"
          f"{', plan_risk.csv' if len(plan) else ''}, tracks/, crossing_dashboard.html")
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Silty-layer crossing / attack-angle analysis.")
    p.add_argument("--project", default=None,
                   help="Project folder (projects/<field>, see project_layout.py)")
    p.add_argument("--data", default=None,
                   help="Folder with well files (flat layout) or a project folder")
    p.add_argument("--out", default=None,
                   help="Output folder (default <project>/output, or "
                        "output/<folder name> for a flat data folder)")
    p.add_argument("--init", metavar="PROJECT", default=None,
                   help="Create an empty project folder (projects/<field>) with "
                        "one sub-folder per data type, then stop")
    p.add_argument("--inspect", action="store_true",
                   help="List what was found per well and how it mapped, then stop")
    p.add_argument("--tops", help="Combined formation-tops file (Excel/CSV, Well column)")
    p.add_argument("--angles", help="Combined crossing-angle file (Excel/CSV, Well column)")
    p.add_argument("--thickness", help="Layer thickness table (Name, TST)")
    p.add_argument("--drilling-dir", help="Folder (searched recursively) of drilling DLIS files")
    p.add_argument("--logs-dir", help="Folder tree of CPI / composite log files "
                   "(LAS or ASCII), matched to wells by the LAS WELL header or names")
    p.add_argument("--surveys", help="Combined deviation-survey file (Well column)")
    p.add_argument("--dips", help="Combined dip-data file (Well column)")
    p.add_argument("--dip-type", default=None,
                   help=f"Regex for bedding-dip types in the dip data (default '{DIP_TYPE_PATTERN}')")
    p.add_argument("--dip-window", type=float, default=None,
                   help=f"Smoothing window for dip picks, m (default {DIP_WINDOW_MD:g})")
    p.add_argument("--surfaces", help="Folder of surfaces (default <data>/surfaces)")
    p.add_argument("--wellheads", help="Wellhead table: Well, X, Y, datum elevation")
    p.add_argument("--azimuth-ref", choices=["auto", "tn", "gn"], default=None,
                   help="Survey azimuth to use when both true and grid north exist")
    p.add_argument("--silt-pattern", default=None,
                   help=f"Regex for silt surfaces in the tops (default '{SILT_PATTERN}')")
    p.add_argument("--angle-source", choices=["auto", "provided", "calculated"],
                   default=ANGLE_SOURCE, help="Which attack angle to use per event")
    p.add_argument("--default-tst", type=float, default=None,
                   help="Fallback layer thickness (m) when nothing else gives one")
    p.add_argument("--vsh-min", type=float, default=None,
                   help=f"VSH cut-off for log-detected layers (default {LAYER_DETECT['vsh_min']})")
    p.add_argument("--gr-min", type=float, default=None,
                   help=f"GR cut-off when VSH is missing (default {LAYER_DETECT['gr_min']})")
    p.add_argument("--min-md", type=float, default=None,
                   help=f"Minimum log-detected layer length, m (default {LAYER_DETECT['min_md']})")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    here = Path(__file__).parent

    def absp(x):
        if x is None:
            return None
        return Path(x) if Path(x).is_absolute() else (Path.cwd() / x if (Path.cwd() / x).exists() else here / x)
    if a.init:
        target = Path(a.init) if Path(a.init).is_absolute() else here / a.init
        pl.create(target)
        print(f"Created {target} with folders:")
        for key, sub in pl.LAYOUT.items():
            print(f"  {sub + '/':<16} {pl.FOLDER_NOTES.get(key, '').splitlines()[0]}")
        return 0
    if a.project or a.data:
        d = absp(a.project or a.data)
    else:
        projects = [p for p in (here / "projects").glob("*") if p.is_dir()] \
            if (here / "projects").is_dir() else []
        if len(projects) != 1:
            print("Which data? " + ("Projects: " + ", ".join(p.name for p in projects)
                                    if projects else "No projects yet.")
                  + "\n  python crossing_analysis.py --project projects/<field>"
                  "\n  python crossing_analysis.py --init projects/<field>     (new, empty)"
                  "\n  python crossing_analysis.py --data examples/crossing_demo  (demo)",
                  file=sys.stderr)
            return 1
        d = projects[0]
    o = absp(a.out) if a.out else (pl.paths(d)["out_crossings"] if pl.is_project(d)
                                   else here / "output" / d.name)
    opts = {"tops": absp(a.tops), "angles": absp(a.angles), "thickness": absp(a.thickness),
            "drilling_dir": absp(a.drilling_dir), "silt_pattern": a.silt_pattern,
            "logs_dir": absp(a.logs_dir), "surveys": absp(a.surveys), "dips": absp(a.dips),
            "dip_type": a.dip_type, "dip_window": a.dip_window,
            "surfaces": absp(a.surfaces), "wellheads": absp(a.wellheads),
            "azimuth_ref": a.azimuth_ref,
            "angle_source": a.angle_source, "default_tst": a.default_tst,
            "vsh_min": a.vsh_min, "gr_min": a.gr_min, "min_md": a.min_md}
    if a.inspect:
        return inspect(d, opts)
    return run(d, o, opts)


if __name__ == "__main__":
    raise SystemExit(main())
