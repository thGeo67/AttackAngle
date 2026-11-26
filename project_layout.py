#!/usr/bin/env python3
"""
project_layout.py
=================
Data for the attack-angle analysis is kept per field ("project"), with one
folder per data type:

    projects/<field>/
    ├── raw/                vendor deliveries, kept exactly as received
    ├── logs/
    │   ├── cpi/            CPI / interpretation logs   (LAS, ASCII, DLIS)
    │   └── composite/      composite logs              (LAS, ASCII, DLIS)
    ├── drilling/           drilling-parameter logs     (DLIS)
    ├── surveys/            deviation surveys (.dev, Excel, CSV) + wellheads.xlsx
    ├── dips/               dip data                    (Excel)
    ├── tops/               formation tops              (Excel)
    ├── angles/             calculated crossing angles  (Excel)
    ├── surfaces/           geomodel horizons           (IRAP classic, ZMAP+, XYZ)
    ├── config/             crossing_meta.csv, layer_thickness.xlsx
    └── output/             results of crossing_analysis.py

Create an empty one with:  python crossing_analysis.py --init projects/<field>

Inside a type folder a file is named after its well ('15_9-F-1 A.las',
'15_9-F-1 A.dev'); role suffixes such as '_CPI' or '_Survey' are allowed but
not needed. Files covering several wells (FM_tops.xlsx, dips.xlsx, ...) need a
'Well' column.
"""

from __future__ import annotations

import re
from pathlib import Path

LAYOUT = {
    "raw": "raw",
    "cpi": "logs/cpi",
    "composite": "logs/composite",
    "drilling": "drilling",
    "surveys": "surveys",
    "dips": "dips",
    "tops": "tops",
    "angles": "angles",
    "surfaces": "surfaces",
    "config": "config",
    "out_crossings": "output",
}

# Role suffixes that may still be on file names inside type folders.
ROLE_SUFFIXES = ("_cpi", "_comp", "_composite", "_logs", "_survey", "_deviation",
                 "_dev", "_dip", "_dips", "_drilling", "_tops", "_zones",
                 "_angles", "_layers")

FOLDER_NOTES = {
    "raw": """RAW - vendor deliveries, exactly as received.
Not read by the script. Keep originals here and copy the usable files into
the other folders.""",
    "cpi": """CPI LOGS - one file per well, named after the well.
  Example:  15_9-F-1 A.las
  Formats:  LAS 2.0 (wrapped or not), column ASCII (.asc/.txt), DLIS
  Needs:    VSH (or GR) - marks the silty layers when there are no tops
More files for one well: '<well>__<label>.las'.""",
    "composite": """COMPOSITE LOGS - one file per well, named after the well.
  Example:  15_9-F-1 A.asc
  Formats:  LAS, column ASCII, DLIS
  Used:     GR, DT (UCS proxy). Merged with the CPI; the CPI wins where both
            have the same curve.""",
    "drilling": """DRILLING LOGS - one DLIS per well, named after the well
(or the well name stored in the DLIS is used).
  Example:  15_9-F-1 A.dlis
  Curves:   ROP, WOB, RPM, torque (optional: steer ratio, toolface)
  Depth- or time-indexed; units are read from the file and converted.""",
    "surveys": """DEVIATION SURVEYS - one file per well, named after the well.
  Example:  15_9-F-1 A.dev   (Petrel export; wellhead/datum read from header)
            15_9-F-1 A.xlsx  (columns MD, INC, AZI [, X, Y, Z/TVDSS])
  Or one file for all wells with a 'Well' column.
  wellheads.xlsx  (Well, X, Y, RKB) - needed with surfaces when the
                  surveys have no coordinates.""",
    "dips": """DIP DATA (Excel)
  Example:  dips.xlsx  - one file for all wells
  Columns:  Well, MD, Dip, Azimuth [, Type, Quality]
  Picks whose Type contains 'bed' or 'strat' are used as bedding
  (change with --dip-type). One file per well (no Well column) also works.""",
    "tops": """FORMATION TOPS (Excel)
  Example:  FM_tops.xlsx  - one file for all wells (Petrel well-tops export)
  Columns:  Well, Surface, MD
  Silt layers: surfaces named '<Layer> Top' and '<Layer> Base',
  e.g. 'Silt 2 Top' / 'Silt 2 Base' (pattern 'silt', change with --silt-pattern).""",
    "angles": """CALCULATED CROSSING ANGLES (Excel)
  Example:  crossing_angles.xlsx  - one file for all wells
  Columns:  Well, MD, Angle [, Surface]
  One value per silt pick, or a dense curve along the well. Degrees,
  signed or unsigned.""",
    "surfaces": """SURFACES - geomodel horizons, one file per surface.
  Names:    <Layer>_Top / <Layer>_Base, e.g. Silt2_Top.irap, Silt2_Base.irap
  Formats:  IRAP classic ASCII, ZMAP+, XYZ points (XYZ needs scipy)
  Depth:    TVDSS, positive down or negative elevation (both work).""",
    "config": """SETTINGS (optional)
  crossing_meta.csv     per-well: well, sensor_offset_m, bit_size_in,
                        dls_capacity, bha, default_tst, status (planned)
  layer_thickness.xlsx  [Well,] Name, TST - silt thickness when no surfaces""",
    "out_crossings": """RESULTS - written by crossing_analysis.py
  crossing_dashboard.html, events.csv, envelope.csv, plan_risk.csv, tracks/""",
}


def is_project(path) -> bool:
    """A folder is a project when it has the typed layout."""
    p = Path(path)
    return p.is_dir() and any((p / d).is_dir() for d in ("logs", "surveys", "tops", "drilling"))


def paths(project) -> dict:
    """{key: Path} for every folder of the layout (whether it exists or not)."""
    p = Path(project)
    return {k: p / v for k, v in LAYOUT.items()}


def create(project) -> Path:
    """Create the folder structure with a short README in each folder."""
    for key, d in paths(project).items():
        d.mkdir(parents=True, exist_ok=True)
        readme = d / "README.txt"
        if not readme.exists():
            readme.write_text(FOLDER_NOTES.get(key, "") + "\n", encoding="utf-8",
                              newline="\r\n")
    return Path(project)


def well_from_stem(stem: str) -> str:
    """'15_9-F-1 A_CPI' -> '15_9-F-1 A'; '15_9-F-1 A__v2' -> '15_9-F-1 A'."""
    s = stem.split("__", 1)[0]
    low = s.lower()
    for suf in ROLE_SUFFIXES:
        if low.endswith(suf):
            return s[: -len(suf)]
    return s


def norm_well(w) -> str:
    """Same normalisation as crossing_io.norm_well."""
    s = str(w).strip().upper()
    s = re.sub(r"^NO[\s_]+", "", s)
    return re.sub(r"[\s_\-/\.]", "", s)


def files(folder, exts=None):
    """Files in a type folder (recursive), skipping README and hidden files."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    out = []
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.name.startswith((".", "~$")) or p.stem.lower() == "readme":
            continue
        if exts and p.suffix.lower() not in exts:
            continue
        out.append(p)
    return out
