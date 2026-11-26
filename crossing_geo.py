#!/usr/bin/env python3
"""
crossing_geo.py
===============
Surfaces (horizons from the geomodel) and 3D well paths for crossing_analysis.py.

Surfaces
--------
Read from a folder (default <data>/surfaces, or --surfaces DIR):
  * IRAP classic ASCII  (Petrel: "IRAP classic grid (ASCII)"; .irap/.gri/.txt...)
  * ZMAP+ grid           (Petrel: "ZMAP+ grid (ASCII)")
  * XYZ points           (x y z per line; gridded on the fly, needs scipy)
Depths may be positive down (TVDSS) or negative elevations (Petrel 'Z'); a
surface whose values are mostly negative is flipped to positive depth.

The surface name is the file stem, e.g. 'Silt2_Top.irap' -> 'Silt2_Top', so it
pairs with formation tops called 'Silt 2 Top' (same layer key 'silt2').

Well paths
----------
From survey X/Y/Z (or TVDSS) columns when present, otherwise by minimum
curvature from MD/INC/AZI and the wellhead (wellheads.csv/xlsx or the header
of a Petrel .dev file).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

import crossing_io as cio

UNDEF_IRAP = 9999900.0
SURFACE_EXTS = (".irap", ".gri", ".irapclassic", ".txt", ".asc", ".dat",
                ".zmap", ".zmp", ".xyz", ".pts")


class Surface:
    """Regular grid (optionally rotated) with bilinear sampling."""

    def __init__(self, name, x0, y0, dx, dy, nx, ny, z, rot_deg=0.0, source=""):
        self.name, self.source = name, source
        self.x0, self.y0, self.dx, self.dy = x0, y0, dx, dy
        self.nx, self.ny, self.rot = nx, ny, rot_deg
        z = np.asarray(z, float).reshape(ny, nx)
        finite = z[np.isfinite(z)]
        self.flipped = bool(len(finite) and np.median(finite) < 0)
        self.z = -z if self.flipped else z
        self.key, self.role = cio.surface_role(name)

    # local grid coordinates
    def _ij(self, x, y):
        x = np.asarray(x, float) - self.x0
        y = np.asarray(y, float) - self.y0
        if self.rot:
            c, s = np.cos(np.radians(self.rot)), np.sin(np.radians(self.rot))
            x, y = c * x + s * y, -s * x + c * y
        return x / self.dx, y / self.dy

    def sample(self, x, y):
        fx, fy = self._ij(x, y)
        fx, fy = np.atleast_1d(fx), np.atleast_1d(fy)
        out = np.full(fx.shape, np.nan)
        ok = (fx >= 0) & (fy >= 0) & (fx <= self.nx - 1) & (fy <= self.ny - 1)
        if ok.any():
            i = np.clip(np.floor(fx[ok]).astype(int), 0, self.nx - 2)
            j = np.clip(np.floor(fy[ok]).astype(int), 0, self.ny - 2)
            tx, ty = fx[ok] - i, fy[ok] - j
            z = self.z
            out[ok] = ((1 - tx) * (1 - ty) * z[j, i] + tx * (1 - ty) * z[j, i + 1]
                       + (1 - tx) * ty * z[j + 1, i] + tx * ty * z[j + 1, i + 1])
        return out

    def dip(self, x, y, h=None):
        """(dip deg, dip azimuth deg from grid north) by central differences."""
        h = h or 2 * max(abs(self.dx), abs(self.dy))
        x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        dzdx = (self.sample(x + h, y) - self.sample(x - h, y)) / (2 * h)
        dzdy = (self.sample(x, y + h) - self.sample(x, y - h)) / (2 * h)
        dip = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
        azi = np.mod(np.degrees(np.arctan2(dzdx, dzdy)), 360)
        return dip, azi


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------

def _numbers(text):
    return np.array([float(t) for t in re.split(r"[\s,]+", text.strip()) if t])


def read_irap_classic(path, name=None):
    toks = Path(path).read_text(encoding="latin-1").split()
    v = [float(t) for t in toks]
    if int(v[0]) != -996:
        raise ValueError("not IRAP classic")
    ny, dx, dy = int(v[1]), v[2], v[3]
    x0, _xmax, y0, _ymax = v[4:8]
    nx, rot = int(v[8]), v[9]
    data = np.array(v[19:19 + nx * ny])
    if len(data) != nx * ny:
        raise ValueError(f"IRAP: expected {nx * ny} values, found {len(data)}")
    data[data >= UNDEF_IRAP - 1] = np.nan
    return Surface(name or Path(path).stem, x0, y0, dx, dy, nx, ny, data, rot,
                   source="IRAP classic")


def read_zmap(path, name=None):
    """ZMAP+ ASCII grid. Values are stored column by column from the top-left
    (north-west) corner, going south."""
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    lines = [l for l in lines if l.strip() and not l.lstrip().startswith("!")]
    at = [i for i, l in enumerate(lines) if l.lstrip().startswith("@")]
    if len(at) < 2:
        raise ValueError("not ZMAP+")
    hdr = ",".join(l.strip().lstrip("@") for l in lines[at[0]:at[1] + 1])
    f = [t.strip() for t in hdr.split(",")]
    # @name, GRID, nodes/line / width, null, null-text, decimals, start col /
    # nrows, ncols, xmin, xmax, ymin, ymax / 0, 0, 0 / @
    num = [float(t) if _isnum(t) else None for t in f]
    null = num[4] if len(num) > 4 else None
    if null is None:
        null = num[5] if len(num) > 5 and num[5] is not None else 1e30
    nrow, ncol = int(num[8]), int(num[9])
    xmin, xmax, ymin, ymax = num[10:14]
    data = _numbers(" ".join(lines[at[1] + 1:]))[: nrow * ncol]
    data[np.isclose(data, null, rtol=1e-6)] = np.nan
    grid = data.reshape(ncol, nrow).T[::-1, :]          # -> rows from ymin up
    dx = (xmax - xmin) / (ncol - 1)
    dy = (ymax - ymin) / (nrow - 1)
    return Surface(name or Path(path).stem, xmin, ymin, dx, dy, ncol, nrow,
                   grid, 0.0, source="ZMAP+")


def read_xyz(path, name=None, cell=None):
    """XYZ points -> regular grid (linear interpolation; needs scipy)."""
    raw = np.array([r for r in (re.split(r"[\s,;]+", l.strip())
                                for l in Path(path).read_text(encoding="latin-1").splitlines())
                    if len(r) >= 3 and all(_isnum(t) for t in r[:3])], dtype=object)
    pts = np.array([[float(r[0]), float(r[1]), float(r[2])] for r in raw])
    if len(pts) < 4:
        raise ValueError("not XYZ points")
    try:
        from scipy.interpolate import LinearNDInterpolator
    except ImportError as e:
        raise ImportError("XYZ surfaces need scipy (pip install scipy); "
                          "or export IRAP classic / ZMAP+ grids") from e
    x, y, z = pts.T
    if cell is None:
        ux = np.unique(np.round(x, 3))
        cell = float(np.median(np.diff(ux))) if len(ux) > 1 else 25.0
        cell = cell if cell > 0 else 25.0
    gx = np.arange(x.min(), x.max() + cell / 2, cell)
    gy = np.arange(y.min(), y.max() + cell / 2, cell)
    X, Y = np.meshgrid(gx, gy)
    Z = LinearNDInterpolator(np.c_[x, y], z)(X, Y)
    return Surface(name or Path(path).stem, gx[0], gy[0], cell, cell, len(gx), len(gy),
                   Z, 0.0, source="XYZ points")


def _isnum(t):
    try:
        float(t)
        return True
    except ValueError:
        return False


def read_surface(path, name=None):
    path = Path(path)
    head = path.read_text(encoding="latin-1", errors="replace")[:4000]
    first = head.split()[0] if head.split() else ""
    if first == "-996":
        return read_irap_classic(path, name)
    if "@" in head and ("GRID" in head.upper()):
        return read_zmap(path, name)
    return read_xyz(path, name)


def read_surfaces(folder, notes=None):
    """All readable surfaces in a folder -> {name: Surface}."""
    out = {}
    folder = Path(folder)
    if not folder.exists():
        return out
    for p in sorted(folder.iterdir()):
        if not p.is_file() or p.suffix.lower() not in SURFACE_EXTS:
            continue
        try:
            s = read_surface(p)
            out[s.name] = s
        except Exception as e:
            if notes is not None:
                notes.append(f"surface {p.name}: skipped ({e})")
    return out


# ---------------------------------------------------------------------------
# Well heads and 3D path
# ---------------------------------------------------------------------------

WELLHEAD_ALIASES = {
    "WELL": cio.WELL_ALIASES,
    "X": ["x", "easting", "wellheadx", "surfacex", "xcoord", "utmx", "e"],
    "Y": ["y", "northing", "wellheady", "surfacey", "ycoord", "utmy", "n"],
    "DATUM": ["rkbelev", "rkb", "kb", "kbelev", "datum", "datumelevation",
              "welldatum", "elevation", "rtelev", "dfelev", "rkbmsl", "kbmsl"],
}


def read_wellheads(path):
    df, info = cio.read_table_smart(path, WELLHEAD_ALIASES, required=("WELL", "X", "Y"))
    out = {}
    for _, r in df.iterrows():
        out[cio.norm_well(r["WELL"])] = {
            "x": float(r["X"]), "y": float(r["Y"]),
            "datum": float(r["DATUM"]) if "DATUM" in df and pd.notna(r.get("DATUM")) else np.nan}
    return out, info


def min_curvature(md, inc, azi):
    """Minimum-curvature: returns dN, dE, dTVD (m) from the first station."""
    md, inc, azi = (np.asarray(a, float) for a in (md, inc, azi))
    i1, i2 = np.radians(inc[:-1]), np.radians(inc[1:])
    a1, a2 = np.radians(azi[:-1]), np.radians(azi[1:])
    dmd = np.diff(md)
    cosb = np.cos(i2 - i1) - np.sin(i1) * np.sin(i2) * (1 - np.cos(a2 - a1))
    b = np.arccos(np.clip(cosb, -1, 1))
    rf = np.where(b > 1e-9, 2 / np.where(b > 1e-9, b, 1) * np.tan(b / 2), 1.0)
    dn = dmd / 2 * (np.sin(i1) * np.cos(a1) + np.sin(i2) * np.cos(a2)) * rf
    de = dmd / 2 * (np.sin(i1) * np.sin(a1) + np.sin(i2) * np.sin(a2)) * rf
    dv = dmd / 2 * (np.cos(i1) + np.cos(i2)) * rf
    z = np.zeros(1)
    return (np.concatenate([z, np.cumsum(dn)]), np.concatenate([z, np.cumsum(de)]),
            np.concatenate([z, np.cumsum(dv)]))


def well_path(sv: pd.DataFrame, head: dict | None, md_grid):
    """
    X, Y, TVDSS (positive down) on md_grid. Uses survey X/Y and Z/TVDSS
    columns when present; otherwise minimum curvature from the wellhead.
    Returns (x, y, tvdss, note) or None when no position can be derived.
    """
    md = sv["MD"].to_numpy(float)
    if {"X", "Y"} <= set(sv.columns) and sv["X"].notna().sum() > 2:
        x = np.interp(md_grid, md, sv["X"])
        y = np.interp(md_grid, md, sv["Y"])
        if "TVDSS" in sv and sv["TVDSS"].notna().sum() > 2:
            z = np.interp(md_grid, md, sv["TVDSS"].abs())
            return x, y, z, "survey X/Y/TVDSS"
        if "Z" in sv and sv["Z"].notna().sum() > 2:
            zz = sv["Z"].to_numpy(float)
            zz = -zz if np.nanmedian(zz[len(zz) // 2:]) < 0 else zz
            return x, y, np.interp(md_grid, md, zz), "survey X/Y/Z"
        if "TVD" in sv and head and np.isfinite(head.get("datum", np.nan)):
            return x, y, np.interp(md_grid, md, sv["TVD"] - head["datum"]), \
                "survey X/Y/TVD - datum"
    if head is None or not np.isfinite(head.get("x", np.nan)):
        return None
    dn, de, dv = min_curvature(md, sv["INC"], sv["AZI"])
    datum = head.get("datum", np.nan)
    datum = 0.0 if not np.isfinite(datum) else datum
    x = head["x"] + np.interp(md_grid, md, de)
    y = head["y"] + np.interp(md_grid, md, dn)
    z = np.interp(md_grid, md, dv) - datum
    return x, y, z, "min. curvature from wellhead"


# ---------------------------------------------------------------------------
# Intersections, thickness and dip along a path
# ---------------------------------------------------------------------------

def intersections(md, x, y, z, surfaces: dict, pattern=None):
    """Picks where the path crosses each surface -> DataFrame(SURFACE, MD, ...)."""
    rx = re.compile(pattern, re.I) if pattern else None
    rows = []
    for name, s in surfaces.items():
        if rx and not rx.search(name):
            continue
        zs = s.sample(x, y)
        d = z - zs
        ok = np.isfinite(d[:-1]) & np.isfinite(d[1:]) & (np.sign(d[:-1]) != np.sign(d[1:]))
        for k in np.where(ok)[0]:
            f = d[k] / (d[k] - d[k + 1])
            rows.append({"SURFACE": name, "MD": md[k] + f * (md[k + 1] - md[k]),
                         "X": x[k] + f * (x[k + 1] - x[k]),
                         "Y": y[k] + f * (y[k + 1] - y[k]),
                         "TVDSS": zs[k] + f * (zs[k + 1] - zs[k]),
                         "DIRECTION": "down" if d[k] < 0 else "up"})
    return pd.DataFrame(rows).sort_values("MD").reset_index(drop=True) if rows else \
        pd.DataFrame(columns=["SURFACE", "MD", "X", "Y", "TVDSS", "DIRECTION"])


def layer_pairs(surfaces: dict) -> dict:
    """{layer key: (top Surface, base Surface)} for surfaces named *Top/*Base."""
    tops = {s.key: s for s in surfaces.values() if s.role == "top"}
    bases = {s.key: s for s in surfaces.values() if s.role == "base"}
    return {k: (tops[k], bases[k]) for k in tops if k in bases}


def thickness_at(pair, x, y):
    """True stratigraphic thickness (m) of a layer at (x, y):
    vertical thickness x cos(dip)."""
    top, base = pair
    vt = float(base.sample(x, y)[0] - top.sample(x, y)[0])
    d1, _ = top.dip(x, y)
    d2, _ = base.dip(x, y)
    dip = np.nanmean([d1[0], d2[0]])
    if not np.isfinite(vt):
        return np.nan
    return abs(vt) * np.cos(np.radians(dip if np.isfinite(dip) else 0.0))


def dip_along(x, y, z, surfaces: dict, pattern=None):
    """Bedding dip/azimuth along the path from the surface nearest in depth at
    each point (silt surfaces when pattern is given, else all)."""
    rx = re.compile(pattern, re.I) if pattern else None
    use = [s for n, s in surfaces.items() if (rx is None or rx.search(n))] or \
        list(surfaces.values())
    if not use:
        return None, None
    zs = np.vstack([s.sample(x, y) for s in use])
    dist = np.abs(zs - z[None, :])
    dist[~np.isfinite(dist)] = np.inf
    nearest = np.argmin(dist, axis=0)
    dips = np.full(len(x), np.nan)
    azis = np.full(len(x), np.nan)
    for k, s in enumerate(use):
        m = nearest == k
        if m.any():
            d, a = s.dip(x[m], y[m])
            dips[m], azis[m] = d, a
    return dips, azis
