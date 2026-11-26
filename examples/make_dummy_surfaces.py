#!/usr/bin/env python3
"""
make_dummy_surfaces.py
======================
Write a SYNTHETIC "geomodel export" for developing and testing horizon input to
crossing_analysis.py:

  * depth surfaces in IRAP classic ASCII (Petrel: "IRAP classic grid (ASCII)"):
      TopRes, Silt1_Top, Silt1_Base, Silt2_Top, Silt2_Base,
      Silt3_Top, Silt3_Base, BaseRes
    Depth = TVDSS in metres, positive down. Undefined value 9999900.
  * wellheads.csv        well, X, Y, RKB elevation (m above MSL)
  * <WELL>_Survey.csv    MD, INC, AZI for two near-horizontal wells
  * horizon_intersections_truth.csv
                         where each well path crosses each surface (MD, X, Y,
                         TVDSS, local dip / dip azimuth, silt thickness there)
                         -- the answer a horizon reader should reproduce.
  * overview.png         map of Silt2_Top with well paths + cross-section

Structure (not any real field): a surface dipping ~2 deg toward ~100 deg with a
gentle dome; three silts inside the reservoir whose thickness varies smoothly
between 1.0 and 1.5 m. Coordinates are a made-up UTM-like block.

    python examples/make_dummy_surfaces.py        # -> examples/dummy_surfaces/
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).with_name("dummy_surfaces")
UNDEF = 9999900.0

# Grid: 4 km x 3 km at 25 m.
X0, Y0, DX, DY, NX, NY = 450000.0, 6500000.0, 25.0, 25.0, 161, 121


def grid_xy():
    x = X0 + np.arange(NX) * DX
    y = Y0 + np.arange(NY) * DY
    return np.meshgrid(x, y)          # shape (NY, NX), row = y


def smooth_noise(rng, amp, scale_cells):
    """Smooth random field by blurring white noise with a separable box filter."""
    z = rng.normal(0, 1, (NY, NX))
    k = np.ones(scale_cells) / scale_cells
    for _ in range(3):
        z = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 1, z)
        z = np.apply_along_axis(lambda c: np.convolve(c, k, mode="same"), 0, z)
    return amp * z / (z.std() or 1)


def build_surfaces(seed=7):
    rng = np.random.default_rng(seed)
    X, Y = grid_xy()
    xc, yc = X - X.mean(), Y - Y.mean()
    dip, dipazi = 2.0, 100.0                               # deg, toward ESE
    g = np.tan(np.radians(dip))
    ux, uy = np.sin(np.radians(dipazi)), np.cos(np.radians(dipazi))   # east, north
    top = (2850.0 + g * (xc * ux + yc * uy)
           - 12.0 * np.exp(-((xc + 600) ** 2 + (yc - 300) ** 2) / (2 * 900.0 ** 2))
           + smooth_noise(rng, 0.8, 15))
    surf = {"TopRes": top}
    # Silt positions below top reservoir (m), each with smooth thickness 1.0-1.5 m
    depth_below = [6.0, 13.0, 21.0]
    for i, d in enumerate(depth_below, 1):
        t = top + d + smooth_noise(rng, 0.4, 20)
        th = 1.25 + 0.25 * np.tanh(smooth_noise(rng, 1.0, 25))
        surf[f"Silt{i}_Top"] = t
        surf[f"Silt{i}_Base"] = t + th
    surf["BaseRes"] = top + 30.0 + smooth_noise(rng, 0.5, 20)
    return X, Y, surf


def write_irap(path, Z):
    """IRAP classic ASCII: x varies fastest, rows from YMIN upward."""
    xmax, ymax = X0 + (NX - 1) * DX, Y0 + (NY - 1) * DY
    vals = np.where(np.isfinite(Z), Z, UNDEF).ravel()
    with open(path, "w") as f:
        f.write(f"-996 {NY} {DX:.6f} {DY:.6f}\n")
        f.write(f"{X0:.6f} {xmax:.6f} {Y0:.6f} {ymax:.6f}\n")
        f.write(f"{NX} 0.000000 {X0:.6f} {Y0:.6f}\n")
        f.write("0 0 0 0 0 0 0\n")
        for i in range(0, len(vals), 6):
            f.write(" ".join(f"{v:.4f}" for v in vals[i:i + 6]) + "\n")


def bilinear(Z, x, y):
    fx, fy = (x - X0) / DX, (y - Y0) / DY
    i, j = np.clip(np.floor(fx).astype(int), 0, NX - 2), np.clip(np.floor(fy).astype(int), 0, NY - 2)
    tx, ty = fx - i, fy - j
    return ((1 - tx) * (1 - ty) * Z[j, i] + tx * (1 - ty) * Z[j, i + 1]
            + (1 - tx) * ty * Z[j + 1, i] + tx * ty * Z[j + 1, i + 1])


def local_dip(Z, x, y, h=50.0):
    """Dip (deg) and dip azimuth (deg) of surface Z at (x, y) from central differences."""
    dzdx = (bilinear(Z, x + h, y) - bilinear(Z, x - h, y)) / (2 * h)   # east
    dzdy = (bilinear(Z, x, y + h) - bilinear(Z, x, y - h)) / (2 * h)   # north
    dip = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    azi = np.mod(np.degrees(np.arctan2(dzdx, dzdy)), 360)              # depth increases toward
    return dip, azi


def min_curvature(md, inc, azi):
    """Minimum-curvature path: returns dN, dE, dTVD arrays from the first station."""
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


def design_well(kop, build, hold_inc, azi, md_td, step=10.0, drift=None):
    """Vertical to KOP, build at `build` deg/30 m to hold_inc, then hold.
    `drift` = list of (md, inc) breakpoints applied after landing (gentle steering)."""
    md = np.arange(0, md_td + step, step)
    inc = np.clip((md - kop) / 30.0 * build, 0, hold_inc)
    if drift:
        dm, di = zip(*drift)
        land = kop + hold_inc / build * 30.0
        after = md > land
        inc[after] = np.interp(md[after], dm, di)
    return pd.DataFrame({"MD": md, "INC": np.round(inc, 4), "AZI": float(azi)})


def _solve_kop(p, top, rkb, below_top):
    """KOP (m MD) so the well lands `below_top` m under TopRes."""
    lo, hi = 500.0, 3500.0
    for _ in range(40):
        kop = (lo + hi) / 2
        land = kop + p["inc"] / p["build"] * 30.0
        sv = design_well(kop, p["build"], p["inc"], p["azi"], land + 20)
        dn, de, dv = min_curvature(sv["MD"].to_numpy(), sv["INC"].to_numpy(),
                                   sv["AZI"].to_numpy())
        z_well = dv[-1] - rkb
        z_top = float(bilinear(top, p["x"] + de[-1], p["y"] + dn[-1]))
        if z_well < z_top + below_top:
            lo = kop
        else:
            hi = kop
    return round(kop, 1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X, Y, surf = build_surfaces()
    for name, Z in surf.items():
        write_irap(OUT / f"{name}.irap", Z)

    rkb = 25.0
    # Inclination schedules after landing are chosen to give low attack angles
    # (beds dip ~2 deg toward ~100 deg): A drills downdip, B drills updip.
    wells = {
        "DUMMY-A": dict(x=450600.0, y=6501400.0, inc=87.0, azi=95.0, td=4800,
                        drift=[(0, 87.0), (3500, 87.0), (3700, 88.6), (4800, 88.6)]),
        "DUMMY-B": dict(x=453700.0, y=6501800.0, inc=90.6, azi=280.0, td=4700,
                        drift=[(0, 90.6), (3500, 90.6), (3700, 92.6), (4700, 92.6)]),
    }
    for p in wells.values():
        p["build"] = 3.0
        p["kop"] = _solve_kop(p, surf["TopRes"], rkb, below_top=3.0)
    heads, truth = [], []
    paths = {}
    for w, p in wells.items():
        sv = design_well(p["kop"], p["build"], p["inc"], p["azi"], p["td"],
                         drift=p["drift"])
        sv.to_csv(OUT / f"{w}_Survey.csv", index=False)
        heads.append({"well": w, "x": p["x"], "y": p["y"], "rkb_elev": rkb})

        # dense path for intersections
        md = np.arange(0, p["td"] + 0.5, 0.5)
        inc = np.interp(md, sv["MD"], sv["INC"])
        azi = np.full_like(md, p["azi"])
        dn, de, dv = min_curvature(md, inc, azi)
        xw, yw, tvdss = p["x"] + de, p["y"] + dn, dv - rkb
        inside = ((xw >= X0) & (xw <= X0 + (NX - 1) * DX) &
                  (yw >= Y0) & (yw <= Y0 + (NY - 1) * DY))
        paths[w] = (xw, yw, tvdss, md)
        for name, Z in surf.items():
            zs = np.where(inside, bilinear(Z, xw, yw), np.nan)
            diff = tvdss - zs
            s = np.sign(diff)
            hits = np.where(np.isfinite(diff[:-1]) & np.isfinite(diff[1:]) &
                            (s[:-1] != s[1:]))[0]
            for k in hits:
                f = diff[k] / (diff[k] - diff[k + 1])
                mdh = md[k] + f * (md[k + 1] - md[k])
                xh, yh = xw[k] + f * (xw[k + 1] - xw[k]), yw[k] + f * (yw[k + 1] - yw[k])
                d, da = local_dip(Z, xh, yh)
                th = np.nan
                if name.startswith("Silt"):
                    n = name.split("_")[0]
                    th = float(bilinear(surf[f"{n}_Base"], xh, yh) -
                               bilinear(surf[f"{n}_Top"], xh, yh))
                truth.append({
                    "well": w, "horizon": name, "md": round(mdh, 2),
                    "x": round(xh, 1), "y": round(yh, 1),
                    "tvdss": round(float(bilinear(Z, xh, yh)), 2),
                    "direction": "down" if diff[k] < 0 else "up",
                    "dip": round(float(d), 3), "dipazi": round(float(da), 1),
                    "silt_thickness": round(th, 3) if np.isfinite(th) else "",
                })
    pd.DataFrame(heads).to_csv(OUT / "wellheads.csv", index=False)
    tr = pd.DataFrame(truth).sort_values(["well", "md"])
    tr.to_csv(OUT / "horizon_intersections_truth.csv", index=False)

    try:
        _plot(X, Y, surf, paths, tr)
    except Exception as e:                      # matplotlib optional
        print(f"(overview.png skipped: {e})")
    print(f"Dummy surfaces written to {OUT}")
    print(tr.groupby(["well", "horizon"]).size().rename("hits").to_string())


def _plot(X, Y, surf, paths, tr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.5),
                               gridspec_kw={"width_ratios": [1, 1.4]})
    cs = a.contourf(X, Y, surf["Silt2_Top"], 30, cmap="viridis_r")
    fig.colorbar(cs, ax=a, label="Silt2_Top TVDSS (m)")
    a.contour(X, Y, surf["Silt2_Base"] - surf["Silt2_Top"], [1.1, 1.25, 1.4],
              colors="w", linewidths=0.6)
    for w, (xw, yw, z, md) in paths.items():
        m = z > 2700
        a.plot(xw[m], yw[m], lw=2, label=w)
    a.set_aspect("equal"); a.legend(); a.set_title("Silt2_Top depth (white: thickness 1.1/1.25/1.4 m)")
    a.ticklabel_format(useOffset=False, style="plain"); a.tick_params(labelsize=7)

    w = "DUMMY-A"; xw, yw, z, md = paths[w]
    m = (md > 2900) & np.isfinite(z)
    ux = np.sin(np.radians(95)); uy = np.cos(np.radians(95))
    dist = (xw[m] - xw[m][0]) * ux + (yw[m] - yw[m][0]) * uy
    for name, Z in surf.items():
        zz = bilinear(Z, xw[m], yw[m])
        col = "#b5a033" if "Silt" in name else "k"
        b.plot(dist, zz, color=col, lw=0.8)
    for i in (1, 2, 3):
        b.fill_between(dist, bilinear(surf[f"Silt{i}_Top"], xw[m], yw[m]),
                       bilinear(surf[f"Silt{i}_Base"], xw[m], yw[m]), color="#b5a033", alpha=.6)
    b.plot(dist, z[m], color="#c0392b", lw=1.6, label=f"{w} path")
    b.invert_yaxis(); b.set_xlabel("distance along well azimuth (m)"); b.set_ylabel("TVDSS (m)")
    b.set_title(f"{w}: section along the well (vertical exaggeration)"); b.legend()
    fig.tight_layout(); fig.savefig(OUT / "overview.png", dpi=110)


if __name__ == "__main__":
    main()
