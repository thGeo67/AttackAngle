#!/usr/bin/env python3
"""
make_field_demo.py
==================
Write a complete SYNTHETIC well data set in the formats used in practice, on
top of the dummy geomodel from make_dummy_surfaces.py, so that every input of
crossing_analysis.py can be tested against a known answer:

  examples/field_demo/
    surfaces/                 Silt1-3 top/base, TopRes, BaseRes
                              (IRAP classic ASCII; Silt3 pair as ZMAP+)
    DUMMY-A_CPI.las           CPI, LAS 2.0 *wrapped* (VSH, PHIF, SW)
    DUMMY-A_COMP.asc          composite, Petrel-style column ASCII with
                              comment header and a units row (GR, RDEP, DT, RHOB)
    DUMMY-A_Drilling.dlis     depth-indexed, metric
    DUMMY-A_Survey.dev        Petrel deviation export (header, X/Y/Z, TN/GN)
    DUMMY-B_CPI.las / _COMP.asc
    DUMMY-B_Drilling.dlis     time-indexed, ft / klbf / kft.lbf / ft/h
    DUMMY-B_Survey.xlsx       MD/INC/AZI only (position from wellheads.xlsx)
    PLAN-C_Survey.dev         planned well, survey only
    wellheads.xlsx            Well, X, Y, RKB
    dips.xlsx                 image-log dip picks, all wells (bedding +
                              fracture types, noise)
    crossing_angles.xlsx      calculated attack angles at the silt picks
    FM_tops.xlsx              formation tops, Petrel-style export
    truth/truth_crossings.csv the answer: entry/exit MD, attack angle,
                              true strat. thickness per crossing

    python examples/make_field_demo.py
    python crossing_analysis.py --data examples/field_demo --inspect
    python crossing_analysis.py --data examples/field_demo --out examples/field_demo_out
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import make_dummy_surfaces as mds                    # noqa: E402
import crossing_analysis as ca                       # noqa: E402

OUT = HERE / "field_demo"
RKB = 25.0


def write_zmap(path, Z, name):
    """ZMAP+ grid: column by column from the north-west corner going south."""
    ny, nx = Z.shape
    xmax, ymax = mds.X0 + (nx - 1) * mds.DX, mds.Y0 + (ny - 1) * mds.DY
    vals = Z[::-1, :].T.ravel()                         # columns, top -> bottom
    with open(path, "w") as f:
        f.write(f"! ZMAP+ export (SYNTHETIC)\n@{name}, GRID, 5\n")
        f.write("15, 1.0E+30, , 4, 1\n")
        f.write(f"{ny}, {nx}, {mds.X0:.2f}, {xmax:.2f}, {mds.Y0:.2f}, {ymax:.2f}\n")
        f.write("0.0, 0.0, 0.0\n@\n")
        for i in range(0, len(vals), 5):
            f.write("".join(f"{v:15.4f}" for v in vals[i:i + 5]) + "\n")


def write_las_wrapped(path, md, curves, well):
    names = ["DEPTH"] + list(curves)
    units = {"VSH": "V/V", "PHIF": "V/V", "SW": "V/V"}
    with open(path, "w") as f:
        f.write("~Version Information Block\n VERS .   2.00:  CWLS LOG ASCII STANDARD\n"
                " WRAP .    YES:  Multiple lines per depth step\n")
        f.write(f"~Well Information Block\n STRT .M  {md[0]:.4f}:\n STOP .M  {md[-1]:.4f}:\n"
                f" STEP .M  {md[1] - md[0]:.4f}:\n NULL .  -999.25:\n WELL .  NO_{well}:  WELL\n")
        f.write("~Curve Information Block\n")
        for n in names:
            f.write(f" {n:<5}.{units.get(n, 'M' if n == 'DEPTH' else '')}   :\n")
        f.write("~Ascii Log Data\n")
        for i in range(len(md)):
            f.write(f"    {md[i]:.4f}\n")
            vals = [curves[c][i] for c in curves]
            vals = [-999.25 if not np.isfinite(v) else v for v in vals]
            f.write("  " + "  ".join(f"{v:12.5f}" for v in vals) + "\n")


def write_comp_ascii(path, md, curves, well):
    units = {"GR": "gAPI", "RDEP": "ohm.m", "DT": "us/ft", "RHOB": "g/cm3"}
    with open(path, "w") as f:
        f.write(f"# Petrel well log export (SYNTHETIC)\n# Well: {well}\n# Null: -999.25\n")
        f.write("DEPTH".ljust(12) + "".join(c.ljust(12) for c in curves) + "\n")
        f.write("m".ljust(12) + "".join(units[c].ljust(12) for c in curves) + "\n")
        for i in range(len(md)):
            f.write(f"{md[i]:<12.3f}" + "".join(f"{curves[c][i]:<12.3f}" for c in curves) + "\n")


def write_dev(path, well, head, md, inc, azi, x, y, z, tvd):
    with open(path, "w") as f:
        f.write(f"# WELL TRACE FROM PETREL (SYNTHETIC)\n# WELL NAME:              {well}\n"
                f"# WELL HEAD X-COORDINATE: {head[0]:.5f} (m)\n"
                f"# WELL HEAD Y-COORDINATE: {head[1]:.5f} (m)\n"
                f"# WELL DATUM (RKB, Rotary Kelly bushing, from MSL): {RKB:.5f} (m)\n"
                "# MD AND TVD ARE REFERENCED (=0) AT WELL DATUM AND INCREASE DOWNWARDS\n"
                "# ANGLES ARE GIVEN IN DEGREES\n# AZIMUTH REFERENCE TRUE NORTH\n"
                "#" + "=" * 100 + "\n")
        f.write("      MD              X              Y             Z           TVD"
                "         AZIM_TN        INCL        AZIM_GN\n")
        f.write("#" + "=" * 100 + "\n")
        for i in range(len(md)):
            f.write(f"{md[i]:12.2f} {x[i]:14.2f} {y[i]:14.2f} {z[i]:12.2f} {tvd[i]:12.2f}"
                    f" {azi[i]:12.4f} {inc[i]:12.4f} {azi[i]:12.4f}\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "surfaces").mkdir(exist_ok=True)
    rng = np.random.default_rng(11)
    X, Y, surf = mds.build_surfaces()
    for name, Z in surf.items():
        if name.startswith("Silt3"):
            write_zmap(OUT / "surfaces" / f"{name}.zmap", Z, name)
        else:
            mds.write_irap(OUT / "surfaces" / f"{name}.irap", Z)

    wells = {
        "DUMMY-A": dict(x=450600.0, y=6501400.0, inc=87.0, azi=95.0, td=4800,
                        drift=[(0, 87.0), (3500, 87.0), (3700, 88.6), (4800, 88.6)]),
        "DUMMY-B": dict(x=453700.0, y=6501800.0, inc=90.6, azi=280.0, td=4700,
                        drift=[(0, 90.6), (3500, 90.6), (3700, 92.6), (4700, 92.6)]),
        "PLAN-C":  dict(x=450800.0, y=6500500.0, inc=87.4, azi=100.0, td=4600,
                        drift=[(0, 87.4), (4600, 87.4)]),
    }
    tops_rows, ang_rows, dip_rows, truth, heads = [], [], [], [], []
    for w, p in wells.items():
        p["build"] = 3.0
        p["kop"] = mds._solve_kop(dict(p), surf["TopRes"], RKB, below_top=3.0)
        sv = mds.design_well(p["kop"], p["build"], p["inc"], p["azi"], p["td"],
                             drift=p["drift"])
        md = np.arange(0, p["td"] + 0.1, 0.1)
        inc = np.interp(md, sv["MD"], sv["INC"])
        azi = np.full_like(md, p["azi"])
        dn, de, dv = mds.min_curvature(md, inc, azi)
        xw, yw, tvdss = p["x"] + de, p["y"] + dn, dv - RKB
        heads.append({"Well": w, "X": p["x"], "Y": p["y"], "RKB elev": RKB})

        # ---- surveys
        st = sv["MD"].to_numpy()
        si = np.searchsorted(md, st).clip(0, len(md) - 1)
        if w == "DUMMY-B":
            sv.to_excel(OUT / f"{w}_Survey.xlsx", index=False)
        else:
            write_dev(OUT / f"{w}_Survey.dev", w, (p["x"], p["y"]), st, sv["INC"].to_numpy(),
                      sv["AZI"].to_numpy(), xw[si], yw[si], -tvdss[si], dv[si])
        if w.startswith("PLAN"):
            continue

        # ---- membership, intersections, truth
        inside = np.zeros(len(md), bool)
        hard = np.zeros(len(md))
        for i in (1, 2, 3):
            zt, zb = mds.bilinear(surf[f"Silt{i}_Top"], xw, yw), mds.bilinear(surf[f"Silt{i}_Base"], xw, yw)
            m = (tvdss >= zt) & (tvdss <= zb)
            inside |= m
            hard[m] = 0.6 + 0.15 * i
        zone = md > 2600
        picks = []
        for name, Z in surf.items():
            zs = mds.bilinear(Z, xw, yw)
            d = tvdss - zs
            for k in np.where(zone[:-1] & (np.sign(d[:-1]) != np.sign(d[1:])))[0]:
                f = d[k] / (d[k] - d[k + 1])
                mdh = md[k] + f * 0.1
                picks.append((mdh, name, k))
        picks.sort()
        for mdh, name, k in picks:
            pretty = name.replace("Silt", "Silt ").replace("_", " ") \
                if name.startswith("Silt") else {"TopRes": "Reservoir Top",
                                                 "BaseRes": "Reservoir Base"}[name]
            tops_rows.append({"Well": w, "Surface": pretty, "MD": round(mdh, 2),
                              "TWT": None, "Z": round(-tvdss[k], 2), "Interpreter": "synthetic"})
            if name.startswith("Silt"):
                dd, da = mds.local_dip(surf[name], xw[k], yw[k])
                a = float(ca.attack_angle(inc[k], azi[k], dd, da))
                ang_rows.append({"Well": w, "Surface": pretty, "MD": round(mdh, 2),
                                 "Attack angle (deg)": round(abs(a) + rng.normal(0, 0.05), 3)})
        # truth per silt crossing interval (pairs of consecutive picks of a layer)
        for i in (1, 2, 3):
            ps = [(m_, n_, k_) for m_, n_, k_ in picks if n_.startswith(f"Silt{i}_")]
            for (m1, n1, k1), (m2, n2, k2) in zip(ps[0::2], ps[1::2]):
                kk = (k1 + k2) // 2
                vt = (mds.bilinear(surf[f"Silt{i}_Base"], xw[kk], yw[kk]) -
                      mds.bilinear(surf[f"Silt{i}_Top"], xw[kk], yw[kk]))
                dd, da = mds.local_dip(surf[f"Silt{i}_Top"], xw[k1], yw[k1])
                truth.append({"well": w, "layer": f"Silt {i}", "md_top": round(m1, 2),
                              "md_base": round(m2, 2),
                              "kind": "crossing" if n1 != n2 else "bounce",
                              "alpha_in": round(float(ca.attack_angle(inc[k1], azi[k1], dd, da)), 3),
                              "tst": round(float(vt * np.cos(np.radians(dd))), 3)})

        # ---- logs: CPI wrapped LAS, composite ASCII (0.1524 m)
        lm = np.arange(2600.0, p["td"], 0.1524)
        li = np.searchsorted(md, lm).clip(0, len(md) - 1)
        vsh = np.where(inside[li], 0.62, 0.12) + rng.normal(0, 0.03, len(lm))
        write_las_wrapped(OUT / f"{w}_CPI.las", lm,
                          {"VSH": vsh.clip(0, 1), "PHIF": (0.28 - 0.3 * vsh).clip(0.01),
                           "SW": (0.25 + 0.6 * vsh).clip(0, 1)}, w)
        write_comp_ascii(OUT / f"{w}_COMP.asc", lm,
                         {"GR": 30 + 100 * vsh, "RDEP": 20 - 15 * vsh,
                          "DT": np.where(inside[li], 80 - 15 * hard[li], 86) + rng.normal(0, 1, len(lm)),
                          "RHOB": 2.25 + 0.3 * vsh}, w)

        # ---- drilling (DLIS)
        dm_ = np.arange(2600.0, p["td"], 0.5)
        di = np.searchsorted(md, dm_).clip(0, len(md) - 1)
        rop = np.where(inside[di], 28 - 12 * hard[di], 28) * rng.lognormal(0, 0.06, len(dm_))
        ddf = pd.DataFrame({"MD": dm_, "ROP": rop, "WOB": 70 + rng.normal(0, 3, len(dm_)),
                            "RPM": 140 + rng.normal(0, 2, len(dm_)),
                            "TORQUE": np.where(inside[di], 11 + 4 * hard[di], 10.5)
                            + rng.normal(0, 0.3, len(dm_))})
        try:
            import make_synthetic_crossings as msc
            msc.write_drilling_dlis(OUT / f"{w}_Drilling.dlis", w, ddf,
                                    time_indexed=(w == "DUMMY-B"), imperial=(w == "DUMMY-B"))
        except ImportError:
            ddf.to_csv(OUT / f"{w}_Drilling.csv", index=False)

        # ---- dip picks: bedding from the nearest silt surface + fractures
        for mdp in np.arange(2700.0, p["td"], 6.0) + rng.uniform(-2, 2):
            k = int(np.searchsorted(md, mdp).clip(0, len(md) - 1))
            near = min((abs(tvdss[k] - mds.bilinear(surf[n], xw[k], yw[k])), n) for n in surf)[1]
            dd, da = mds.local_dip(surf[near], xw[k], yw[k])
            dip_rows.append({"Well": w, "MD": round(mdp, 2),
                             "Dip": round(float(dd) + rng.normal(0, 0.3), 2),
                             "Azimuth": round(float(da) + rng.normal(0, 8), 1),
                             "Dip type": "Bedding", "Quality": "Good"})
            if rng.random() < 0.15:
                dip_rows.append({"Well": w, "MD": round(mdp + 1.0, 2),
                                 "Dip": round(rng.uniform(55, 85), 1),
                                 "Azimuth": round(rng.uniform(0, 360), 1),
                                 "Dip type": "Fracture (conductive)", "Quality": "Fair"})

    pd.DataFrame(heads).to_excel(OUT / "wellheads.xlsx", index=False)
    with pd.ExcelWriter(OUT / "FM_tops.xlsx") as xw_:
        pd.DataFrame([["Well tops (SYNTHETIC)"], [""]]).to_excel(xw_, sheet_name="Tops",
                                                                 index=False, header=False)
        pd.DataFrame(tops_rows).to_excel(xw_, sheet_name="Tops", index=False, startrow=2)
    pd.DataFrame(ang_rows).to_excel(OUT / "crossing_angles.xlsx", index=False)
    pd.DataFrame(dip_rows).sort_values(["Well", "MD"]).to_excel(OUT / "dips.xlsx", index=False)
    (OUT / "truth").mkdir(exist_ok=True)
    pd.DataFrame(truth).to_csv(OUT / "truth" / "truth_crossings.csv", index=False)
    print(f"Synthetic field data set written to {OUT}")
    print(pd.DataFrame(truth).to_string(index=False))


if __name__ == "__main__":
    main()
