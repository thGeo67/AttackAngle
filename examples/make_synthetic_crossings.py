#!/usr/bin/env python3
"""
make_synthetic_crossings.py
===========================
Write a small SYNTHETIC data set for trying out crossing_analysis.py:
eight "drilled" near-horizontal wells crossing silty layers at a range of
attack angles, plus one planned well with layer picks.

The physics is deliberately simple and NOT a model of any real field: inside a
silty layer the steering response falls off at low attack angle and the bit is
deflected toward bedding, so low-angle crossings tend to take longer or bounce.
A mild extra penalty is applied to down-section crossings while drilling
downdip, so the class comparison has something to find. Use it to check the
workflow end to end, then replace it with real wells.

    python examples/make_synthetic_crossings.py            # -> examples/crossing_demo/
    python crossing_analysis.py --data examples/crossing_demo --out examples/crossing_demo_out

It also writes examples/crossing_demo_dlis/ in the formats used in practice:
LAS logs, drilling parameters in DLIS (one well time-indexed in ft / klbf /
kft.lbf / ft/h, the others depth-indexed metric), one combined formation-tops
Excel file (Petrel-style, title rows above the header), one combined Excel file
of calculated crossing angles (unsigned, at each pick) and a layer-thickness
table. No survey or dip files, so every angle comes from the Excel file:

    python crossing_analysis.py --data examples/crossing_demo_dlis --out examples/crossing_demo_dlis_out
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).with_name("crossing_demo")
OUT2 = Path(__file__).with_name("crossing_demo_dlis")
DMD = 0.25


def app_dip(dip, dipazi, azi):
    return np.degrees(np.arctan(np.tan(np.radians(dip)) * np.cos(np.radians(azi - dipazi))))


def write_las(path, md, curves: dict):
    names = ["DEPT"] + list(curves)
    with open(path, "w") as f:
        f.write("~Version\n VERS. 2.0 :\n WRAP. NO :\n")
        f.write("~Well\n NULL. -999.25 :\n WELL. %s :\n" % path.stem)
        f.write("~Curve\n" + "".join(f" {n}.  : synthetic\n" for n in names))
        f.write("~ASCII\n")
        arr = np.column_stack([md] + [curves[c] for c in curves])
        np.savetxt(f, arr, fmt="%.4f")


def simulate(name, rng, azi, dip, dipazi, layers, targets, alpha_max, md0, md_len,
             cap=6.0):
    """Geosteer toward stratigraphic targets; return per-sample DataFrame."""
    n = int(md_len / DMD)
    md = md0 + np.arange(n) * DMD
    dip_md = dip + 0.25 * np.sin(md / 350.0)
    app = app_dip(dip_md, dipazi, azi)
    alpha, s = np.zeros(n), np.zeros(n)
    inlayer = np.zeros(n, bool)
    cmd = np.zeros(n)
    a = 0.0
    glance, entry_sign = False, 1.0
    cap_step = cap * DMD / 30.0
    for i in range(n):
        s_i = s[i - 1] + DMD * np.sin(np.radians(alpha[i - 1])) if i else 0.0
        s[i] = s_i
        tgt = [t for m, t in targets if md[i] >= m][-1]
        a_des = np.clip(0.8 * (tgt - s_i), -alpha_max, alpha_max)
        c = np.clip(a_des - a, -cap_step, cap_step)
        lay = next((L for L in layers if L[0] <= s_i <= L[0] + L[1]), None)
        if lay is not None:
            inlayer[i] = True
            hard = lay[2]
            eff = 0.10 + 0.90 * (1 - np.exp(-abs(a) / 2.5))
            downdip = app[i] > 0.2
            if downdip and a > 0:
                eff *= 0.6
            entering = i > 0 and not inlayer[i - 1]
            if entering:
                glance = abs(a) < 0.9 and rng.random() < hard
                entry_sign = np.sign(a)
            if glance:
                # glancing entry: deflected back out the way it came (bounce)
                a = a - entry_sign * 0.008
            else:
                # deflection toward bedding, strongest at low angle; the bit
                # creeps along the layer but does not reverse on its own
                defl = 0.03 * hard * np.exp(-abs(a) / 1.2)
                a_new = a + c * eff - np.sign(a) * defl
                floor = 0.12 * np.sign(a) if a != 0 else 0.0
                a = a_new if abs(a_new) > 0.12 or np.sign(a_new) != np.sign(a) \
                    else floor
                if np.sign(a_new) != np.sign(a) and abs(a) < 0.12:
                    a = floor
        else:
            a = a + c
        a += rng.normal(0, 0.004)
        alpha[i] = a
        cmd[i] = c / DMD * 30.0
    inc = 90 - alpha - app       # INC > 90 points up
    vsh = np.where(inlayer, 0.62, 0.12) + rng.normal(0, 0.04, n)
    vsh = np.convolve(vsh, np.ones(3) / 3, mode="same").clip(0, 1)
    gr = 30 + 100 * vsh + rng.normal(0, 3, n)
    hardness = np.array([next((L[2] for L in layers if L[0] <= si <= L[0] + L[1]), 0)
                         for si in s])
    dt = np.where(inlayer, 80 - 12 * hardness, 85) + rng.normal(0, 1.5, n)
    rop = np.where(inlayer, 26 - 9 * hardness, 28) * rng.lognormal(0, 0.08, n)
    wob = 70 + rng.normal(0, 4, n)
    rpm = 140 + rng.normal(0, 3, n)
    torque = np.where(inlayer, 11 + 3 * hardness, 10.5) + rng.normal(0, 0.4, n)
    steer = np.clip(np.abs(cmd) / cap * 100, 0, 100)
    tf = np.where(cmd >= 0, 180.0, 0.0)   # going down = drop = low side
    return pd.DataFrame({"MD": md, "STRAT": s, "INC": inc, "AZI": azi + rng.normal(0, 0.05, n),
                         "DIP": dip_md, "DIPAZI": dipazi, "ALPHA_TRUE": alpha,
                         "VSH": vsh, "GR": gr, "DT": dt, "ROP": rop, "WOB": wob,
                         "RPM": rpm, "TORQUE": torque, "STEER": steer, "TF": tf})


def picks_from_strat(md, strat, alpha, layers):
    """Formation-top picks where the well crosses each layer's top or base."""
    rows = []
    for j, (z, th, _h) in enumerate(layers, 1):
        state = np.where(strat < z, 0, np.where(strat <= z + th, 1, 2))
        for i in np.where(np.diff(state) != 0)[0]:
            a, b = state[i], state[i + 1]
            for bound in sorted({min(a, b), max(a, b) - 1}) if abs(b - a) == 2 else [min(a, b)]:
                surf = f"Silt {j} Top" if bound == 0 else f"Silt {j} Base"
                rows.append((float(md[i + 1]), surf, float(alpha[i + 1])))
    return rows


def write_drilling_dlis(path, name, df, time_indexed=False, imperial=False):
    import logging
    logging.getLogger("dliswriter").setLevel(logging.ERROR)
    from dliswriter import DLISFile
    md = df["MD"].to_numpy(float)
    rop = df["ROP"].to_numpy(float)
    cols = {"WOB": df["WOB"].to_numpy(float), "TQA": df["TORQUE"].to_numpy(float),
            "SRPM": df["RPM"].to_numpy(float), "ROP": rop}
    f = DLISFile()
    lf = f.add_logical_file()
    lf.add_origin("ORIGIN", well_name=name, field_name="SYNTHETIC")
    if time_indexed:
        # 10 s samples while drilling ahead, plus a back-ream every ~150 m
        t, bd, rows = 0.0, md[0], []
        i = 0
        while i < len(md) - 1:
            dt = 10.0
            adv = max(rop[i], 1.0) / 3600.0 * dt
            bd_new = bd + adv
            while i < len(md) - 1 and md[i + 1] <= bd_new:
                i += 1
            rows.append((t, bd_new, bd_new, {k: v[i] for k, v in cols.items()}))
            bd, t = bd_new, t + dt
            if int(bd // 150) != int((bd - adv) // 150):
                for back in np.linspace(0, 20, 12).tolist() + np.linspace(20, 0, 12).tolist():
                    t += 30.0
                    rows.append((t, bd - back, bd, {"WOB": 0.0, "TQA": 3.0,
                                                    "SRPM": 80.0, "ROP": 0.0}))
        tt = np.array([r[0] for r in rows])
        bdep = np.array([r[1] for r in rows])
        hole = np.array([r[2] for r in rows])
        data = {k: np.array([r[3][k] for r in rows]) for k in cols}
    else:
        tt = None
        bdep, hole, data = md, md, cols
    if imperial:
        conv = {"WOB": (1 / 4.44822, "klbf"), "TQA": (1 / 1.35582, "kft.lbf"),
                "SRPM": (1.0, "rpm"), "ROP": (1 / 0.3048, "ft/h")}
        dunit, dfac = "ft", 1 / 0.3048
    else:
        conv = {"WOB": (1.0, "kN"), "TQA": (1.0, "kN.m"), "SRPM": (1.0, "rpm"),
                "ROP": (1.0, "m/h")}
        dunit, dfac = "m", 1.0
    chans = []
    if time_indexed:
        chans.append(lf.add_channel("TIME", data=tt, units="s"))
        chans.append(lf.add_channel("BDEP", data=bdep * dfac, units=dunit))
        chans.append(lf.add_channel("DMEA", data=hole * dfac, units=dunit))
    else:
        chans.append(lf.add_channel("DEPT", data=bdep * dfac, units=dunit))
    for k, v in data.items():
        fac, u = conv[k]
        chans.append(lf.add_channel(k, data=np.asarray(v, float) * fac, units=u))
    lf.add_frame("DRILLING", channels=chans,
                 index_type="NON-STANDARD" if time_indexed else "BOREHOLE-DEPTH")
    f.write(str(path), output_chunk_size=2 ** 20)   # default 4 GB buffer


def dlis_variant(name, df, layers, rng, k, tops_rows, angle_rows, thick_rows):
    """Write LAS + drilling DLIS for one well and collect its tops/angles."""
    import shutil
    shutil.copy(OUT / f"{name}.las", OUT2 / f"{name}.las")
    try:
        import dliswriter  # noqa: F401
    except ImportError:
        if k == 0:
            print("dliswriter not installed (pip install dliswriter): writing "
                  "drilling data for crossing_demo_dlis as CSV instead")
        df.iloc[::2][["MD", "ROP", "WOB", "RPM", "TORQUE"]].round(3).to_csv(
            OUT2 / f"{name}_Drilling.csv", index=False)
    else:
        write_drilling_dlis(OUT2 / f"{name}_Drilling.dlis", name, df.iloc[::2],
                            time_indexed=(k == 0), imperial=(k == 0))
    picks = picks_from_strat(df["MD"].to_numpy(), df["STRAT"].to_numpy(),
                             df["ALPHA_TRUE"].to_numpy(), layers)
    for mdp, surf, a in picks:
        tops_rows.append({"Well": name.replace("SYN-", "SYN "), "Surface": surf,
                          "MD": round(mdp, 2), "Z": None, "Interpreter": "synthetic"})
        angle_rows.append({"Well name": name, "Surface": surf, "MD (m)": round(mdp, 2),
                           "Attack angle (deg)": round(abs(a) + rng.normal(0, 0.08), 3)})
    for j, (z, th, _h) in enumerate(layers, 1):
        thick_rows.append({"Well": name, "Layer": f"Silt {j}", "TST (m)": th})


def _write_dlis_variant_tables(tops_rows, angle_rows, thick_rows, meta):
    with pd.ExcelWriter(OUT2 / "FM_tops.xlsx") as xw:
        title = pd.DataFrame([["Well tops export (SYNTHETIC)"], ["Exported from demo"], [""]])
        title.to_excel(xw, sheet_name="Well tops", index=False, header=False)
        pd.DataFrame(tops_rows).to_excel(xw, sheet_name="Well tops", index=False,
                                         startrow=3)
    with pd.ExcelWriter(OUT2 / "crossing_angles.xlsx") as xw:
        pd.DataFrame([{"Info": "Calculated attack angles at silt picks (SYNTHETIC)"}]) \
            .to_excel(xw, sheet_name="Notes", index=False)
        pd.DataFrame(angle_rows).to_excel(xw, sheet_name="Angles", index=False)
    pd.DataFrame(thick_rows).to_excel(OUT2 / "layer_thickness.xlsx", index=False)
    pd.DataFrame(meta).to_csv(OUT2 / "crossing_meta.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    meta = []
    OUT2.mkdir(parents=True, exist_ok=True)
    tops_rows, angle_rows, thick_rows = [], [], []
    # (azi, dip, dipazi, alpha_max) — mixture of updip / downdip / strike wells
    setups = [(0, 2.0, 0, 1.0), (180, 2.0, 0, 1.5), (90, 3.0, 90, 2.5),
              (270, 3.0, 90, 4.0), (45, 1.5, 225, 0.8), (225, 1.5, 225, 6.0),
              (10, 2.5, 100, 2.0), (300, 2.0, 120, 3.0)]
    for k, (azi, dip, dipazi, amax) in enumerate(setups):
        name = f"SYN-{k + 1}"
        # silty layers (strat top m, thickness m, hardness 0..1)
        layers = sorted([(float(z), float(rng.choice([0.3, 0.6, 1.0, 1.5, 2.5, 4.0])),
                          float(rng.uniform(0.4, 1.0)))
                         for z in np.cumsum(rng.uniform(4, 7, 5))], key=lambda x: x[0])
        # targets that force crossings down then back up through the stack
        tops = [L[0] for L in layers]
        th_of = {L[0]: L[1] for L in layers}
        targets = [(0, 1.5)]
        md = 2500.0
        for t in tops[1:4]:
            md += rng.uniform(250, 400)
            targets.append((md, t + th_of[t] + 1.0))   # just below the layer
        md += 350
        targets.append((md, tops[1] - 1.0))
        df = simulate(name, rng, azi, dip, dipazi, layers, targets, amax,
                      2500.0, 2600.0)
        # logs
        write_las(OUT / f"{name}.las", df["MD"].to_numpy(),
                  {"GR": df["GR"].to_numpy(), "VSH": df["VSH"].to_numpy(),
                   "DT": df["DT"].to_numpy()})
        # survey every ~10 m
        sv = df.iloc[:: int(10 / DMD)][["MD", "INC", "AZI"]]
        sv.round(3).to_csv(OUT / f"{name}_Survey.csv", index=False)
        dp = df.iloc[:: int(25 / DMD)][["MD", "DIP", "DIPAZI"]].copy()
        dp["DIP"] += rng.normal(0, 0.05, len(dp))
        dp.round(3).to_csv(OUT / f"{name}_Dip.csv", index=False)
        dr = df.iloc[:: 2][["MD", "ROP", "WOB", "RPM", "TORQUE", "STEER", "TF"]]
        dr.round(3).to_csv(OUT / f"{name}_Drilling.csv", index=False)
        meta.append({"well": name, "sensor_offset_m": 12.0, "bit_size_in": 8.5,
                     "dls_capacity": 6.0,
                     "bha": "RSS push" if k % 2 == 0 else "RSS point"})
        dlis_variant(name, df, layers, rng, k, tops_rows, angle_rows, thick_rows)

    _write_dlis_variant_tables(tops_rows, angle_rows, thick_rows, meta)

    # Planned well: straight sections at chosen attack angles through 3 layers.
    azi, dip, dipazi = 0.0, 2.0, 0.0
    md = np.arange(2500.0, 4000.0, 1.0)
    app = app_dip(dip, dipazi, azi)
    alpha = np.where(md < 3200, 0.9, 3.5)
    inc = 90 - alpha - app
    s = np.concatenate([[0], np.cumsum(np.sin(np.radians(alpha[:-1])) * 1.0)])
    plan_layers = [(4.0, 1.0, "Silt A"), (12.0, 0.5, "Silt B"), (28.0, 2.0, "Silt C")]
    rows = []
    for top, th, nm in plan_layers:
        if s.max() < top + th:
            continue
        mt = float(np.interp(top, s, md))
        mb = float(np.interp(top + th, s, md))
        rows.append({"Name": nm, "Top": round(mt, 2), "Base": round(mb, 2), "TST": th})
    pd.DataFrame({"MD": md, "INC": inc.round(3), "AZI": azi}).iloc[::10].to_csv(
        OUT / "PLAN-1_Survey.csv", index=False)
    pd.DataFrame({"MD": [2500, 4000], "DIP": dip, "DIPAZI": dipazi}).to_csv(
        OUT / "PLAN-1_Dip.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "PLAN-1_Layers.csv", index=False)
    meta.append({"well": "PLAN-1", "sensor_offset_m": 12.0, "bit_size_in": 8.5,
                 "dls_capacity": 6.0, "bha": "RSS push"})
    pd.DataFrame(meta).to_csv(OUT / "crossing_meta.csv", index=False)
    print(f"Synthetic crossing data written to {OUT} and {OUT2}")


if __name__ == "__main__":
    main()
