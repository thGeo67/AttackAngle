# Attack angle viewer

Analyses geosteering problems when near-horizontal wells cross thin silty
layers at low **attack angles**, and checks planned wells against that history.
Every silt crossing in every well becomes one event. Each event records:

- **Attack angle**, **thickness** and **crossing class**: down- or up-section,
  and drilling updip, downdip or along strike.
- **How it went**: MD in the layer, MD expected from geometry, lost MD, and
  whether the well bounced.
- **Steering response** in the layer.
- **Rock contrast** from the drilling data.

The results are summarised in an operating envelope, a threshold search and an
offline interactive dashboard.

Split out of the CPI well viewer; it runs on its own.

## Folder

```
Attack angle viewer/
├── crossing_analysis.py    # main script
├── crossing_io.py          # readers: drilling DLIS, surveys, dips, Excel tops/angles
├── crossing_geo.py         # surfaces (IRAP/ZMAP+/XYZ), well paths, intersections
├── crossing_template.html  # dashboard template
├── well_io.py              # log readers (LAS wrapped/unwrapped, column ASCII, DLIS)
├── project_layout.py       # the per-field data layout
├── projects/<field>/       # your data, one folder per type (see below)
├── examples/               # synthetic demo data + generators
├── requirements.txt
└── README.md
```

## Quick start

```bash
pip install -r requirements.txt

# Try it on the synthetic demo data
python crossing_analysis.py --data examples/crossing_demo --inspect
python crossing_analysis.py --data examples/crossing_demo
#   -> output/crossing_demo/crossing_dashboard.html

# Your own field
python crossing_analysis.py --init projects/<field>       # empty typed folders
#   ... put the files in the folders ...
python crossing_analysis.py --project projects/<field> --inspect
python crossing_analysis.py --project projects/<field>
#   -> projects/<field>/output/crossing_dashboard.html
```

With only one field under `projects/`, `--project` can be left out.

## Data layout

```
projects/<field>/
├── raw/                vendor deliveries, exactly as received (not read)
├── logs/cpi/           CPI logs              one file per well, named after the well
├── logs/composite/     composite logs        (LAS wrapped or not, column ASCII, DLIS)
├── drilling/           drilling DLIS         ROP, WOB, RPM, torque
├── surveys/            deviation surveys     Petrel .dev, Excel, CSV + wellheads.xlsx
├── dips/               dip data (Excel)      MD, Dip, Azimuth [, Type, Quality]
├── tops/               formation tops (Excel)  Well, Surface, MD
├── angles/             crossing angles (Excel) Well, MD, Angle [, Surface]
├── surfaces/           geomodel horizons     <Layer>_Top / <Layer>_Base (IRAP, ZMAP+, XYZ)
├── config/             crossing_meta.csv, layer_thickness.xlsx (optional)
└── output/             results
```

**Naming.**
- **Inside a type folder**, a file is named after its well, e.g. `logs/cpi/15_9-F-1 A.las` or `surveys/15_9-F-1 A.dev`.
- **Files covering several wells** (tops, angles, dips, surveys) need a `Well` column.
- **Matching across folders** ignores spaces, `_`, `-`, `/` and a leading `NO`, so `15/9-F-1 A` and `NO_15/9-F-1_A` are the same well.
- **Several CPI or composite files for one well:** name them `<well>__<label>.las`.

A flat folder with role-suffixed names (`<WELL>_Survey.csv`,
`<WELL>_Drilling.dlis`, `FM_tops.xlsx`, …) also works with `--data`; the
examples use that layout.

## Examples

| Folder | What it is |
|--------|------------|
| `examples/crossing_demo/` | 8 synthetic wells + 1 planned well: LAS, survey/dip/drilling CSV |
| `examples/dummy_surfaces/` | Synthetic geomodel horizons (IRAP) + 2 wells, with the true intersections |
| `make_synthetic_crossings.py` | Regenerates `crossing_demo/`, plus a DLIS/Excel version `crossing_demo_dlis/` |
| `make_dummy_surfaces.py` | Regenerates `dummy_surfaces/` |
| `make_field_demo.py` | All eight input formats on the dummy geomodel, with the true answer (`field_demo/truth/`) |

## How it works


A post-mortem and planning tool for geosteering problems when a near-horizontal
well crosses silty (or otherwise contrasting) layers at a low **attack angle**.
Every layer crossing in every well becomes one **event**. For each event it
measures:

- **geometry**: entry/exit attack angle, apparent dip, layer true stratigraphic
  thickness (TST), crossing class (*down-/up-section* × *downdip/updip/strike*)
- **outcome**: MD in layer, the MD geometry alone requires
  (`TST / sin|α|`), **lost MD**, and whether the well **bounced** (turned inside
  the layer and left the way it came)
- **steering response**: how fast the attack angle changes in the layer compared
  with the host rock before entry. If the drilling data include STEER + TF, it
  also gives achieved vs. commanded build
- **rock contrast**: MSE and ROP (from drilling data), plus a sonic UCS proxy
  (Horsrud, from DT)
- **detection**: layers shorter (along hole) than the bit-to-sensor offset are
  flagged as *blind*

These events are then summarised in several ways:

- an **operating envelope** (trouble rate by |α| × thickness)
- a **threshold search**: the entry |α| that best separates troublesome crossings
  from uneventful ones, overall and per class
- scores for **planned wells'** crossings against that history

```bash
python crossing_analysis.py --project projects/<field>
#   -> projects/<field>/output/events.csv, envelope.csv, plan_risk.csv, tracks/
#   -> projects/<field>/output/crossing_dashboard.html   (offline, interactive)

# Try it on synthetic data first: a full data set in all eight input formats,
# with the true answer in examples/field_demo/truth/
python examples/make_field_demo.py
python crossing_analysis.py --data examples/field_demo --inspect
python crossing_analysis.py --data examples/field_demo --out examples/field_demo_out

# (larger synthetic sets for the statistics)
python examples/make_synthetic_crossings.py
python crossing_analysis.py --data examples/crossing_demo_dlis --inspect
python crossing_analysis.py --data examples/crossing_demo_dlis --out examples/crossing_demo_dlis_out
```

**Inputs.** All eight input types are optional; the more you give, the more
gets measured. Put them in the data folder, or use the flags shown. Columns and
DLIS channels are matched by name, case-insensitively, with units in brackets
ignored. Excel and ASCII files may have title or comment rows above the header,
and Excel files may have several sheets; the header row is found automatically.

| Input | File(s) | Notes |
|-------|---------|-------|
| **CPI logs** (ASCII) | `<WELL>_CPI.las` / `.asc` / `.txt`, or anything under `--logs-dir` | LAS 2.0, **wrapped or unwrapped**, or column ASCII. VSH (or GR) marks silts, PHIF/SW are kept, and depth in ft is converted |
| **Composite logs** (ASCII) | `<WELL>_COMP.asc` / `.las`, or under `--logs-dir` | Merged with the CPI on one depth grid; for each curve the CPI wins. DT gives the UCS proxy |
| **Drilling logs** (DLIS) | `<WELL>_Drilling.dlis`, or `--drilling-dir` | ROP, WOB, RPM, torque (+ steer, toolface). Depth- or time-indexed; units are converted |
| **Dip data** (Excel) | `dips.xlsx` (Well column) or `<WELL>_Dip.xlsx` | `MD, Dip, Azimuth` (or strike), optional `Type`, `Quality`. Picks whose type matches `--dip-type` (default `bed\|strat`) are smoothed over `--dip-window` m (default 20) |
| **Surfaces** | `surfaces/` folder (or `--surfaces`) | IRAP classic ASCII, ZMAP+ or XYZ points. Name them `<Layer>_Top` / `<Layer>_Base` |
| **Deviation surveys** | `<WELL>_Survey.dev` / `.xlsx` / `.csv` / `.txt`, or `surveys.xlsx` | Petrel `.dev` exports are read with their header (wellhead, datum, X/Y/Z, AZIM_TN/GN). Otherwise MD/INC/AZI, with position taken from `wellheads.xlsx` (`Well, X, Y, RKB`) |
| **Crossing angles** (Excel) | `crossing_angles.xlsx` or `<WELL>_Angles.xlsx` | `Well, MD, Angle [, Surface]`; signed or unsigned |
| **Formation tops** (Excel) | `FM_tops.xlsx` / `tops.xlsx` or `<WELL>_Tops.xlsx` | `Well, Surface, MD`; a Petrel well-tops export works as is |
| Thickness table | `layer_thickness.xlsx` | Optional `[Well,] Name, TST` |
| Settings | `crossing_meta.csv` | Optional per-well settings: sensor offset, bit size, BHA, default thickness, status |

**What the surfaces add** (they need the well position, which comes from the survey X/Y or a wellhead):
- **Thickness at every crossing**: (base − top) × cos(dip), bounces included.
- **Silt intervals for planned wells**: the planned trajectory is intersected with the silt top and base surfaces. This also applies to drilled wells without tops.
- **A dip model** where there is no dip data. When the dip comes from the surfaces, the grid-north survey azimuth is used where available.
- **A mistie check**: `mistie_entry_md` / `mistie_exit_md` give surface minus tops pick per event.

**Order of precedence.**
- Silt intervals: `<WELL>_Layers` > formation tops > surface intersections > VSH/GR detection.
- Bedding dip: dip data > constant in meta > surfaces.
- Thickness: Layers TST > surfaces > thickness table > calculated from the angle > `--default-tst`.

**Check before running.** `python crossing_analysis.py --inspect` lists, per well:
- which files were found and which header row and sheet were used;
- which column mapped to which quantity;
- the DLIS frame, index and channels with their units;
- the silt surfaces matched in the tops.

**Drilling DLIS.** The tool scans every logical file and frame and uses the
frame with the most drilling channels. Common mnemonics are recognised: ROP
(`ROP, ROPA, ROP5`), WOB (`WOB, SWOB`), RPM (`RPM, SRPM, TRPM`) and torque
(`TQA, TORQUE, STOR`). Missing ones can be added to `DRILL_ALIASES` in
`crossing_io.py`. Units are read from the channels and converted to m, m/h, kN,
rpm and kN·m (ft, 0.1 in, klbf, t, kft·lbf, ft/h, …). An unknown unit is
reported in `--inspect`. Time-indexed frames need a bit-depth channel (`BDEP`,
`DBTM`, …). They are filtered to on-bottom drilling, either bit at hole depth
(`DMEA`) or new maximum depth, then reduced to one median value per 0.1 m.

**How tops become events.** Surfaces matching `--silt-pattern` (default
`silt`) are grouped per layer, so `Silt 2 Top` and `Silt 2 Base` (or
`Top Silt2`, `Silt2_Base`) belong together. Along the well the state flips
between outside and inside the layer at every pick. Leaving through the other
surface is a **crossing**; leaving through the same surface is a **bounce**.
If a layer has only top picks, its interval runs to the next pick.

**Which angle is used.** `--angle-source auto` (the default) uses your provided
angle at each crossing and falls back to the calculated one. When both exist,
`alpha_diff` in `events.csv` shows provided minus calculated |α| per event,
which is a check on the dip model. Unsigned provided angles take their sign
from the calculated angle or from the tops: entering through a top is
down-section.

Without a survey and a dip source, dip class is "unknown". The other metrics
only need tops, angles and drilling data.

**Planned wells.** A well with only a survey, plus surfaces or Layers picks,
is treated as planned. You can also set `status=planned` in `crossing_meta.csv`.
Its crossings are found from the surfaces and scored against the history in
`plan_risk.csv`.

**Sign conventions.** α > 0 means the well is moving down-section; α < 0 means
it is moving up-section. Apparent dip > 0 means the beds dip in the drilling
direction (drilling *downdip*). For a near-horizontal well,
α ≈ (90 − INC) − apparent dip.

**Settings.** Layer detection (`LAYER_DETECT`, or `--vsh-min/--gr-min/--min-md`),
the trouble definition (`TROUBLE`: lost MD ≥ 30 m or excess ratio ≥ 2), the
low-angle limit and the bins are all in the CONFIG block at the top of
`crossing_analysis.py`.

> At 1–2° attack angles, a dip error of ±0.5° changes the answer. Use the best
> dip model you have (image logs where available), check events with uncertain
> dip, and treat thresholds from a few dozen events as indicative.

