# Dummy geomodel export (SYNTHETIC)

This is made-up test data for building and checking horizon input to
`crossing_analysis.py`. It does not represent any real field. To regenerate it,
run `python examples/make_dummy_surfaces.py`.

| File | Content |
|------|---------|
| `TopRes.irap`, `BaseRes.irap` | Top and base reservoir |
| `Silt1_Top/Base.irap` … `Silt3_Top/Base.irap` | Top and base of each silt. Thickness varies smoothly from 1.0 to 1.5 m |
| `wellheads.csv` | `well, x, y, rkb_elev` (m above MSL) |
| `DUMMY-A_Survey.csv`, `DUMMY-B_Survey.csv` | `MD, INC, AZI`, with a station every 10 m |
| `horizon_intersections_truth.csv` | Every place a well crosses a surface: MD, X, Y, TVDSS, crossing direction, local dip and dip azimuth, and the silt's thickness there |
| `overview.png` | Map of Silt2_Top with both well paths, and a cross-section along DUMMY-A |

**Surface format:** IRAP classic ASCII, as in Petrel's *IRAP classic grid (ASCII)*
export. The grid is 161 × 121 nodes at 25 m spacing with no rotation. Depths are
TVDSS in metres, positive down. Undefined nodes are `9999900`.

**Structure:** the beds dip about 2° toward 100°, with a gentle dome.

- **DUMMY-A** drills toward 95°, i.e. downdip. It goes down through Silt1 and
  later comes back up through it.
- **DUMMY-B** drills toward 280°, i.e. updip. It crosses Silt1, then enters Silt2
  and bounces: it leaves through Silt2's top without reaching the base.
