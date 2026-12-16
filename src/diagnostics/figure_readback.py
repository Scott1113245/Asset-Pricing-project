"""Digitise only the clearly separable red AP series of published Figure 9.
Coordinates in the unscaled, embedded 1330 x 1282 raster on page 2481 (PDF page 35).
Labels transcribed from the horizontal axis. No data from the fits used to locate points.
"""

from pathlib import Path
import os, io
import numpy as np
import pandas as pd
import pymupdf as fitz
from PIL import Image

dest = Path(__file__).resolve().parents[2]
src = dest / "original"
res = dest / "results/tables/diagnostics"
labels = [
    30,
    17,
    4,
    27,
    33,
    12,
    22,
    32,
    5,
    28,
    15,
    31,
    35,
    13,
    11,
    29,
    1,
    6,
    9,
    10,
    8,
    2,
    36,
    14,
    23,
    18,
    19,
    34,
    7,
    21,
    20,
    26,
    24,
    25,
    3,
    16,
]
q = fitz.open(next(p for d in [dest, src] for p in d.glob("*Forest through the Trees*.pdf")))
p = q[34]
assert "Figure 9." in p.get_text()
pix = q.extract_image(p.get_images()[0][0])["image"]
u = np.asarray(Image.open(io.BytesIO(pix)).convert("RGB")).astype(float)
assert u.shape == (1282, 1330, 3)
col = np.minimum(u[:, :, 0] - u[:, :, 1], u[:, :, 0] - u[:, :, 2])


def centers(xl, xr, yrange):
    vals = []
    for x in np.linspace(xl, xr, 36).round().astype(int):
        yy, xx = np.where(col[yrange[0] : yrange[1], x - 2 : x + 3] > 55)
        assert len(yy) > 2
        vals.append(np.median(yy) + yrange[0])
    return np.array(vals)


y1 = centers(97, 1123, (10, 440))
y2 = centers(81, 1122, (675, 1100))
# Upper panel approx. y=420, 301, 181, 62 for SR=0,.2,.4,.6.
# Lower panel approx. y=1013,895,776 for t=0,4,8.
frame = pd.DataFrame(
    dict(id=labels, fig9_sr_y=y1, fig9_t_y=y2, fig9_sr=(420 - y1) * 0.6 / 358, fig9_t=(1013 - y2) * 8 / 237)
)
ref = res / "published_markers.csv"
ref = pd.read_csv(ref)
frame = frame.merge(ref[["id", "fig7_sr", "fig6_sr", "C4_FF5_t"]], on="id", validate="1:1")
for md in ["AP10", "AP40"]:
    d = pd.read_csv(res / "ap_window.csv").query("model==@md and window==360").set_index("group")
    frame[md + "_sr"] = frame.id.map(d.sr)
    frame[md + "_t"] = frame.id.map(d.t_FF5)
assert len(frame) == 36
frame.to_csv(res / "fig9_readback.csv", index=False)
results = []
for f, targets in [
    ("fig9_sr", ["fig7_sr", "fig6_sr", "AP10_sr", "AP40_sr"]),
    ("fig9_t", ["C4_FF5_t", "AP10_t", "AP40_t"]),
]:
    for name in targets:
        dif = abs(frame[f] - frame[name])
        results.append(
            dict(
                stat=f,
                compare=name,
                avg=frame[f].mean(),
                ref=frame[name].mean(),
                mae=dif.mean(),
                max_abs=dif.max(),
                r=frame[f].corr(frame[name]),
            )
        )
df = pd.DataFrame(results)
df.to_csv(res / "fig9_readback_error.csv", index=False)
print(df.round(5).to_string(index=False))
