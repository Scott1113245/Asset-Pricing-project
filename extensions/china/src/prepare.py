"""Build a local-only equity panel for the China Table I extension."""

from pathlib import Path
import os, zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("CSMAR_DIR", ROOT / "local" / "inputs")).expanduser()
OUT = Path(os.environ.get("CHINA_WORK", ROOT / "local")).expanduser()
OUT.mkdir(exist_ok=True, parents=True)


def locate(code):
    """Find by table name, never by a user's download job ID."""
    target = code.lower() + ".csv"
    matches = []
    if not DATA.is_dir():
        raise FileNotFoundError("Provide an existing input directory via --data-dir or CSMAR_DIR")
    for path in DATA.iterdir():
        if not path.is_file():
            continue
        if path.name.lower() == target:
            matches.append((path, None))
        if path.suffix.lower() == ".zip" and zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z:
                matches.extend(
                    (path, n) for n in z.namelist() if n.rsplit("/", 1)[-1].lower() == target
                )
    if len(matches) != 1:
        raise ValueError(
            f"{code}: expected one CSV or ZIP member, found {len(matches)}. Use a single data vintage."
        )
    return matches[0]


def read(code, columns=None):
    path, member = locate(code)
    options = dict(usecols=columns, dtype={"Stkcd": str}, low_memory=False)
    if member is None:
        return pd.read_csv(path, **options)
    with zipfile.ZipFile(path) as z, z.open(member) as f:
        return pd.read_csv(f, **options)


def prepare():
    m = read("TRD_Mnth", ["Stkcd", "Trdmnt", "Msmvttl", "Mretwd", "Markettype", "Ndaytrd"])
    co = read("TRD_Co")
    b = read("FS_Combas")
    i = read("FS_Comins")
    ann = read("IAR_Rept")
    rf = read("TRD_Nrrate")
    ff = pd.read_excel(DATA / "factors_monthly_2025.xlsx").set_index("trdmnt").sort_index()
    assert ff.index.tolist() == pd.period_range("2000-01", "2025-12", freq="M").astype(str).tolist()
    assert not ff["mkt smbff3 hmlff3 smbff5 hmlff5 rmw cma monthlyrf".split()].isna().any().any()
    ff["rf_alt"] = (
        rf[rf.Nrr1 == "NRI01"]
        .sort_values("Clsdt")
        .set_index("Clsdt")
        .Nrrmtdt.rename(index=lambda s: s[:7])
        .groupby(level=0)
        .last()
        .shift()
        / 100
    )
    ff.to_csv(OUT / "factors.csv")
    assert not m.duplicated(["Stkcd", "Trdmnt"]).any()
    k = ["Stkcd", "Accper"]
    for a in (b, i):
        assert (
            (a.Typrep == "A").all()
            and a.Accper.str.endswith("12-31").all()
            and not a.duplicated(k).any()
        )
    i[k].merge(b[k], how="outer", indicator=True).query('_merge != "both"').to_csv(
        OUT / "unmatched.csv", index=False
    )
    ann = ann.loc[ann.Reptyp == 4, k + ["Annodt"]]
    a = b.merge(i, on=k, validate="1:1", suffixes=("_b", "_i")).merge(
        ann, on=k, how="left", validate="1:1"
    )
    a["fiscal"] = a.Accper.str[:4].astype(int)
    a["pub"] = pd.to_datetime(a.Annodt, errors="coerce")
    ok = a.pub > pd.to_datetime(a.Accper)
    a["available"] = a.pub
    for suffix in ["b", "i"]:
        revised = a["IfCorrect_" + suffix].eq(1)
        correction = pd.to_datetime(a["DeclareDate_" + suffix], errors="coerce")
        ok &= ~revised | correction.notna()
        a.loc[revised & correction.gt(a.available), "available"] = correction
    a.loc[~ok, "available"] = pd.NaT
    prev = a[["Stkcd", "fiscal", "available", "A001000000"]].copy()
    prev.fiscal += 1
    a = a.merge(prev, on=["Stkcd", "fiscal"], suffixes=("", "_lag"), validate="1:1", how="left")
    cutoff = pd.to_datetime((a.fiscal + 1).astype(str) + "-06-30")
    timely = (a.available <= cutoff) & (a.available_lag <= cutoff)
    a["OP"] = (
        a.B001101000 - a.B001201000 - a.B001209000 - a.B001210000 - a.B001211000
    ) / a.A003100000
    a["INV"] = a.A001000000 / a.A001000000_lag - 1
    eligible = (
        (a.A003100000 > 0)
        & (a.A001000000_lag > 0)
        & (a.A001000000 > 0)
        & np.isfinite(a.OP)
        & np.isfinite(a.INV)
    )
    a["timely"] = timely
    a["complete"] = eligible
    a.groupby("fiscal")[["timely", "complete"]].sum().to_csv(OUT / "availability.csv")
    print("financial", len(a), eligible.sum(), (eligible & timely).sum())
    a = a[eligible & timely].copy()
    a["latest"] = a[["available", "available_lag"]].max(axis=1)
    a = a[["Stkcd", "fiscal", "latest", "OP", "INV"]]
    # Build the stock universe ONLY with rows known in the formation month.
    pre = m[m.Markettype.isin([1, 4, 16, 32])].copy()
    pre = pre[(pre.Msmvttl > 0) & (pre.Ndaytrd > 0)]
    pre = pre.merge(co[["Stkcd", "Listdt", "Nnindcd"]], on="Stkcd", how="left", validate="m:1")
    print("unmatched company", pre.Listdt.isna().sum())
    pre["formdate"] = pd.to_datetime(pre.Trdmnt + "-01") + pd.offsets.MonthEnd(0)
    pre = pre[
        (pd.to_datetime(pre.Listdt) + pd.DateOffset(months=6) <= pre.formdate)
        & ~pre.Nnindcd.str.startswith("J", na=False)
    ]
    pre["month"] = (pre.formdate + pd.Timedelta(days=1)).dt.strftime("%Y-%m")
    pre = pre[pre.month.between("2000-01", "2025-12")].copy()
    pre["fiscal"] = pre.formdate.dt.year - 1 - (pre.formdate.dt.month < 6).astype(int)
    pre = pre.rename(columns={"Msmvttl": "Size", "Trdmnt": "formation"})
    pre = pre[["Stkcd", "month", "formation", "formdate", "fiscal", "Size"]].merge(
        a, on=["Stkcd", "fiscal"], how="left", validate="m:1"
    )
    pre["has_fundamentals"] = pre.OP.notna()
    pre.groupby("month").agg(
        before_reports=("Size", "size"), after_reports=("has_fundamentals", "sum")
    ).to_csv(OUT / "universe.csv")
    x = pre[pre.has_fundamentals].copy()
    x = x.sort_values(["month", "Size", "Stkcd"]).reset_index(drop=True)
    x["rank_size"] = x.groupby("month").cumcount() + 1
    x["ex30"] = x.rank_size > np.floor(x.groupby("month").Size.transform("size") * 0.30)
    x = x.merge(
        m[["Stkcd", "Trdmnt", "Mretwd"]].rename(columns={"Trdmnt": "month", "Mretwd": "ret"}),
        on=["Stkcd", "month"],
        how="left",
        validate="1:1",
    )
    x["rf"] = x.month.map(ff.monthlyrf)
    assert (x.latest <= x.formdate).all() and x.month.nunique() == 312 and x.rf.notna().all()
    print(
        "panel", x.shape, "missing ret", x.ret.isna().sum(), "ret extrema", x.ret.min(), x.ret.max()
    )
    x.groupby("month").agg(n=("Size", "size"), kept=("ex30", "sum"), valid=("ret", "count")).to_csv(
        OUT / "sample.csv"
    )
    x.to_csv(OUT / "panel.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 1})


if __name__ == "__main__":
    prepare()
