"""Rebuild five figures exclusively from aggregate results. Run via run.py figures."""

from pathlib import Path
import os
import sys
import pandas as pd

MODELS = ["AP10", "AP40", "TS32", "TS64"]
POOLS = ["Full", "Ex10", "Ex20", "Ex30", "Ex40"]
COLORS = ["#635483", "#00776d", "#9b6130", "#163d68"]
ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("US_REPO", ROOT.parents[1]))


def figure_data(results):
    src = results / "tables"
    t = (
        pd.read_csv(src / "table.csv")
        .pivot(index="pool", columns="model", values="sr")
        .loc[POOLS, MODELS]
    )
    t.columns.name = None
    a = t.copy()
    a.insert(0, "excluded_pct", [0, 10, 20, 30, 40])
    yield "01_size_screen", a.reset_index(drop=True)
    c = pd.read_csv(src / "intervals.csv").query("block==6").set_index("contrast")
    yield "02_difference_ci", c.loc[["refit_Full", "refit_Ex30", "refit_D"]].reset_index()
    b = pd.read_csv(REPO / "results/tables/TableI.csv").query("metric=='sr_monthly'").copy()
    b["label"] = b.method.replace("AP Trees", "AP") + b.n_assets.astype(str)
    us = b.set_index("label").author_refit_value
    yield "03_markets", pd.DataFrame(
        {"model": MODELS, "US": us[MODELS].values, "China": t.loc["Full", MODELS].values}
    )
    v = pd.read_csv(src / "robust.csv")
    yield "04_rolling", v[v.version.isin(["refit", "rolling"])].reset_index(drop=True)
    yield "05_periods", pd.read_csv(src / "periods.csv")


def render(results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    matplotlib.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "svg.hashsalt": "china-ap-2025",
            "font.family": "DejaVu Sans",
            "text.color": "#192d41",
            "axes.labelcolor": "#29445a",
            "xtick.color": "#344963",
            "ytick.color": "#344963",
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )
    dst = results / "figures"
    dst.mkdir(exist_ok=True, parents=True)
    specs = [
        (
            "Small-stock exclusions and performance",
            "China A-shares, 2017–2025. Each screen is fitted independently.",
        ),
        (
            "AP40 minus TS64",
            "Monthly Sharpe ratio differences with paired 95% intervals. Six-month blocks.",
        ),
        (
            "U.S. replication and China extension",
            "The test periods differ. Both estimates use refitted weights.",
        ),
        (
            "Fixed and rolling estimates",
            "Annual refits use the previous 17 years. Test period 2017–2025.",
        ),
        (
            "Performance in three test windows",
            "Fixed model. Each window spans 36 months. Full sample and Ex30 shown separately.",
        ),
    ]
    for j, (name, d) in enumerate(figure_data(results)):
        d.to_csv(dst / (name + ".csv"), index=False, lineterminator="\n")
        fig = plt.figure(figsize=(9.4, 4.9))
        title, subtitle = specs[j]
        fig.text(0.06, 0.905, title, fontsize=17, weight="bold")
        fig.text(0.06, 0.84, subtitle, color="#506576", size=10.5)

        def axes(l, b, w, h):
            ax = fig.add_axes([l, b, w, h])
            ax.set_axisbelow(True)
            ax.grid(axis="x" if j == 1 else "y", color="#d9e2e8", lw=0.8)
            if j != 1:
                ax.set_ylabel("Monthly Sharpe ratio", labelpad=10)
            return ax

        if j == 0:
            ax = axes(0.11, 0.17, 0.84, 0.54)
            for m, color, marker in zip(MODELS, COLORS, "^osD"):
                ax.plot(
                    d.excluded_pct,
                    d[m],
                    label=m,
                    color=color,
                    lw=2.3,
                    marker=marker,
                    ms=6,
                    ls="-" if m.startswith("AP") else "--",
                    mfc="white" if m.startswith("TS") else color,
                )
            ax.set_xticks(d.excluded_pct, [f"{v}%" for v in d.excluded_pct])
            ax.set_xlabel("Share of eligible stocks removed, smallest first", labelpad=9)
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False)
        if j == 1:
            ax = axes(0.21, 0.18, 0.45, 0.55)
            ax.axvline(0, ls="--", color="#526476")
            labels = ["Full", "Ex30", "Full minus Ex30"]
            ax.set_yticks([2, 1, 0], labels)
            for i, r in d.iterrows():
                z = 2 - i
                color = "#00776d" if i < 2 else "#ac491d"
                ax.plot([r.low, r.high], [z, z], color=color, lw=2.6, marker="|", ms=11)
                ax.plot(r.estimate, z, color=color, marker="o", ms=8)
                ax.text(
                    1.06,
                    z,
                    f"{r.estimate:+.4f}   [{r.low:+.4f}, {r.high:+.4f}]",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    color=color,
                    size=10.8,
                )
            ax.set_ylim(-0.55, 2.55)
            ax.set_xlabel("Difference in monthly Sharpe ratio", labelpad=10)
        if j == 2:
            ax = axes(0.11, 0.12, 0.84, 0.57)
            x = np.arange(4)
            for k, (m, lab) in enumerate(
                [("US", "United States, 1994–2016"), ("China", "China, 2017–2025")]
            ):
                bars = ax.bar(
                    x + (k - 0.5) * 0.36, d[m], width=0.34, color=COLORS[3 - 2 * k], label=lab
                )
                ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=10)
            ax.set_xticks(x, d.model)
            ax.margins(y=0.17)
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
        if j in [3, 4]:
            ymin = min(0.0, d[MODELS].min().min() * 1.4)
            ymax = d[MODELS].max().max() * 1.12
            for k, pool in enumerate(["Full", "Ex30"]):
                ax = axes(0.105 + 0.463 * k, 0.13, 0.389, 0.50)
                if k:
                    ax.set_ylabel("")
                ax.set_title(pool, pad=9, fontsize=11.5, fontweight="bold")
                a = d[d.pool == pool]
                if j == 3:
                    x = np.arange(4)
                    for idx, m in enumerate(["refit", "rolling"]):
                        v = a.set_index("version").loc[m, MODELS].to_numpy(float)
                        ax.bar(
                            x + (idx - 0.5) * 0.37,
                            v,
                            width=0.345,
                            color=COLORS[3 - 2 * idx],
                            label=["Fixed", "Rolling"][idx],
                        )
                    ax.set_xticks(x, MODELS)
                else:
                    x = np.arange(3)
                    for i, m in enumerate(MODELS):
                        ax.bar(x + (i - 1.5) * 0.2, a[m], width=0.188, label=m, color=COLORS[i])
                    ax.set_xticks(
                        x, [f"{s[:4]}–{e[2:4]}" for s, e in zip(a.start, a.end)], fontsize=10
                    )
                    ax.axhline(0, color="#3a5268", lw=0.7)
                ax.set_ylim(ymin, ymax)
            handles, labels = ax.get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                ncol=len(labels),
                frameon=False,
                loc="upper center",
                bbox_to_anchor=(0.52, 0.813),
            )
        fig.savefig(dst / (name + ".png"), dpi=165)
        fig.savefig(dst / (name + ".svg"), metadata={"Date": None})
        plt.close(fig)


if __name__ == "__main__":
    render(Path(sys.argv[1]))
