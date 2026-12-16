"""Rebuild the three figures solely from the package CSV files."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import pandas as pd
import numpy as np

base = Path(__file__).resolve().parents[2]
out = base / "results/figures/diagnostics"
out.mkdir(parents=True, exist_ok=True)
read = lambda n: pd.read_csv(base / "results/tables/diagnostics" / (n + ".csv"))
fonts = {f.name for f in fm.fontManager.ttflist}
font = next(
    f
    for f in ["Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei", "Arial Unicode MS"]
    if f in fonts
)
red = "#AB2034"
navy = "#183954"
teal = "#087D83"
grey = "#687784"
ink = "#172F42"
gold = "#B37626"
bg = "#E0E6EB"
plt.rcParams.update(
    {
        "font.family": font,
        "font.size": 11,
        "axes.unicode_minus": False,
        "text.color": ink,
        "axes.labelcolor": grey,
        "xtick.color": grey,
        "ytick.color": grey,
        "lines.linewidth": 2.15,
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
    }
)


def canvas(title, h=5.2, shape=(1, 2), w=12.6, top=0.755, bottom=0.20):
    fig, axs = plt.subplots(*shape, figsize=(w, h), squeeze=False)
    fig.subplots_adjust(left=0.067, right=0.967, top=top, bottom=bottom, wspace=0.24)
    fig.text(0.04, 0.94, title, fontsize=17, fontweight="bold", va="top")
    for ax in axs.flat:
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0, pad=6)
        ax.yaxis.grid(True, color=bg, linewidth=0.8)
    return fig, axs.flat


def finish(fig, txt, name):
    fig.text(0.04, 0.036, txt, fontsize=10, color=grey, va="bottom")
    fig.savefig(out / (name + ".png"), dpi=165, facecolor="white")
    plt.close(fig)


def label(ax, t):
    ax.set_title(t, loc="left", color=navy, fontweight="bold", fontsize=12, pad=13)


fig, (ax, bx) = canvas("图 9 的树模型更接近 10 个节点的设定", h=5.45, top=0.748, bottom=0.217)
d = read("fig9_readback")
x = np.arange(36)
label(ax, "发表图按同一组号对齐后的月度夏普比率")
ax.plot(x, d.fig6_sr, c=grey, ls=(0, (3, 2)), lw=1.6, label="图 6，40 个节点")
ax.plot(x, d.fig7_sr, c=teal, label="图 7，10 个节点")
ax.scatter(
    x, d.fig9_sr, facecolors="white", edgecolors=red, s=20, zorder=5, linewidths=1.3, label="图 9，AP 树"
)
ax.set_xticks(x[::5], d.id.to_numpy()[::5])
ax.set_xlabel("特征组号（依图 9 原顺序，间隔标注）", fontsize=10)
ax.set_ylim(0.18, 0.73)
ax.legend(frameon=False, loc="upper left", fontsize=9.2, handlelength=2.3)
label(bx, "36 组平均月度夏普比率")
a = read("ap_window").query("model=='AP10'").groupby("window").sr.mean()
m = read("ml_fig9_summary").query("variant=='full_grid'").set_index("model").mean_sr
hits = ["DL-MV", "DL-LS", "RF-MV", "RF-LS"]
val = [a[360], a[120], *m[hits]]
idx = list(range(6))
bx.yaxis.grid(False)
bx.xaxis.grid(True, color=bg)
bx.barh(idx, val, color=[red, navy] + [teal] * 4, height=0.59)
bx.set_yticks(idx, ["AP10 · 30 年", "AP10 · 10 年"] + hits, fontsize=10.2)
bx.set_xlim(0, 0.495)
bx.invert_yaxis()
for j, v in enumerate(val):
    bx.text(v + 0.009, j, f"{v:.3f}", va="center", fontsize=10)
chart = (
    d[["id", "fig9_sr", "fig7_sr", "fig6_sr"]]
    .melt("id", var_name="model", value_name="value")
    .assign(panel="A")
)
right = pd.DataFrame(dict(id=0, model=["AP10_360", "AP10_120", *hits], value=val, panel="B"))
pd.concat([chart, right]).to_csv(out / "Figure9_windows.csv", index=False)
finish(
    fig,
    "左图为原图估读。右图为重估结果，年数指树模型用于估权的历史长度。四种预测策略均使用完整训练池。",
    "Figure9_windows",
)
fig, (ax, bx) = canvas("剔除小市值股票后，组合仍有正收益，五因子截距接近零", h=5.55, top=0.74, bottom=0.215)
m = read("size_results")
model = ["AP10", "AP40", "TS32", "TS64"]
f = m[m.case == "market100"].set_index("model").loc[model]


def pair(ax, a, b, lim, title, digits):
    label(ax, title)
    x = np.arange(4)
    for vals, off, col, lab in [(a, -0.19, "#9EAFBC", "论文表 III"), (b, 0.19, red, "逐股重估")]:
        ax.bar(x + off, vals, 0.34, color=col, label=lab, zorder=3)
        for i, y in enumerate(vals):
            ax.text(
                i + off,
                y + (0.018 if y > 0 else -0.018) * (lim[1] - lim[0]),
                f"{y:.{digits}f}",
                fontsize=9,
                color=navy if off < 0 else red,
                ha="center",
                va="bottom" if y >= 0 else "top",
            )
    ax.set_xticks(x, model)
    ax.set_ylim(*lim)
    ax.axhline(0, c=grey, lw=1)
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=9)


pair(ax, [0.30, 0.22, 0.17, 0.17], f.sr, (0, 0.40), "月度夏普比率", 3)
pair(bx, [3.87, 2.57, 0.72, 1.00], f.t_FF5, (-1.22, 5.25), "五因子截距的 t 值", 2)
bx.axhline(1.96, ls=(0, (3, 3)), c=teal, lw=1.1)
bx.text(3.44, 2.03, "1.96", ha="right", va="bottom", fontsize=9, color=teal)
pd.DataFrame(
    dict(
        model=model,
        paper_sr=[0.30, 0.22, 0.17, 0.17],
        sr=f.sr.values,
        paper_t=[3.87, 2.57, 0.72, 1.00],
        t=f.t_FF5.values,
    )
).to_csv(out / "TableIII_screen.csv", index=False)
finish(
    fig,
    "每月先剔除市值占比不超过 0.01% 的股票，再重新分组和估权。虚线为双侧 5% 检验的正向近似临界值。",
    "TableIII_screen",
)
fig, (ax, bx) = canvas("预测相同，分组方法仍会改变均值方差组合的表现", h=5.3, top=0.745, bottom=0.22)
d = read("ml_results").query("group==0 and variant=='full_grid'")
for ax, md, t in [(ax, "DL-MV", "神经网络"), (bx, "RF-MV", "随机森林")]:
    a = d[d.model == md].pivot(index="k", columns="rule", values="sr")
    label(ax, t + "（" + md + "）")
    for side, col, ls, lab in [
        ("fixed", navy, "-", "从 50 组中选 K 组"),
        ("direct", red, "--", "直接分成 K 组"),
    ]:
        ax.plot(a.index, a[side], color=col, ls=ls, lw=2, label=lab + "  " + f"{a[side].mean():.3f}")
    ax.set_xlim(4, 51)
    ax.set_ylim(0.10, 0.51)
    ax.set_yticks([0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xticks([5, 10, 20, 30, 40, 50])
    ax.set_xlabel("基础资产数量 K", fontsize=10)
    ax.legend(frameon=False, loc="upper right", fontsize=9.5)
d[d.model.isin(["DL-MV", "RF-MV"])][["model", "rule", "k", "sr"]].to_csv(
    out / "Figure15_sorting.csv", index=False
)
read("block_intervals").query("block==12").to_csv(out / "SR_intervals.csv", index=False)
finish(
    fig,
    "纵轴为样本外月度夏普比率，图例数字是 46 个 K 的等权均值。两种方法在 K = 50 时使用相同资产，曲线在最右端重合。",
    "Figure15_sorting",
)
