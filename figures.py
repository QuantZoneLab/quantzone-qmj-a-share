import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as dates
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from qmj import OUT

if os.getenv("QMJ_CJK_DIR"):
    sys.path.insert(0, str(Path(os.environ["QMJ_CJK_DIR"]).resolve()))
from cjk_plot_helper import configure_cjk_font, save_figure_verified

INK, BLUE, TEAL, RED, GOLD, GREY = "#162e47", "#2b64ae", "#008373", "#c4553d", "#bd8723", "#778da3"


def charts(nav, annual, metrics):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#c7d1db", "text.color": INK,
                         "xtick.color": "#4b6279", "ytick.color": "#4b6279", "axes.titlecolor": INK})
    font = configure_cjk_font()
    print("中文字体", font_manager.findfont(font))
    nav = nav.set_axis(pd.to_datetime(nav.index))
    files = []

    def new(num, title, note, cols=1, ratios=None):
        fig, axes = plt.subplots(1, cols, figsize=(14, 7.5), squeeze=False, width_ratios=ratios)
        fig.subplots_adjust(top=.77, bottom=.15, left=.07, right=.965, wspace=.23)
        fig.text(.055, .91, f"{num:02}   /   {title}", size=22, weight="bold")
        fig.text(.055, .85, note, size=13, color="#46627c")
        fig.text(.055, .045, "QuantZone  ·  2017.01.03 — 2026.12.23     |     月末信号，次月逐日维持目标权重，组合收益已扣费", color="#587087", size=10)
        for ax in axes.flat:
            ax.grid(axis="y", color="#dce5ed", lw=.75)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=7)
        return fig, axes[0]

    def save(fig, name):
        path = OUT / "figures" / name
        save_figure_verified(fig, path, cjk_prop=font, dpi=200)
        files.append(path)
        plt.close(fig)

    def curves(ax, keys, labels, colors, title, cols=2):
        for k, label, color in zip(keys, labels, colors):
            ax.plot(nav.index, nav[k], lw=1.55, label=f"{label}  {metrics[k]['cagr']:.1%}", color=color)
        ax.legend(loc="upper left", frameon=False, fontsize=10, ncol=cols, columnspacing=1.35)
        ax.set_title(title, loc="left", pad=12, fontsize=13, weight="bold")
        ax.margins(x=.01)
        ax.set_ylim(top=ax.get_ylim()[1]*1.20)
        ax.xaxis.set_major_locator(dates.YearLocator(2 if len(fig.axes) < 3 else 3))
        ax.xaxis.set_major_formatter(dates.DateFormatter("%Y"))

    fig, axes = new(1, "质量五分组的十年净值", "Q1 质量最低，Q5 质量最高。图例列出各组年化收益率，净值从 1 起算。", 2)
    for ax, tag, title in zip(axes, ("", "_VW"), ("等权", "流通市值加权")):
        labels = [f"Q{i}" for i in range(1, 6)]
        curves(ax, [s+tag for s in labels], labels, [RED, GOLD, GREY, BLUE, TEAL], title)
    save(fig, "fig1_qmj_5groups_nav.png")

    fig, axes = new(2, "盈利、成长与安全各贡献了多少", "每项分别选出得分最高和最低的 20% 股票，等权持有。图例列出年化收益率。", 3)
    for ax, key, title in zip(axes, ("Prof", "Grow", "Safe"), ("盈利能力", "盈利成长", "安全性")):
        keys = [key+"_High", key+"_Low"]
        curves(ax, keys, ["前 20%", "后 20%"], [TEAL, RED], title, 1)
        ax.set_xlabel("最大回撤   " + "  /  ".join(f"{metrics[k]['mdd']:.1%}" for k in keys), labelpad=12)
    save(fig, "fig2_qmj_three_pillars.png")

    fig, (ax, side) = new(3, "把质量加入估值与股息筛选", "同一股票池内按各自得分选前 10%，等权持有。左图图例列出年化收益率。", 2, [2.2, 1])
    names = ["QARP_Val", "QARP_Div", "QMJ_Only", "Value_Only", "Dividend_Only"]
    labels = ["质量 + 估值", "质量 + 股息", "纯质量", "纯估值", "纯股息"]
    colors = [TEAL, BLUE, RED, GOLD, GREY]
    curves(ax, names, labels, colors, "复利净值")
    bars = side.barh(labels, [metrics[k]["mdd"] for k in names], color=colors, height=.53)
    side.invert_yaxis()
    side.set_title("最大回撤", loc="left", pad=12, weight="bold")
    side.grid(False)
    side.xaxis.set_major_formatter(PercentFormatter(1, 0))
    side.bar_label(bars, labels=[f"{metrics[k]['mdd']:.1%}" for k in names], label_type="center", color="white")
    save(fig, "fig3_qarp_vs_value_dividend_qmj.png")

    fig, (ax, side) = new(4, "不同市值下的质量效应", "按总市值中位数分层，质量取全池最高和最低的 30%。右图为理论多空日收益的年度复利。", 2, [1.25, 1])
    curves(ax, ["Small_Q", "Small_J", "Big_Q", "Big_J"], ["小盘优质", "小盘低质", "大盘优质", "大盘低质"],
           [TEAL, GOLD, BLUE, RED], "流通市值加权净值与年化收益率")
    y = annual.QMJ_FF
    bars = side.bar(y.index.str[-2:], y, color=np.where(y > 0, TEAL, RED), width=.63)
    side.bar_label(bars, labels=[f"{v:.1%}" for v in y], padding=4, fontsize=9)
    side.set_title("QMJ 理论多空收益率", loc="left", pad=12, weight="bold")
    side.axhline(0, color=INK, lw=.8)
    side.yaxis.set_major_formatter(PercentFormatter(1, 0))
    side.margins(y=.18)
    side.set_xlabel("年份（20xx），2026 年截至 12 月 23 日", labelpad=10)
    save(fig, "fig4_size_x_quality_and_annual.png")
    return files
