# -*- coding: utf-8
"""阶段5：S-TDMA 超帧结构 + 端到端时延分解。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from common import C_LIGHT, ensure_out_dir, setup_plot_style

# 超帧定义 (ms) — 与 phase2 §4.2/4.3 一致
LANDING_SLOTS = [
    ("SYNC", 2, "#4C72B0"),
    ("RANG O→L", 10, "#C44E52"),
    ("RANG L→O", 10, "#C44E52"),
    ("TC", 10, "#DD8452"),
    ("TC", 10, "#DD8452"),
    ("TM", 10, "#55A868"),
    ("TM", 10, "#55A868"),
    ("ROUT", 10, "#8172B3"),
    ("预留", 14, "#CCCCCC"),
    ("预留", 14, "#CCCCCC"),
]
SCIENCE_SLOTS = [
    ("SYNC", 1, "#4C72B0"),
    ("TC/TM", 4, "#DD8452"),
    ("TC/TM", 4, "#DD8452"),
    ("SCI", 5, "#55A868"),
    ("SCI", 5, "#55A868"),
    ("SCI", 5, "#55A868"),
    ("SCI", 5, "#55A868"),
    ("SCI", 5, "#55A868"),
    ("SCI", 5, "#55A868"),
    ("ROUT", 5, "#8172B3"),
]


def _draw_superframe(ax, slots, title: str) -> None:
    t = 0.0
    for name, dur, color in slots:
        ax.barh(0, dur, left=t, height=0.5, color=color, edgecolor="white", linewidth=0.5)
        if dur >= 5:
            ax.text(t + dur / 2, 0, name, ha="center", va="center", fontsize=7, color="white")
        t += dur
    ax.set_xlim(0, t)
    ax.set_ylim(-0.5, 0.8)
    ax.set_yticks([])
    ax.set_xlabel("时间 (ms)")
    ax.set_title(title)


def e2e_delay_ms(
    distance_km: float,
    superframe_ms: float,
    hops: int = 2,
    arq: bool = True,
    proc_ms: float = 3.0,
) -> dict[str, float]:
    prop = 2 * (distance_km * 1000 / C_LIGHT) * 1000  # 单程×2 hops 近似
    queue = hops * superframe_ms  # 每跳最坏等 1 超帧
    arq_ms = superframe_ms if arq else 0
    total = prop + queue + proc_ms + arq_ms
    return {
        "传播 (双跳)": prop,
        "TDMA 排队": queue,
        "处理/FEC": proc_ms,
        "ARQ (1次)": arq_ms,
        "合计": total,
    }


def run(out_dir: Path | None = None) -> Path:
    setup_plot_style()
    out = out_dir or ensure_out_dir()

    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.2], hspace=0.45)

    ax1 = fig.add_subplot(gs[0, :])
    _draw_superframe(ax1, LANDING_SLOTS, "着陆段超帧 (100 ms) — S-TDMA")

    ax2 = fig.add_subplot(gs[1, :])
    _draw_superframe(ax2, SCIENCE_SLOTS, "探测段超帧 (50 ms) — S-TDMA")

    # E2E 时延对比
    dists = [50, 500, 2600]
    phases = ["着陆段", "探测段"]
    colors_stack = ["#4C72B0", "#55A868", "#DD8452", "#C44E52"]
    keys = ["传播 (双跳)", "TDMA 排队", "处理/FEC", "ARQ (1次)"]

    ax3 = fig.add_subplot(gs[2, 0])
    x = np.arange(len(dists))
    w = 0.35
    for i, phase in enumerate(phases):
        sf = 100 if phase == "着陆段" else 50
        bottoms = np.zeros(len(dists))
        for k, c in zip(keys, colors_stack):
            vals = np.array([e2e_delay_ms(d, sf)[k] for d in dists])
            ax3.bar(x + (i - 0.5) * w, vals, w, bottom=bottoms, label=k if i == 0 else "", color=c, alpha=0.85 if i == 0 else 0.55)
            bottoms += vals
        totals = [e2e_delay_ms(d, sf)["合计"] for d in dists]
        for j, tot in enumerate(totals):
            ax3.text(x[j] + (i - 0.5) * w, tot + 5, f"{tot:.0f}", ha="center", fontsize=8)
    ax3.axhline(1000, color="red", ls="--", label="上限 1 s")
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"{d} km" for d in dists])
    ax3.set_ylabel("E2E 时延 (ms)")
    ax3.set_title("R→L→O 两跳 E2E 时延分解")
    ax3.legend(fontsize=7, loc="upper left")
    ax3.set_ylim(0, 1100)

    ax4 = fig.add_subplot(gs[2, 1])
    labels = [f"{d}km\n{ph}" for d in dists for ph in phases]
    totals = [e2e_delay_ms(d, 100 if ph == "着陆段" else 50)["合计"] for d in dists for ph in phases]
    bars = ax4.bar(range(len(labels)), totals, color=["#C44E52", "#55A868"] * 3)
    ax4.axhline(1000, color="red", ls="--")
    ax4.set_xticks(range(len(labels)))
    ax4.set_xticklabels(labels, fontsize=8)
    ax4.set_ylabel("合计 (ms)")
    ax4.set_title("E2E 最坏时延 vs 课件 1s 约束")
    for b, t in zip(bars, totals):
        ax4.text(b.get_x() + b.get_width() / 2, t + 10, f"{t:.0f}ms", ha="center", fontsize=8)

    fig.suptitle("阶段5：MAC 层 S-TDMA 与端到端时延", fontsize=12)
    path = out / "stage05_mac_e2e_delay.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    p = run()
    print(f"Saved {p}")
