# -*- coding: utf-8
"""阶段6：OCHR 网络拓扑与路由路径时延。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from common import ensure_out_dir, setup_plot_style

# 示例 10 节点：1 O + 2 L + 7 R
NODES = {
    "O": (0, 0),
    "L1": (-2, 1.5),
    "L2": (2, 1.5),
    **{f"R{i}": (-3 + i * 0.9, 3) for i in range(1, 8)},
}
EDGES = [("O", "L1"), ("O", "L2")]
for i in range(1, 5):
    EDGES.append(("L1", f"R{i}"))
for i in range(5, 8):
    EDGES.append(("L2", f"R{i}"))


def run(out_dir: Path | None = None) -> Path:
    setup_plot_style()
    out = out_dir or ensure_out_dir()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 拓扑图
    ax = axes[0]
    for name, (x, y) in NODES.items():
        color = "#C44E52" if name == "O" else ("#DD8452" if name.startswith("L") else "#55A868")
        size = 800 if name == "O" else (500 if name.startswith("L") else 200)
        ax.scatter(x, y, s=size, c=color, zorder=3, edgecolors="k", linewidths=0.5)
        ax.text(x, y - 0.35, name, ha="center", fontsize=9, fontweight="bold" if name == "O" else "normal")
    for a, b in EDGES:
        x1, y1 = NODES[a]
        x2, y2 = NODES[b]
        ax.plot([x1, x2], [y1, y2], "k-", alpha=0.4, zorder=1)
    # 标注 R5→O 路径
    path = ["R5", "L2", "O"]
    for i in range(len(path) - 1):
        x1, y1 = NODES[path[i]]
        x2, y2 = NODES[path[i + 1]]
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#8172B3", lw=2))
    ax.text(0, -2.2, "示例路径 R5 → L2 → O（OCHR 经轨道器中继）", ha="center", fontsize=9, color="#8172B3")
    ax.set_xlim(-4, 4)
    ax.set_ylim(-2.5, 4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(1+N) MANET 拓扑 — 10 节点示例")

    # 路由跳数 / 逻辑时延
    ax = axes[1]
    routes = [
        ("R3→L1", 1, 50),
        ("R3→O", 2, 120),
        ("R6→L2", 1, 50),
        ("R6→O", 2, 120),
        ("L1→O", 1, 60),
        ("L2→O", 1, 60),
    ]
    names = [r[0] for r in routes]
    hops = [r[1] for r in routes]
    delay = [r[2] for r in routes]
    y = np.arange(len(names))
    ax.barh(y, delay, color=["#55A868" if h == 1 else "#8172B3" for h in hops])
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlabel("逻辑传输周期 (ms, 含 1 次超帧排队)")
    ax.axvline(1000, color="r", ls="--", label="1 s 上限")
    for i, (h, d) in enumerate(zip(hops, delay)):
        ax.text(d + 15, i, f"{h} hop", va="center", fontsize=8)
    ax.legend(fontsize=8)
    ax.set_title("OCHR 路由跳数与单业务时延")
    ax.set_xlim(0, 1100)

    fig.suptitle("阶段6：网络层 OCHR 组网与路由", fontsize=12)
    fig.tight_layout()
    path = out / "stage06_network_ochr.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


if __name__ == "__main__":
    p = run()
    print(f"Saved {p}")
