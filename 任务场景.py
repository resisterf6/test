# -*- coding: utf-8
"""阶段0：任务场景 — 着陆段距离闭合与阶段切换。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from common import cn0_db_hz, eb_n0_db, ensure_out_dir, setup_plot_style


def run(out_dir: Path | None = None) -> Path:
    setup_plot_style()
    out = out_dir or ensure_out_dir()

    # 着陆 30 min，距离从 2600 km 指数闭合到 50 km
    t_min = np.linspace(0, 30, 200)
    d_km = 50 + (2600 - 50) * np.exp(-t_min / 8)

    cn0_land = np.array([cn0_db_hz(1.0, -38.0, d, 3.0) for d in d_km])
    eb_land = np.array([eb_n0_db(c, 2000) for c in cn0_land])
    cn0_sci = np.array([cn0_db_hz(33.0, -38.0, d, 2.0) for d in d_km])
    eb_sci = np.array([eb_n0_db(c, 200_000) for c in cn0_sci])

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax = axes[0]
    ax.plot(t_min, d_km, "b-", lw=2)
    ax.axhline(2600, color="gray", ls=":", alpha=0.5)
    ax.axhline(500, color="C3", ls="--", alpha=0.7, label="500 km 测距切换点")
    ax.set_ylabel("轨道器-着陆器距离 (km)")
    ax.set_title("着陆段距离闭合（示意）")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.annotate("着陆确认\n→探测段", xy=(28, 80), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="green"), color="green")

    ax = axes[1]
    ax.plot(t_min, eb_land, "r-", label="着陆段 Eb/N0 @2kbps")
    ax.plot(t_min, eb_sci, "g-", label="工作段 Eb/N0 @200kbps")
    ax.axhline(10, color="gray", ls=":", label="BPSK 参考门限")
    ax.axhline(0, color="k", ls=":", alpha=0.3)
    ax.set_xlabel("着陆任务时间 (min)")
    ax.set_ylabel(r"$E_b/N_0$ (dB)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.suptitle("阶段0：木卫四任务场景 — 距离闭合与链路质量演化", fontsize=12)
    fig.tight_layout()
    path = out / "stage00_mission_profile.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


if __name__ == "__main__":
    p = run()
    print(f"Saved {p}")
