# -*- coding: utf-8 -*-
"""木卫四轨道器-着陆器链路预算（可行性校核 + 可视化）。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

K_BOLTZ_DB = -228.599  # dBW/(K·Hz)
OUT_DIR = Path(__file__).resolve().parent / "output"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


@dataclass
class LinkScenario:
    name: str
    distance_km: float
    eirp_dbw: float
    gt_db_k: float
    freq_mhz: float
    data_rate_bps: float
    impl_loss_db: float = 3.0


def fspl_db(distance_km: float, freq_mhz: float) -> float:
    return 32.44 + 20 * math.log10(distance_km) + 20 * math.log10(freq_mhz)


def cn0_db_hz(scenario: LinkScenario) -> float:
    l_fs = fspl_db(scenario.distance_km, scenario.freq_mhz)
    return scenario.eirp_dbw - l_fs + scenario.gt_db_k - K_BOLTZ_DB - scenario.impl_loss_db


def eb_n0_db(cn0: float, data_rate_bps: float) -> float:
    return cn0 - 10 * math.log10(data_rate_bps)


def sweep_cn0(
    name: str,
    eirp: float,
    gt: float,
    loss: float,
    freq_mhz: float,
    distances_km: np.ndarray,
) -> np.ndarray:
    return np.array(
        [
            cn0_db_hz(
                LinkScenario(name, float(d), eirp, gt, freq_mhz, 0, loss)
            )
            for d in distances_km
        ]
    )


def sweep_ebn0(
    eirp: float,
    gt: float,
    loss: float,
    freq_mhz: float,
    rate_bps: float,
    distances_km: np.ndarray,
) -> np.ndarray:
    cn0s = sweep_cn0("", eirp, gt, loss, freq_mhz, distances_km)
    return np.array([eb_n0_db(c, rate_bps) for c in cn0s])


def plot_link_budget(freq_mhz: float = 2200.0, filename: str = "stage01_link_budget.png") -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = np.linspace(50, 2600, 200)

    cn0_land_dl = sweep_cn0("着陆下行", 1.0, -38.0, 3.0, freq_mhz, d)
    cn0_land_ul = sweep_cn0("着陆上行", 0.5, -38.0, 3.0, freq_mhz, d)
    cn0_work_dl = sweep_cn0("工作下行", 33.0, -38.0, 2.0, freq_mhz, d)
    cn0_work_ul = sweep_cn0("工作上行", 0.5, -6.0, 2.0, freq_mhz, d)

    eb_land_2k = sweep_ebn0(1.0, -38.0, 3.0, freq_mhz, 2000, d)
    eb_land_10k = sweep_ebn0(1.0, -38.0, 3.0, freq_mhz, 10000, d)
    eb_work_200k = sweep_ebn0(33.0, -38.0, 2.0, freq_mhz, 200_000, d)
    eb_work_1m = sweep_ebn0(33.0, -38.0, 2.0, freq_mhz, 1_000_000, d)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.plot(d, cn0_land_dl, label="着陆段·轨→着陆器")
    ax.plot(d, cn0_land_ul, "--", label="着陆段·着陆器→轨")
    ax.plot(d, cn0_work_dl, label="工作段·轨→着陆器")
    ax.plot(d, cn0_work_ul, "--", label="工作段·着陆器→轨")
    ax.set_xlabel("距离 (km)")
    ax.set_ylabel(r"$C/N_0$ (dB-Hz)")
    ax.set_title(f"载噪比密度 vs 距离 (@ {freq_mhz:.0f} MHz)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    for x_mark in (50, 500, 2600):
        ax.axvline(x_mark, color="gray", ls=":", alpha=0.4)

    ax = axes[1]
    ax.plot(d, eb_land_2k, label="着陆段 @ 2 kbps")
    ax.plot(d, eb_land_10k, "--", label="着陆段 @ 10 kbps")
    ax.plot(d, eb_work_200k, label="工作段 @ 200 kbps")
    ax.plot(d, eb_work_1m, "--", label="工作段 @ 1 Mbps")
    ax.axhline(10, color="C3", ls=":", alpha=0.7, label="BPSK 参考门限 ~10 dB")
    ax.axhline(0, color="k", ls=":", alpha=0.4)
    ax.set_xlabel("距离 (km)")
    ax.set_ylabel(r"$E_b/N_0$ (dB)")
    ax.set_title(r"比特信噪比 vs 距离")
    ax.set_ylim(-20, 45)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="lower left")
    for x_mark in (50, 500, 2600):
        ax.axvline(x_mark, color="gray", ls=":", alpha=0.4)

    fig.suptitle("木卫四轨道器-着陆器链路预算（FSPL + 课件 EIRP/G/T）", fontsize=11)
    fig.tight_layout()
    out = OUT_DIR / filename
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def print_tables(freq: float = 2200.0) -> None:
    distances = [50, 500, 2600]
    landing_dl = LinkScenario("着陆段-下行(轨→着陆器)", 0, 1.0, -38.0, freq, 0, 3.0)
    landing_ul = LinkScenario("着陆段-上行(着陆器→轨)", 0, 0.5, -38.0, freq, 0, 3.0)
    work_dl = LinkScenario("工作段-下行(轨→着陆器)", 0, 33.0, -38.0, freq, 0, 2.0)
    work_ul = LinkScenario("工作段-上行(着陆器→轨)", 0, 0.5, -6.0, freq, 0, 2.0)
    landing_rates = [200, 2000, 10000]
    work_rates = [50_000, 200_000, 1_000_000]

    print("=" * 72)
    print("链路预算 — 自由空间 + 实现损耗 (参考 course-design-source 边界)")
    print(f"载频: {freq} MHz (S-band 近程代表值)")
    print("=" * 72)

    for dist in distances:
        print(f"\n--- 距离 {dist} km | FSPL = {fspl_db(dist, freq):.1f} dB ---")
        for base in (landing_dl, landing_ul, work_dl, work_ul):
            sc = LinkScenario(
                base.name, dist, base.eirp_dbw, base.gt_db_k,
                base.freq_mhz, base.data_rate_bps, base.impl_loss_db,
            )
            cn0 = cn0_db_hz(sc)
            rates = landing_rates if "着陆" in sc.name else work_rates
            print(f"{sc.name}: EIRP={sc.eirp_dbw} dBW, G/T={sc.gt_db_k} dB/K -> C/N0={cn0:.1f} dB-Hz")
            for rb in rates:
                eb = eb_n0_db(cn0, rb)
                print(f"    Rb={rb/1000:>8.1f} kbps -> Eb/N0={eb:>6.1f} dB")


def run(out_dir: Path | None = None, verbose: bool = False) -> Path:
    if verbose:
        print_tables()
    if out_dir:
        global OUT_DIR
        old = OUT_DIR
        OUT_DIR = out_dir
        try:
            return plot_link_budget(filename="stage01_link_budget.png")
        finally:
            OUT_DIR = old
    return plot_link_budget(filename="stage01_link_budget.png")


def main() -> None:
    print_tables()
    path = run(verbose=False)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
