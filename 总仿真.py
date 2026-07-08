# -*- coding: utf-8 -*-
"""木卫四 MANET 协议栈 — 全流程仿真编排器。

按设计文档顺序执行阶段 0–7，生成可视化。

用法:
    cd sim
    python run_full_simulation.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent
OUT_DIR = SIM_DIR / "output"

# 确保 sim 目录在 import 路径
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from common import ensure_out_dir, setup_plot_style  # noqa: E402

import link_budget  # noqa: E402
import phy_symbol_timing_sync as phy_sync  # noqa: E402
import ranging_twr_doppler as ranging  # noqa: E402
import stage_link_fec  # noqa: E402
import stage_mac  # noqa: E402
import stage_mission  # noqa: E402
import stage_network  # noqa: E402
import stage_science  # noqa: E402

STAGES = [
    ("0", "任务场景", stage_mission.run, "stage00_mission_profile.png"),
    ("1", "链路预算", link_budget.run, "stage01_link_budget.png"),
    ("2", "物理层同步", phy_sync.run, "stage02_phy_sync.png"),
    ("3", "测距测速", ranging.run, "stage03_ranging.png"),
    ("4", "链路层 LDPC", stage_link_fec.run, "stage04_link_ldpc_ber.png"),
    ("5", "MAC / E2E 时延", stage_mac.run, "stage05_mac_e2e_delay.png"),
    ("6", "网络层 OCHR", stage_network.run, "stage06_network_ochr.png"),
    ("7", "探测有效性", stage_science.run, "stage07_science_acm.png"),
]


def main() -> None:
    setup_plot_style()
    out = ensure_out_dir()
    print("=" * 60)
    print("木卫四 MANET 协议栈 — 全流程仿真")
    print("=" * 60)

    t0 = time.perf_counter()
    paths: list[Path] = []

    for sid, title, fn, expected in STAGES:
        print(f"\n[阶段 {sid}] {title} ...", flush=True)
        result = fn(out)
        if isinstance(result, dict):
            path = result["path"]
        else:
            path = result
        paths.append(path)
        ok = "OK" if path.exists() else "MISSING"
        print(f"  -> {path.name} [{ok}]")

    elapsed = time.perf_counter() - t0

    print("\n" + "=" * 60)
    print(f"完成。共 {len(paths)} 张图，耗时 {elapsed:.1f} s")
    print(f"输出目录: {out}")
    print("=" * 60)


if __name__ == "__main__":
    main()
