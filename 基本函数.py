# -*- coding: utf-8 -*-
"""仿真公共配置与绘图样式。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import yaml

SIM_DIR = Path(__file__).resolve().parent
OUT_DIR = SIM_DIR / "output"
CONFIG_PATH = SIM_DIR / "config" / "link.yaml"

C_LIGHT = 299_792_458.0
K_BOLTZ_DB = -228.599
FREQ_MHZ = 2200.0


def setup_plot_style() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 100


def load_config() -> dict:
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


def ensure_out_dir() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUT_DIR


def fspl_db(distance_km: float, freq_mhz: float = FREQ_MHZ) -> float:
    import math
    return 32.44 + 20 * math.log10(distance_km) + 20 * math.log10(freq_mhz)


def cn0_db_hz(eirp_dbw: float, gt_db_k: float, distance_km: float, loss_db: float) -> float:
    return eirp_dbw - fspl_db(distance_km) + gt_db_k - K_BOLTZ_DB - loss_db


def eb_n0_db(cn0: float, rate_bps: float) -> float:
    import math
    return cn0 - 10 * math.log10(rate_bps)
