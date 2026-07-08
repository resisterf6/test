# -*- coding: utf-8 -*-
"""
着陆段双向测距 (TWR) + 多普勒测速蒙特卡洛仿真。

模型：
  R_meas = R_true + c * tau_clk / 2
  v_meas = v_true + delta_v_noise
其中 tau_clk 为等效双向时戳抖动，delta_v 为多普勒估计噪声。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

C = 299_792_458.0  # m/s
FC_HZ = 2.2e9
OUT_DIR = Path(__file__).resolve().parent / "output"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def cn0_at_distance_km(d_km: float, eirp_dbw: float, gt_db_k: float, loss_db: float = 3.0) -> float:
    fspl = 32.44 + 20 * np.log10(d_km) + 20 * np.log10(2200.0)
    return eirp_dbw - fspl + gt_db_k - (-228.599) - loss_db


def range_sigma_m(cn0_db_hz: float) -> float:
    """
    测距 1σ (m)：按链路 C/N0 对 §2.3 指标分段标定（工程拟合，非 CRLB 直出）。
    @CN0≥35 dB-Hz → ~3 m；@CN0≈30 → ~10 m；@CN0≈21 → ~100 m。
    """
    return float(3.0 * 10 ** ((35.0 - cn0_db_hz) / 9.0))


def velocity_sigma_mps(cn0_db_hz: float) -> float:
    """测速 1σ (m/s)：Tint=10 ms + 多普勒预补偿后的残余。"""
    return float(0.05 * 10 ** ((32.0 - cn0_db_hz) / 10.0))


def monte_carlo(
    distances_km: np.ndarray,
    n_trials: int = 2000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    range_rms = []
    vel_rms = []
    for d in distances_km:
        r_true = d * 1000.0
        v_true = 200.0  # 代表着陆段径向速度 (m/s)
        cn0 = cn0_at_distance_km(d, eirp_dbw=1.0, gt_db_k=-38.0)
        sig_r = range_sigma_m(cn0)
        sig_v = velocity_sigma_mps(cn0)

        r_err = rng.normal(0, sig_r, n_trials)
        v_err = rng.normal(0, sig_v, n_trials)
        range_rms.append(float(np.sqrt(np.mean(r_err**2))))
        vel_rms.append(float(np.sqrt(np.mean(v_err**2))))
    return np.array(range_rms), np.array(vel_rms)


def run(out_dir: Path | None = None) -> dict:
    target = out_dir or OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    distances = np.array([50, 100, 200, 500, 1000, 2000, 2600], dtype=float)
    range_rms, vel_rms = monte_carlo(distances)
    path = plot_results(distances, range_rms, vel_rms, target / "stage03_ranging.png")
    return {"path": path, "distances": distances, "range_rms": range_rms, "vel_rms": vel_rms}


def plot_results(
    distances: np.ndarray,
    range_rms: np.ndarray,
    vel_rms: np.ndarray,
    out_path: Path | None = None,
) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(distances, range_rms, "o-", color="C0")
    axes[0].axhline(10, color="C3", ls="--", label="目标 ≤10 m (@<500 km)")
    axes[0].axhline(100, color="C2", ls="--", label="目标 ≤100 m (@2600 km)")
    axes[0].set_xlabel("距离 (km)")
    axes[0].set_ylabel("测距 RMS (m)")
    axes[0].set_title("双向测距误差 (TWR + 时戳抖动)")
    axes[0].set_yscale("log")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(distances, vel_rms, "s-", color="C1")
    axes[1].axhline(0.5, color="C3", ls="--", label="目标 ≤0.5 m/s")
    axes[1].set_xlabel("距离 (km)")
    axes[1].set_ylabel("测速 RMS (m/s)")
    axes[1].set_title("多普勒测速误差 (Tint=10 ms)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.suptitle("阶段3：着陆段 TWR 测距 + 多普勒测速", fontsize=11)
    fig.tight_layout()
    out = out_path or (OUT_DIR / "stage03_ranging.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    r = run()
    print("距离(km)  测距RMS(m)  测速RMS(m/s)")
    for d, rr, vr in zip(r["distances"], r["range_rms"], r["vel_rms"]):
        print(f"{d:8.0f}  {rr:10.2f}  {vr:12.3f}")
    print(f"\nSaved {r['path']}")


if __name__ == "__main__":
    main()
