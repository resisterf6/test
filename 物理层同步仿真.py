# -*- coding: utf-8 -*-
"""
符号定时同步仿真（结课物理层同步专题）。

1) 定时误差敏感性：在匹配滤波后偏移采样起点，观察 BER 恶化（说明同步必要性）。
2) 前导粗同步：用前导波形匹配滤波模板对接收信号互相关，估计帧起点。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path(__file__).resolve().parent / "output"


def design_rrc(rolloff: float, span: int, sps: int) -> np.ndarray:
    n = span * sps
    t = np.arange(-n / 2, n / 2 + 1) / sps
    h = np.sinc(t) * np.cos(np.pi * rolloff * t) / (1 - (2 * rolloff * t) ** 2 + 1e-12)
    h /= np.sqrt(np.sum(h**2))
    return h


def transmit(bits: np.ndarray, sps: int, rrc: np.ndarray) -> tuple[np.ndarray, int]:
    syms = 2 * bits.astype(float) - 1
    up = np.zeros(len(syms) * sps)
    up[::sps] = syms
    tx = signal.convolve(up, rrc, mode="full")
    return tx, len(rrc) - 1


def add_noise(tx: np.ndarray, eb_n0_db: float) -> np.ndarray:
    n0 = 1.0 / (10 ** (eb_n0_db / 10))
    return tx + np.sqrt(n0 / 2) * np.random.randn(len(tx))


def matched_filter(rx: np.ndarray, rrc: np.ndarray) -> np.ndarray:
    return signal.convolve(rx, rrc[::-1], mode="full")


def demod_bits(mf: np.ndarray, start: int, sps: int, n_bits: int) -> np.ndarray:
    idx = start + np.arange(n_bits) * sps
    idx = idx[idx < len(mf)]
    return (mf[idx] > 0).astype(int)


def ber(tx_bits: np.ndarray, rx_bits: np.ndarray) -> float:
    n = min(len(tx_bits), len(rx_bits))
    return float(np.mean(tx_bits[:n] != rx_bits[:n])) if n else 1.0


def simulate_link(
    timing_offset_samps: int,
    sample_shift: int,
    eb_n0_db: float,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    sps, span = 8, 6
    rrc = design_rrc(0.35, span, sps)
    n_pre, n_pay = 64, 2000
    pre = rng.integers(0, 2, n_pre)
    pay = rng.integers(0, 2, n_pay)
    bits = np.concatenate([pre, pay])

    tx, tx_delay = transmit(bits, sps, rrc)
    rx = np.concatenate([np.zeros(timing_offset_samps), tx])
    rx = add_noise(rx, eb_n0_db)
    mf = matched_filter(rx, rrc)

    true_start = tx_delay + timing_offset_samps
    actual_start = true_start + sample_shift

    # 前导模板粗同步：在 MF 输出前半段搜索（模拟捕获窗口）
    tx_pre, _ = transmit(pre, sps, rrc)
    ref_mf = matched_filter(tx_pre, rrc)
    corr = signal.correlate(mf, ref_mf, mode="valid")
    capture = min(len(corr), len(tx) + len(ref_mf))
    peak_idx = int(np.argmax(np.abs(corr[:capture])))
    # 互相关峰索引 + 匹配滤波群时延 ≈ 最佳采样起点
    coarse_start = peak_idx + tx_delay

    return {
        "bits": bits,
        "mf": mf,
        "corr": np.abs(corr[:800]),
        "true_start": true_start,
        "coarse_start": coarse_start,
        "actual_start": actual_start,
        "ber": ber(bits, demod_bits(mf, actual_start, sps, len(bits))),
        "ber_synced": ber(bits, demod_bits(mf, coarse_start, sps, len(bits))),
        "ber_ideal": ber(bits, demod_bits(mf, true_start, sps, len(bits))),
        "timing_offset": timing_offset_samps,
        "sample_shift": sample_shift,
    }


def run(out_dir: Path | None = None) -> dict:
    target = out_dir or OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    eb_n0 = 10.0
    channel_offset = 4

    shifts = np.arange(-3, 4) * 2
    bers_shift = [simulate_link(channel_offset, int(d), eb_n0, 10 + i)["ber"] for i, d in enumerate(shifts)]
    demo = simulate_link(channel_offset, 0, eb_n0, 99)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].plot(demo["corr"])
    axes[0].axvline(demo["coarse_start"], color="C1", ls="--", label=f"粗同步={demo['coarse_start']}")
    axes[0].axvline(demo["true_start"], color="C2", ls=":", label=f"理想={demo['true_start']}")
    axes[0].set_title("前导匹配滤波互相关")
    axes[0].set_xlabel("索引")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].semilogy(shifts, np.maximum(bers_shift, 1e-6), "o-", color="C0")
    axes[1].axvline(0, color="gray", ls=":", alpha=0.6)
    axes[1].set_xlabel("相对理想起点的采样偏移")
    axes[1].set_ylabel("BER")
    axes[1].set_title(f"定时误差敏感性 (Eb/N0={eb_n0} dB)")
    axes[1].grid(which="both", alpha=0.3)

    no_sync = simulate_link(channel_offset, 2 * 8, eb_n0, 100)
    labels = ["无同步(~1符号偏)", "粗同步", "理想定时"]
    vals = [max(no_sync["ber"], 1e-6), max(demo["ber_synced"], 1e-6), max(demo["ber_ideal"], 1e-6)]
    axes[2].bar(labels, vals, color=["C1", "C2", "C3"])
    axes[2].set_yscale("log")
    axes[2].set_title(f"同步前/后 (偏移={channel_offset} samp)")
    axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle("阶段2：物理层符号定时同步", fontsize=11)
    fig.tight_layout()
    out_path = target / "stage02_phy_sync.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return {"path": out_path, "demo": demo}


def main() -> None:
    r = run()
    print(f"Saved {r['path']}")
    d = r["demo"]
    print(
        f"ideal_start={d['true_start']}, coarse={d['coarse_start']}, "
        f"BER_synced={d['ber_synced']:.3e}, BER_ideal={d['ber_ideal']:.3e}"
    )


if __name__ == "__main__":
    main()
