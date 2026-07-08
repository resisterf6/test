# -*- coding: utf-8 -*-
"""阶段4：链路层 LDPC + 调制误码性能（基于链路预算 Eb/N0）。

仿真思路（简化解析模型，非比特级 LDPC 译码仿真）：
  1. 用链路预算公式，按距离 d 计算 Eb/N0（dB）；
  2. 用 AWGN 信道下的闭式 BER 公式，得到「未编码」误码率；
  3. 把 LDPC 的纠错能力等效为 Eb/N0 上的「编码增益」(dB)，
     即：BER_LDPC ≈ BER_raw(Eb/N0 + G_coding)；
  4. 对比编码前/后 BER 随距离的变化，检验是否满足 BER≈1e-5 目标。

对应设计文档：docs/phase2-link-network-layer.md §2（LDPC 选型）
  - 着陆段：BPSK + LDPC 1/2
  - 探测段：QPSK + LDPC 3/4（默认）/ 7/8（高 SNR ACM）
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erfc

from common import OUT_DIR, cn0_db_hz, eb_n0_db, ensure_out_dir, setup_plot_style

# ---------------------------------------------------------------------------
# LDPC 编码增益查表（工程近似值，单位 dB）
# ---------------------------------------------------------------------------
# 含义：在目标误码率 BER≈1e-5 时，LDPC 相对「相同调制、未编码」所需的
#       Eb/N0 改善量。例如 BPSK_1/2 增益 5.5 dB 表示：
#         未编码 BPSK 要 BER=1e-5 需 Eb/N0≈9.6 dB；
#         加 LDPC 1/2 后只需 Eb/N0≈4.1 dB 即可达到同等 BER。
#
# 注意：这是从 CCSDS / DVB-S2 等标准 LDPC 性能曲线拟合的经验值，
#       本脚本不做逐比特编码/译码蒙特卡洛，而是用「平移 Eb/N0 曲线」
#       快速评估全距离链路是否可行。
LDPC_GAIN = {
    "BPSK_1/2": 5.5,   # 着陆段：强纠错，码率 1/2
    "QPSK_3/4": 4.0,   # 探测段默认：码率 3/4，兼顾吞吐与纠错
    "QPSK_7/8": 2.5,   # 探测段高 SNR ACM 档（本脚本主图用 3/4）
}


def ber_bpsk(eb_n0_db: np.ndarray) -> np.ndarray:
    """AWGN 信道下 BPSK 的理论误码率（未编码）。

    公式：BER = 0.5 · erfc(√(Eb/N0))
    其中 Eb/N0 为线性信噪比（非 dB），erfc 为互补误差函数。

    参数 eb_n0_db：比特信噪比数组，单位 dB
    返回：与输入同形状的 BER 数组
    """
    snr = 10 ** (eb_n0_db / 10)  # dB → 线性
    return 0.5 * erfc(np.sqrt(np.maximum(snr, 1e-12)))


def ber_qpsk(eb_n0_db: np.ndarray) -> np.ndarray:
    """AWGN 信道下 Gray 编码 QPSK 的理论误码率（未编码）。

    公式：BER ≈ erfc(√(Eb/N0)) · (1 - 0.25·erfc(√(Eb/N0)))
    QPSK 每符号 2 bit，Eb/N0 仍按「每比特能量」定义。

    参数/返回同 ber_bpsk。
    """
    snr = 10 ** (eb_n0_db / 10)
    return erfc(np.sqrt(np.maximum(snr, 1e-12))) * (
        1 - 0.25 * erfc(np.sqrt(np.maximum(snr, 1e-12)))
    )


def run(out_dir: Path | None = None) -> Path:
    setup_plot_style()
    out = out_dir or ensure_out_dir()

    # 距离采样：50 km（近距）～ 2600 km（课件最远边界），100 个点
    d = np.linspace(50, 2600, 100)

    # --- 着陆段 Eb/N0 ---
    # cn0_db_hz(EIRP, G/T, 距离, 实现损耗) → C/N0 (dB-Hz)
    #   EIRP=1 dBW（课件着陆段下限），G/T=-38 dB/K（轨道器接收）
    # eb_n0_db(C/N0, 信息速率) → Eb/N0 (dB)
    #   信息速率 2000 bps = 2 kbps（BPSK 4 ksym/s × LDPC 1/2）
    eb_land = np.array([
        eb_n0_db(cn0_db_hz(1.0, -38.0, x, 3.0), 2000) for x in d
    ])

    # --- 探测段 Eb/N0 ---
    # EIRP=33 dBW（工作段下行），G/T=-38 dB/K，速率 200 kbps
    eb_sci = np.array([
        eb_n0_db(cn0_db_hz(33.0, -38.0, x, 2.0), 200_000) for x in d
    ])

    # 未编码 BER：直接用链路预算得到的 Eb/N0 代入闭式公式
    ber_land_raw = ber_bpsk(eb_land)
    ber_sci_raw = ber_qpsk(eb_sci)

    # LDPC 编码后 BER：等效为 Eb/N0 加上编码增益 (dB)
    # 物理含义：LDPC 译码器能从噪声中「找回」若干 dB 的等效信噪比
    ber_land_ldpc = ber_bpsk(eb_land + LDPC_GAIN["BPSK_1/2"])
    ber_sci_ldpc = ber_qpsk(eb_sci + LDPC_GAIN["QPSK_3/4"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # 左图：着陆段 — 距离越远 Eb/N0 越低，BER 上升
    ax = axes[0]
    ax.semilogy(d, np.maximum(ber_land_raw, 1e-8), "r--", label="BPSK 未编码")
    ax.semilogy(d, np.maximum(ber_land_ldpc, 1e-8), "b-", label="BPSK + LDPC 1/2")
    ax.axhline(1e-5, color="gray", ls=":", label="目标 BER≈1e-5")
    ax.set_xlabel("距离 (km)")
    ax.set_ylabel("BER")
    ax.set_title("着陆段 @ 2 kbps")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    ax.set_ylim(1e-7, 1)  # 对数纵轴，下限 1e-8 避免 log(0)

    # 右图：探测段 — QPSK 未编码 vs QPSK+LDPC 3/4
    ax = axes[1]
    ax.semilogy(d, np.maximum(ber_sci_raw, 1e-8), "r--", label="QPSK 未编码")
    ax.semilogy(d, np.maximum(ber_sci_ldpc, 1e-8), "g-", label="QPSK + LDPC 3/4")
    ax.axhline(1e-5, color="gray", ls=":")
    ax.set_xlabel("距离 (km)")
    ax.set_ylabel("BER")
    ax.set_title("探测段 @ 200 kbps")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    ax.set_ylim(1e-7, 1)

    fig.suptitle("阶段4：链路层 LDPC 编码增益（Eb/N0 来自链路预算）", fontsize=11)
    fig.tight_layout()
    path = out / "stage04_link_ldpc_ber.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


if __name__ == "__main__":
    p = run()
    print(f"Saved {p}")
