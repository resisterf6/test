# 木卫四 MANET 协议栈仿真

## 一键全流程

```bash
cd sim
python run_full_simulation.py
```

执行阶段 0–7，在 `output/` 生成 8 张图，并自动写入 `docs/simulation-summary.md`。

## 阶段一览


| 阶段  | 脚本                          | 输出图                           | 内容                |
| --- | --------------------------- | ----------------------------- | ----------------- |
| 0   | `stage_mission.py`          | `stage00_mission_profile.png` | 着陆距离闭合与链路演化       |
| 1   | `link_budget.py`            | `stage01_link_budget.png`     | FSPL 链路预算         |
| 2   | `phy_symbol_timing_sync.py` | `stage02_phy_sync.png`        | 符号定时同步            |
| 3   | `ranging_twr_doppler.py`    | `stage03_ranging.png`         | TWR 测距 + 多普勒测速    |
| 4   | `stage_link_fec.py`         | `stage04_link_ldpc_ber.png`   | LDPC 编码增益 / BER   |
| 5   | `stage_mac.py`              | `stage05_mac_e2e_delay.png`   | S-TDMA 超帧与 E2E 时延 |
| 6   | `stage_network.py`          | `stage06_network_ochr.png`    | OCHR 拓扑与路由        |
| 7   | `stage_science.py`          | `stage07_science_acm.png`     | ACM 吞吐与交付率        |


各阶段也可单独运行，例如 `python stage_mac.py`。

## 依赖

参数配置：`config/link.yaml`  
设计文档：`docs/phase1-research-requirements-physical-layer.md`、`docs/phase2-link-network-layer.md`  
总结报告：`docs/simulation-summary.docx`（Word 图文报告，由全流程脚本生成）  
索引页：`docs/simulation-summary.md`