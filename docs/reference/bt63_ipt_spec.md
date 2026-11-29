# bt63_ipt_spec

- 题录：Bluetooth SIG, "Bluetooth Core Specification 6.3 — Inline PCT Transfer (IPT)", 2026（2026-05 发布）
- 链接：https://www.bluetooth.com/bluetooth-core-6-3-technical-overview/
- 置信度：官方规格（IPT 定义、更新率等数字来自检索结果，待按原文核对）

## BibTeX

```bibtex
@misc{bluetooth2026core63,
  title = {Bluetooth Core Specification 6.3, Channel Sounding: Inline PCT Transfer (IPT)},
  howpublished = {Bluetooth SIG},
  year = {2026},
  url = {https://www.bluetooth.com/bluetooth-core-6-3-technical-overview/}
}
```

## 摘要（检索结果转述，摘要级）

IPT = Inline PCT Transfer。PCT（Phase Correction Term）是 CS PBR 中 reflector 对每个 tone 的相位测量。传统流程里 reflector 要把完整复 I/Q PCT 经 HCI/RAS 传回，initiator 在数字域做 LO 偏移抵消；IPT 把 LO 偏移抵消移到 reflector 的模拟前端（对出射 tone 直接施加相位校正），initiator 直接收到「干净相位」，reflector 的 PCT 上报简化为只报幅度。好处：去掉 RAS 中继、更低延迟、更高更新率（约 3 → 15+ 次/秒），但 IPT 只覆盖 PBR，RTT 仍走 RAS 中继。iOS 27 已要求附件支持 IPT。

## 与项目的相关性

- 对应：第四篇的核心信号源。你第三篇的「跳过 ranging service 只取单侧幅值」策略，被 IPT 官化且还保住了相干相位。
- 可借鉴：IPT 的干净相位 = 可直接做步进频 IFFT → range-Doppler，这是你 `ipt_range_time_movement.py` 的物理依据。
- 不适用/差异：IPT 只覆盖 PBR（无 RTT），且更新率上限约 15 Hz 量级，动作感知必须按这个速率约束设计。
