# hkust_ble_cs_device_free

- 题录：Wang, Cao, Gong, Chang, "Exploration of Device-Free Sensing Ability Based on Bluetooth 6.0 Channel Sounding", ACM UbiComp/ISWC '25 Companion, 2025
- DOI：10.1145/3714394.3754369
- 置信度：摘要级（作者列表待核）

## BibTeX

```bibtex
@inproceedings{wang2025exploration,
  author = {Wang, \ldots{} and Cao, \ldots{} and Gong, \ldots{} and Chang, \ldots{}}, % 作者待核
  title = {Exploration of Device-Free Sensing Ability Based on Bluetooth 6.0 Channel Sounding},
  booktitle = {Companion Proceedings of the 2025 ACM International Joint Conference on Pervasive and Ubiquitous Computing (UbiComp/ISWC '25 Companion)},
  year = {2025},
  doi = {10.1145/3714394.3754369},
  note = {本项目作者自己的第一篇工作（Exploration）}
}
```

## 摘要（检索结果转述，摘要级）

用两块 nRF54L15 实现 Bluetooth 6.0 Channel Sounding（72 channel、1 MHz 宽度、PBR），提取双向相位差（I/Q）并做相位解缠，用相位斜率测距。论证 CS 提供类似 WiFi CSI 的相位/幅度信息，人体运动改变多径从而产生可测的幅/相变化，把 BLE CS 定位为比 WiFi CSI 更低成本、更易部署的设备无关感知手段。

## 与项目的相关性

- 对应：本项目的物理基础（PCT 向量乘法抵消 LO 漂移、三种变量、remote/local 对等），与第一/三篇同源。
- 可借鉴：无（是自己的工作）。
- 差异/定位：它做的是标准 CS PBR 的设备无关活动感知，**没有**用 IPT（Core 6.3）做步进频 range-Doppler 动作识别。第四篇的空白就在这里。
