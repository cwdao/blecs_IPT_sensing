# kth_bluetooth_inertial

- 题录："A Bluetooth-Inertial Sensing System for Motion Pattern Discrimination and Side-of-Door Inference", KTH Royal Institute of Technology 硕士论文, 2026
- 链接：https://kth.diva-portal.org/smash/get/diva2:2112175/FULLTEXT01.pdf
- 置信度：摘要级（作者待核）

## BibTeX

```bibtex
@mastersthesis{kth2026bluetoothinertial,
  author = {\ldots{}}, % 作者待核
  title = {A Bluetooth-Inertial Sensing System for Motion Pattern Discrimination and Side-of-Door Inference},
  school = {KTH Royal Institute of Technology},
  year = {2026},
  url = {https://kth.diva-portal.org/smash/get/diva2:2112175/FULLTEXT01.pdf}
}
```

## 摘要（检索结果转述，摘要级）

融合 PBR 距离、RSSI 与 6 轴 IMU 做运动模式判别（靠近/远离/经过）与门侧推断；用 RSSI 与 PBR 距离的「差」作为身体遮挡的指示，模糊推理系统，门侧推断 88% 每时刻准确率。

## 与项目的相关性

- 对应：BLE CS 用于运动判别（与你第四篇同属「CS 做运动」，但它是设备相对运动、你的是设备无关动作）。
- 可借鉴：把「多源测量不一致」当特征（RSSI vs PBR 差），思路可类比到你「幅度 vs 相位 vs Doppler」的交叉。
- 不适用/差异：依赖 IMU + 相对测距，不是纯 CS 的设备无关动作识别，也没有 range-Doppler。
