# bleselect_aoa_gesture

- 题录：Zhang, Tengxiang and Lan, Zitong and Xu, Chenren and Li, Yanrong and Chen, Yiqiang, "BLEselect: Gestural IoT Device Selection via Bluetooth Angle of Arrival Estimation from Smart Glasses", Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies (IMWUT), 6(4), 2022 (UbiComp)
- DOI：10.1145/3569482
- 置信度：摘要级（数字来自检索摘要）

## BibTeX

```bibtex
@article{zhang2022bleselect,
  author = {Zhang, Tengxiang and Lan, Zitong and Xu, Chenren and Li, Yanrong and Chen, Yiqiang},
  title = {BLEselect: Gestural IoT Device Selection via Bluetooth Angle of Arrival Estimation from Smart Glasses},
  journal = {Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies},
  volume = {6},
  number = {4},
  year = {2022},
  doi = {10.1145/3569482}
}
```

## 摘要（检索结果转述，摘要级）

用蓝牙 5.1 的 AoA（Direction Finding / CTE），在智能眼镜上装紧凑天线阵列估计 IoT 设备的到达角，用三个手势（点头 / 指向 / 画圈）选择**不改造的** BLE 5.1 设备；3 m 内选择准确率 >90%，22 人用户研究 96.7%。卖点：准确、自然、低功耗、隐私保护（无摄像头）、轻量实时 ML。

## 与项目的相关性

- 对应：贡献模板 1（first-in-domain）+「标准化测量 + 零改造 + 隐私 + 低成本」的叙事套路，是你第四篇贡献 framing 的直接范本。
- 可借鉴：贡献讲法是「用**标准化的**蓝牙方向测量在**存量设备**上实现手势交互」，而非「精度超过 WiFi」；你对应换成「用标准化的 IPT 相位在存量蓝牙设备上实现动作识别」。
- 不适用/差异：它用 5.1 AoA（方向），你用 6.3 IPT（相位 → range-Doppler）；它是交互选择任务，你是动作分类。
