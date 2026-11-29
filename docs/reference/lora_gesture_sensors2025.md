# lora_gesture_sensors2025

- 题录：Zhang and Zhao, "Gesture Recognition Achieved by Utilizing LoRa Signals and Deep Learning", Sensors, 25(5):1446, 2025
- DOI：10.3390/s25051446
- 链接：https://pubmed.ncbi.nlm.nih.gov/40096281/
- 置信度：摘要级（作者全名待核）

## BibTeX

```bibtex
@article{zhang2025loragesture,
  author = {Zhang, \ldots{} and Zhao, \ldots{}}, % 作者待核
  title = {Gesture Recognition Achieved by Utilizing LoRa Signals and Deep Learning},
  journal = {Sensors},
  volume = {25},
  number = {5},
  pages = {1446},
  year = {2025},
  doi = {10.3390/s25051446}
}
```

## 摘要（检索结果转述，摘要级）

用改进的 SS-ResNet50（残差 + 动态卷积）对 LoRa 信号做手势识别，6 个手势 >95% 准确率，强跨场景/跨设备鲁棒性。

## 与项目的相关性

- 对应：贡献模板 1（first-in-domain）+ 5（新表征），是「早期领域怎么写一篇手势识别算法论文」的正面范例。
- 可借鉴：以「某种新信号 + 一个可泛化的特征表示 + 简单强网络」组文，而非堆 SOTA 架构。
- 不适用/差异：LoRa 的优势是长距离/NLoS，你 IPT 的优势是干净相位 + range-Doppler；两者问题不同。
