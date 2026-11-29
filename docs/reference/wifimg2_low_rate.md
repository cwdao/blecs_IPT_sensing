# wifimg2_low_rate

- 题录："Pushing the Limits of WiFi Sensing With Low Transmission Rates (WiImg2.0)", IEEE Transactions on Mobile Computing, 2024
- 链接：检索结果（作者/卷/页待核）
- 置信度：摘要级（数字来自检索摘要）

## BibTeX

```bibtex
@article{wifimg2_2024,
  title = {Pushing the Limits of {WiFi} Sensing With Low Transmission Rates ({WiImg2.0})},
  journal = {IEEE Transactions on Mobile Computing},
  year = {2024},
  note = {作者/卷/页待核}
}
```

## 摘要（检索结果转述，摘要级）

用 GAN 做 CSI 图像修补，使 WiFi 感知在低包率下可用；25 包/秒时手势识别 86.7%、日常活动 96.4%，而 SOTA baseline 分别只有 59.1% / 65.9%。

## 与项目的相关性

- 对应：贡献模板 2「速率受限下的感知」，直接对齐你「CS 速率有限」的洞察。
- 可借鉴：把「低速率」当成显式约束、报告精度-速率曲线，而非默认高采样。
- 不适用/差异：它是 WiFi CSI 图像 + GAN 修补；你的 IPT 是步进频 range-Doppler，且速率上限更低（约 15–50 Hz）。
