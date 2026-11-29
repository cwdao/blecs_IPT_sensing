# yu2023_attention_gesture

- 题录：Gu, Yu et al., "Attention-based gesture recognition using commodity wifi devices", IEEE Sensors Journal, 2023
- 链接：检索结果（作者/卷期页待核）
- 置信度：摘要级（数字来自检索摘要）

## BibTeX

```bibtex
@article{yu2023attentiongesture,
  author = {Gu, Yu and \ldots{}}, % 作者待核
  title = {Attention-based gesture recognition using commodity wifi devices},
  journal = {IEEE Sensors Journal},
  year = {2023},
  note = {卷/期/页待核}
}
```

## 摘要（检索结果转述，摘要级）

用 CSI ratio 去噪，自注意力 + 关系注意力对幅/相自适应加权；在 Widar3.0 上 99.69% 域内、96.95% 跨位置、93.71% 跨朝向。

## 与项目的相关性

- 对应：贡献模板 4（跨域泛化）+ 7（注意力架构），是「成熟 WiFi 手势」的代表，用来对照你的定位。
- 可借鉴：CSI ratio 作为去噪表示、幅相双路融合——可映射到你 remote/local/phase 三模态的对称处理。
- 不适用/差异：这是成熟领域靠大公开数据集刷跨域泛化；BLE CS IPT 是早期、无公开数据集，不应走这条路。数字为摘要级。
