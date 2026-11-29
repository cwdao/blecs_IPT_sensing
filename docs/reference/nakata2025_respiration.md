# nakata2025_respiration

- 题录：Nakata, Yuya and Erdelyi, Viktor, "A Preliminary Study on Estimating Human Respiration Rate with Bluetooth Channel Sounding", IEICE Tech Report CS2025, vol. 125, no. 107, pp. 60–64, 2025
- 链接：https://jglobal.jst.go.jp/detail?from=API&JGLOBAL_ID=202502290330988653
- 置信度：摘要级（作者/卷期页待核）

## BibTeX

```bibtex
@techreport{nakata2025respiration,
  author = {Nakata, Yuya and Erdelyi, Viktor},
  title = {A Preliminary Study on Estimating Human Respiration Rate with Bluetooth Channel Sounding},
  institution = {IEICE Technical Report CS2025},
  volume = {125},
  number = {107},
  pages = {60--64},
  year = {2025},
  note = {题录待核}
}
```

## 摘要（检索结果转述，摘要级）

用 CS 的相位信息估计呼吸率：胸部的周期性运动改变反射径，相位随之起伏；对不规则采样做重采样，再 FFT + 峰检测，强调把呼吸频段从噪声中分离出来。另有一篇 2024 的姊妹工作做 CS 人在检测（动机是防儿童滞留车内）。

## 与项目的相关性

- 对应：与你第三篇 BreathCS 直接相邻（同为 BLE CS 呼吸），需留意优先级与引用关系。
- 可借鉴：对不规则 CS 帧间隔做重采样的处理，可对照你 IPT 慢时间插值的做法。
- 不适用/差异：它只做呼吸率（慢动态、单一频段），没有 IPT、没有 range-Doppler、没有动作分类。
